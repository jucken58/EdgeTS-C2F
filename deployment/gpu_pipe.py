"""GPU-resident detection pipeline on the Jetson (direct TensorRT via torch buffers; no Ultralytics predictor).
Each frame is uploaded once; crop, resize (bilinear), letterbox pad (114), decode, NMS (torchvision, GPU) and fusion
all run on the GPU. The same code serves the full-frame baselines and c2f, so both are equally optimized.
Modes: video (per-stage timing on a video), valtime (per-image timing on an image folder, imread excluded, 100-image warm-up),
       valacc (predictions json for an image folder, conf 0.001 multi-label, for COCO AP),
       decodeonly (JPEG decoding only; energy baseline for analysis/energy.py).
Flags: --nosync   synchronize only at the end of each frame instead of at every stage boundary (uninstrumented latency, Table 4)
       --events   time every engine call with CUDA events (device engine time; eng_main_ms / eng_ref_ms, used by the cost model)
       --deploy   with valacc: the post-processing of the timing runs (single-label NMS, score >= --conf) instead of conf 0.001
                  multi-label (deployment precision/recall, Section 4.6)
Outputs: <out>_summary.json (stage means/medians/P99, window histogram), <out>_frames.csv, and <out>_preds.json for valacc."""
import argparse, json, time, glob, os, csv
import numpy as np, cv2
if "bool" not in np.__dict__: np.bool = np.bool_
import tensorrt as trt, torch, torch.nn.functional as F
from torchvision.ops import batched_nms
ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["video", "valtime", "valacc", "decodeonly"])
ap.add_argument("--nosync", action="store_true", help="no CUDA synchronization at stage boundaries (only at the end of each frame)")
ap.add_argument("--deploy", action="store_true", help="valacc with the timing post-processing (single-label, --conf)")
ap.add_argument("--events", action="store_true", help="time every engine call with CUDA events (no extra synchronization)")
ap.add_argument("--method", required=True, choices=["full", "c2f", "sahi"])
ap.add_argument("--engine")
ap.add_argument("--coarse"); ap.add_argument("--ref1"); ap.add_argument("--ref2")
ap.add_argument("--win", type=int, default=1024); ap.add_argument("--K", type=int, default=2); ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--tiles"); ap.add_argument("--tiles_video"); ap.add_argument("--tile", type=int, default=1024); ap.add_argument("--ov", type=float, default=0.2)
ap.add_argument("--merge", default="greedy", choices=["greedy", "nms"]); ap.add_argument("--merge_conf", type=float, default=0.05)
ap.add_argument("--video"); ap.add_argument("--imgdir"); ap.add_argument("--out", required=True)
ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--iou", type=float, default=0.7)
a = ap.parse_args()
dev = torch.device("cuda"); stream = torch.cuda.current_stream()
LOG = trt.Logger(trt.Logger.ERROR); RT = trt.Runtime(LOG)
class TRT:
    def __init__(s, p):
        s.e = RT.deserialize_cuda_engine(open(p, "rb").read()); s.ctx = s.e.create_execution_context()
        s.ishape = tuple(s.e.get_binding_shape(0)); s.out = torch.empty(tuple(s.e.get_binding_shape(1)), dtype=torch.float32, device=dev)
        s.B, s.S = s.ishape[0], s.ishape[2]
    def __call__(s, x):
        assert tuple(x.shape) == s.ishape and x.is_contiguous(), (x.shape, s.ishape)
        if a.events: e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record(stream)
        s.ctx.execute_async_v2([int(x.data_ptr()), int(s.out.data_ptr())], stream.cuda_stream)
        if a.events: e1.record(stream); EVL.append((s.tag, e0, e1))
        return s.out
BUF = {}; EVL = []
def letterbox(fr, x0, y0, w, h, S, dst=None):
    """fr: uint8 HxWx3 BGR on GPU. Writes (3,S,S) float RGB [0,1] (pad 114) into dst (or a cached buffer).
    Only the crop is converted (half, channels-last view); pad regions of cached buffers are filled once."""
    r = min(S / h, S / w); nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (S - nw) / 2, (S - nh) / 2; l, t = int(round(dw - 0.1)), int(round(dh - 0.1))
    if dst is None:
        key = (S, nh, nw, t, l)
        if key not in BUF: BUF[key] = torch.full((1, 3, S, S), 114 / 255, device=dev)
        dst = BUF[key][0]
    elif (nw, nh) != (S, S): dst.fill_(114 / 255)
    c = fr[y0:y0 + h, x0:x0 + w].half().permute(2, 0, 1).unsqueeze(0)
    if (nw, nh) != (w, h): c = F.interpolate(c, size=(nh, nw), mode="bilinear", align_corners=False)
    dst[:, t:t + nh, l:l + nw] = c[0, [2, 1, 0]].float().div_(255)
    return dst, r, l, t
def decode(o, conf, multi, iou, x0, y0, r, px, py, W, H, max_det=300, max_nms=30000):
    box = o[:4].T; sc = o[4:].T
    if multi:
        i, j = (sc > conf).nonzero(as_tuple=True); s = sc[i, j]; b = box[i]; k = j
    else:
        s, k = sc.max(1); m = s > conf; s, k, b = s[m], k[m], box[m]
    if s.numel() > max_nms: t = s.topk(max_nms).indices; s, k, b = s[t], k[t], b[t]
    xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
    keep = batched_nms(xyxy, s, k, iou)[:max_det]; xyxy, s, k = xyxy[keep], s[keep], k[keep]
    xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - px) / r + x0).clamp_(0, W); xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - py) / r + y0).clamp_(0, H)
    return torch.cat([xyxy, s[:, None], k[:, None].float()], 1).cpu().numpy()
def greedy_windows(c, S, K, W, H):
    if len(c) == 0 or K == 0: return []
    cx = (c[:, 0] + c[:, 2]) / 2; cy = (c[:, 1] + c[:, 3]) / 2; w = c[:, 4]
    X0 = np.clip(cx - S / 2, 0, max(W - S, 0)).astype(int); Y0 = np.clip(cy - S / 2, 0, max(H - S, 0)).astype(int)
    ins = (cx[None] >= X0[:, None] + 16) & (cx[None] < X0[:, None] + S - 16) & (cy[None] >= Y0[:, None] + 16) & (cy[None] < Y0[:, None] + S - 16)
    alive = np.ones(len(c), bool); wins = []
    for _ in range(K):
        if not alive.any(): break
        score = (ins & alive[None]).astype(np.float32) @ w; score[~alive] = -1; j = int(score.argmax())
        if score[j] <= 0: break
        wins.append((int(X0[j]), int(Y0[j]))); alive &= ~ins[j]
    return wins
def nms_np(d, thr):
    if len(d) == 0: return d
    o = d[np.argsort(-d[:, 4])]; b = o[:, :4] + o[:, 5:6] * 1e4; area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]); keep = []; idx = np.arange(len(o))
    while len(idx):
        i = idx[0]; keep.append(i); r = idx[1:]
        xx1 = np.maximum(b[i, 0], b[r, 0]); yy1 = np.maximum(b[i, 1], b[r, 1]); xx2 = np.minimum(b[i, 2], b[r, 2]); yy2 = np.minimum(b[i, 3], b[r, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None); idx = r[inter / (area[i] + area[r] - inter) < thr]
    return o[keep]
def fuse(coarse, refs, wins, S, W, H, m=16, nms_iou=0.6):
    keep = np.ones(len(coarse), bool); parts = []
    ccx = (coarse[:, 0] + coarse[:, 2]) / 2; ccy = (coarse[:, 1] + coarse[:, 3]) / 2
    for (x0, y0), r in zip(wins, refs):
        Sx, Sy = min(S, W), min(S, H)
        lx = x0 + (m if x0 > 0 else 0); rx = x0 + Sx - (m if x0 + Sx < W else 0); ly = y0 + (m if y0 > 0 else 0); ry = y0 + Sy - (m if y0 + Sy < H else 0)
        keep &= ~((ccx >= lx) & (ccx < rx) & (ccy >= ly) & (ccy < ry))
        rcx = (r[:, 0] + r[:, 2]) / 2; rcy = (r[:, 1] + r[:, 3]) / 2
        parts.append(r[(rcx >= lx) & (rcx < rx) & (rcy >= ly) & (rcy < ry)])
    return nms_np(np.concatenate([coarse[keep]] + parts, 0), nms_iou)[:300]
def sahi_axis(L, S, ov):
    """Tile start positions along one axis, identical to sahi.slicing.get_slice_bboxes."""
    o = int(ov * S); res = []; m = 0
    while True:
        M = m + S
        if M > L: res.append(max(0, L - S)); break
        res.append(m)
        if M == L: break
        m = M - o
    return res
def greedy_nmm_np(d, thr=0.5):
    """sahi GREEDYNMM, class-wise, IOS metric: matches are taken against the ORIGINAL kept box, merged box = union, score = max."""
    out = []
    for k in np.unique(d[:, 5]):
        e = d[d[:, 5] == k]; e = e[np.argsort(-e[:, 4])]; area = (e[:, 2] - e[:, 0]) * (e[:, 3] - e[:, 1]); idx = np.arange(len(e))
        while len(idx):
            i = idx[0]; r = idx[1:]
            xx1 = np.maximum(e[i, 0], e[r, 0]); yy1 = np.maximum(e[i, 1], e[r, 1]); xx2 = np.minimum(e[i, 2], e[r, 2]); yy2 = np.minimum(e[i, 3], e[r, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None); ios = inter / np.maximum(np.minimum(area[i], area[r]), 1e-9)
            mt = r[ios >= thr]; b = e[i].copy()
            if len(mt): b[0] = min(b[0], e[mt, 0].min()); b[1] = min(b[1], e[mt, 1].min()); b[2] = max(b[2], e[mt, 2].max()); b[3] = max(b[3], e[mt, 3].max())
            out.append(b); idx = r[ios < thr]
    out = np.array(out).reshape(-1, 6); return out[np.argsort(-out[:, 4])][:300]
if a.mode == "decodeonly": pass
elif a.method == "full": M = TRT(a.engine); M.tag = "main"
elif a.method == "sahi":
    TI = TRT(a.tiles); TI.tag = "main"; TV = TRT(a.tiles_video) if a.tiles_video else None
    if TV is not None: TV.tag = "main"
elif a.method == "c2f": MC, R1, R2 = TRT(a.coarse), TRT(a.ref1), TRT(a.ref2); MC.tag = "main"; R1.tag = R2.tag = "ref"
def sync():
    if not a.nosync: torch.cuda.synchronize()
def run(fr, W, H, conf_out, multi, T):
    if a.method == "sahi":
        wins = [(x0, y0) for y0 in sahi_axis(H, a.tile, a.ov) for x0 in sahi_axis(W, a.tile, a.ov)]
        Tm = TI if len(wins) == TI.B else TV
        assert Tm is not None and Tm.B == len(wins), (len(wins), TI.B)
        if not hasattr(Tm, "inp"): Tm.inp = torch.full(Tm.ishape, 114 / 255, device=dev)
        meta = []
        for b, (x0, y0) in enumerate(wins):
            w_, h_ = min(a.tile, W - x0), min(a.tile, H - y0); _, ri, pxi, pyi = letterbox(fr, x0, y0, w_, h_, Tm.S, dst=Tm.inp[b]); meta.append((x0, y0, w_, h_, ri, pxi, pyi))
        sync(); T["pre"] = time.perf_counter()
        o = Tm(Tm.inp); sync(); T["inf"] = time.perf_counter()
        dl = [decode(o[b], conf_out, multi, a.iou, x0, y0, ri, pxi, pyi, W, H) for b, (x0, y0, w_, h_, ri, pxi, pyi) in enumerate(meta)]
        dd = np.concatenate(dl, 0); T["post"] = time.perf_counter()
        if a.merge == "greedy": d = greedy_nmm_np(dd[dd[:, 4] >= a.merge_conf], 0.5)
        else: d = nms_np(dd, 0.6)[:300]
        T["sel"] = T["ref"] = T["fuse"] = time.perf_counter(); T["nwin"] = len(wins); return d
    if a.method == "full":
        x, r, px, py = letterbox(fr, 0, 0, W, H, M.S); sync(); T["pre"] = time.perf_counter()
        o = M(x.unsqueeze(0)); sync(); T["inf"] = time.perf_counter()
        d = decode(o[0], conf_out, multi, a.iou, 0, 0, r, px, py, W, H); T["post"] = time.perf_counter(); T["nwin"] = 0
        return d
    x, r, px, py = letterbox(fr, 0, 0, W, H, MC.S); sync(); T["pre"] = time.perf_counter()
    o = MC(x.unsqueeze(0)); sync(); T["inf"] = time.perf_counter()
    dc = decode(o[0], min(a.tau, conf_out), multi, a.iou, 0, 0, r, px, py, W, H); T["post"] = time.perf_counter()
    wins = greedy_windows(dc[dc[:, 4] >= a.tau], a.win, a.K, W, H); T["sel"] = time.perf_counter(); T["nwin"] = len(wins)
    if not wins:
        T["ref"] = T["fuse"] = time.perf_counter(); return dc[dc[:, 4] >= conf_out]
    Rm = R1 if len(wins) == 1 else R2
    if not hasattr(Rm, "inp"): Rm.inp = torch.full(Rm.ishape, 114 / 255, device=dev)
    meta = []
    for b, (x0, y0) in enumerate(wins):
        w_, h_ = min(a.win, W - x0), min(a.win, H - y0); _, ri, pxi, pyi = letterbox(fr, x0, y0, w_, h_, Rm.S, dst=Rm.inp[b]); meta.append((x0, y0, w_, h_, ri, pxi, pyi))
    o = Rm(Rm.inp); sync()
    refs = [decode(o[b], conf_out, multi, a.iou, 0, 0, ri, pxi, pyi, w_, h_) for b, (x0, y0, w_, h_, ri, pxi, pyi) in enumerate(meta)]
    T["ref"] = time.perf_counter()
    for rr, (x0, y0, *_ ) in zip(refs, meta): rr[:, [0, 2]] += x0; rr[:, [1, 3]] += y0
    d = fuse(dc[dc[:, 4] >= conf_out], refs, wins, a.win, W, H); T["fuse"] = time.perf_counter()
    return d
hdr = ["idx", "decode_ms", "upload_ms", "pre_ms", "inf_ms", "post_ms", "sel_ms", "ref_ms", "fuse_ms", "wall_ms", "n_win", "n_det", "eng_main_ms", "eng_ref_ms"]
rows = []; preds = []; PIN = {}
def frame_step(im, conf_out, multi):
    H, W = im.shape[:2]
    if im.shape not in PIN: PIN[im.shape] = torch.empty(im.shape, dtype=torch.uint8).pin_memory()
    pin = PIN[im.shape]
    t0 = time.perf_counter(); pin.numpy()[:] = im; fr = pin.to(dev, non_blocking=True); sync(); tu = time.perf_counter()
    EVL.clear(); T = {}; d = run(fr, W, H, conf_out, multi, T); torch.cuda.synchronize(); te = time.perf_counter()
    ev = {"main": 0.0, "ref": 0.0}
    for tag, e0, e1 in EVL: ev[tag] += e0.elapsed_time(e1)
    T["ev"] = [ev["main"], ev["ref"]]
    ts = [tu, T["pre"], T["inf"], T["post"], T.get("sel", T["post"]), T.get("ref", T["post"]), T.get("fuse", T["post"])]
    seg = [tu - t0] + [ts[k] - ts[k - 1] for k in range(1, len(ts))]
    return d, [x * 1e3 for x in seg], (te - t0) * 1e3, T["nwin"], T["ev"]
if a.mode == "video":
    cap = cv2.VideoCapture(a.video); assert cap.isOpened(); i = 0; t_start = None
    while True:
        t0 = time.perf_counter(); ok, im = cap.read(); t1 = time.perf_counter()
        if not ok: break
        d, seg, wall, nw, ev = frame_step(im, a.conf, False); t2 = time.perf_counter()
        if i == a.warmup: t_start = t0
        if i >= a.warmup: rows.append([i, (t1 - t0) * 1e3] + seg + [(t2 - t0) * 1e3, nw, len(d)] + ev)
        i += 1
    t_end = time.perf_counter(); fps = round(len(rows) / (t_end - t_start), 2)
else:
    fs = sorted(glob.glob(os.path.join(a.imgdir, "*.jpg"))); acc = a.mode == "valacc"; multi = acc and not a.deploy; conf_out = 0.001 if multi else a.conf
    seq = ([] if acc else [(-1, f) for f in fs[:100]]) + list(enumerate(fs))
    for rep in [0]:
        for i, f in seq:
            if a.mode == "decodeonly":
                t0 = time.perf_counter(); im = cv2.imread(f); t1 = time.perf_counter()
                if i >= 0: rows.append([i, (t1 - t0) * 1e3] + [0.0] * 8 + [0, 0, 0.0, 0.0])
                continue
            im = cv2.imread(f); d, seg, wall, nw, ev = frame_step(im, conf_out, multi)
            if i >= 0:
                rows.append([i, 0.0] + seg + [wall, nw, len(d)] + ev)
                if acc:
                    iid = int(os.path.basename(f)[:-4]); dd = d
                    preds += [dict(image_id=iid, category_id=int(k) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s)) for x1, y1, x2, y2, s, k in dd]
    fps = round(1000 / max(np.mean([r[9] for r in rows]), 1e-9), 2)
with open(a.out + "_frames.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
A = np.array([r[1:] for r in rows], float); st = lambda x: dict(mean=round(float(x.mean()), 3), median=round(float(np.median(x)), 3), p99=round(float(np.percentile(x, 99)), 3))
summ = dict(args=vars(a), n=len(rows), **{h: st(A[:, k]) for k, h in enumerate(hdr[1:10])}, **{h: st(A[:, k]) for k, h in [(11, "eng_main_ms"), (12, "eng_ref_ms")]}, win_hist=np.bincount(A[:, 9].astype(int), minlength=a.K + 1).tolist(), fps=fps)
json.dump(summ, open(a.out + "_summary.json", "w"), indent=1)
if preds: json.dump(preds, open(a.out + "_preds.json", "w"))
print(json.dumps({k: summ[k] for k in ["n", "decode_ms", "pre_ms", "inf_ms", "post_ms", "sel_ms", "ref_ms", "fuse_ms", "wall_ms", "eng_main_ms", "eng_ref_ms", "win_hist", "fps"]}))
