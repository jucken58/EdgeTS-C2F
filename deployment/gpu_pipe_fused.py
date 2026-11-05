"""Low-overhead pipeline: each engine takes raw uint8 HWC input (pre-processing inside the engine) and ends in
EfficientNMS_TRT (score>=0.05, IoU 0.7, class-wise, 300 boxes). Per pass the host does one GPU copy (crops only),
one engine call and one small D2H copy. Same code for full-frame, c2f and SAHI. Square inputs only (TT100K images).
Modes: valtime (per-image timing, imread excluded, 100-image warm-up) | valacc (all detections >=0.05 -> json)."""
import argparse, json, time, glob, os, csv, re
import numpy as np, cv2
if "bool" not in np.__dict__: np.bool = np.bool_
import tensorrt as trt, torch
ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["valtime", "valacc"]); ap.add_argument("--method", required=True, choices=["full", "c2f", "sahi"])
ap.add_argument("--engine"); ap.add_argument("--coarse"); ap.add_argument("--ref1"); ap.add_argument("--ref2"); ap.add_argument("--tiles")
ap.add_argument("--win", type=int, default=1024); ap.add_argument("--K", type=int, default=2); ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--tile", type=int, default=1024); ap.add_argument("--ov", type=float, default=0.2); ap.add_argument("--merge", default="greedy")
ap.add_argument("--imgdir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--conf", type=float, default=0.25)
a = ap.parse_args(); dev = torch.device("cuda"); stream = torch.cuda.current_stream()
LOG = trt.Logger(trt.Logger.ERROR); trt.init_libnvinfer_plugins(LOG, ""); RT = trt.Runtime(LOG)
TD = {trt.uint8: torch.uint8, trt.float32: torch.float32, trt.int32: torch.int32}
class ENG:
    def __init__(s, p):
        s.e = RT.deserialize_cuda_engine(open(p, "rb").read()); s.ctx = s.e.create_execution_context(); s.buf = {}
        for i in range(s.e.num_bindings):
            nm = s.e.get_binding_name(i); s.buf[nm] = torch.empty(tuple(s.e.get_binding_shape(i)), dtype=TD[s.e.get_binding_dtype(i)], device=dev)
        s.names = [s.e.get_binding_name(i) for i in range(s.e.num_bindings)]; s.B, s.R = s.buf["raw"].shape[0], s.buf["raw"].shape[1]
        s.S = None
    def __call__(s, raw=None):
        if raw is not None: assert raw.shape == s.buf["raw"].shape and raw.is_contiguous(); ptr = {"raw": raw.data_ptr()}
        else: ptr = {}
        s.ctx.execute_async_v2([int(ptr.get(n, s.buf[n].data_ptr())) for n in s.names], stream.cuda_stream)
        o = torch.cat([s.buf["det_boxes"], s.buf["det_scores"][..., None], s.buf["det_classes"][..., None].float()], 2).cpu().numpy()
        n = s.buf["num_dets"].cpu().numpy()[:, 0]
        return [o[b, :n[b]] for b in range(s.B)]
def to_frame(d, r, x0, y0):
    d = d.copy(); d[:, :4] /= r; d[:, [0, 2]] += x0; d[:, [1, 3]] += y0; return d
def sahi_axis(L, S, ov):
    o = int(ov * S); res = []; m = 0
    while True:
        M = m + S
        if M > L: res.append(max(0, L - S)); break
        res.append(m)
        if M == L: break
        m = M - o
    return res
def nms_np(d, thr):
    if len(d) == 0: return d
    o = d[np.argsort(-d[:, 4])]; b = o[:, :4] + o[:, 5:6] * 1e4; area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]); keep = []; idx = np.arange(len(o))
    while len(idx):
        i = idx[0]; keep.append(i); r = idx[1:]
        xx1 = np.maximum(b[i, 0], b[r, 0]); yy1 = np.maximum(b[i, 1], b[r, 1]); xx2 = np.minimum(b[i, 2], b[r, 2]); yy2 = np.minimum(b[i, 3], b[r, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None); idx = r[inter / (area[i] + area[r] - inter) < thr]
    return o[keep]
def greedy_nmm_np(d, thr=0.5):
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
def fuse(coarse, refs, wins, S, W, H, m=16, nms_iou=0.6):
    keep = np.ones(len(coarse), bool); parts = []; ccx = (coarse[:, 0] + coarse[:, 2]) / 2; ccy = (coarse[:, 1] + coarse[:, 3]) / 2
    for (x0, y0), r in zip(wins, refs):
        lx = x0 + (m if x0 > 0 else 0); rx = x0 + S - (m if x0 + S < W else 0); ly = y0 + (m if y0 > 0 else 0); ry = y0 + S - (m if y0 + S < H else 0)
        keep &= ~((ccx >= lx) & (ccx < rx) & (ccy >= ly) & (ccy < ry)); rcx = (r[:, 0] + r[:, 2]) / 2; rcy = (r[:, 1] + r[:, 3]) / 2
        parts.append(r[(rcx >= lx) & (rcx < rx) & (rcy >= ly) & (rcy < ry)])
    return nms_np(np.concatenate([coarse[keep]] + parts, 0), nms_iou)[:300]
def SZ(p):  # network input of a full-frame engine from its directory name (F640 ... F1280, as written by build_engines.sh)
    d = os.path.basename(os.path.dirname(p)); m = re.fullmatch(r"F(\d+)", d) or re.match(r"FUSED_(\d+)", d)
    if not m: raise SystemExit(f"cannot infer the network input size from engine directory '{d}' (expected F<size>)")
    return int(m.group(1))
if a.method == "full": M = ENG(a.engine); M.S = SZ(a.engine)
elif a.method == "c2f": MC, R1, R2 = ENG(a.coarse), ENG(a.ref1), ENG(a.ref2); MC.S = SZ(a.coarse); R1.S = R2.S = 640
else: TI = ENG(a.tiles); TI.S = 640
def sync(): torch.cuda.synchronize()
def run(fr, W, H, conf_out, T):
    if a.method == "full":
        T["pre"] = time.perf_counter(); d = to_frame(M(fr.unsqueeze(0))[0], M.S / W, 0, 0); T["inf"] = time.perf_counter(); T["nwin"] = 0
        return d[d[:, 4] >= conf_out]
    if a.method == "sahi":
        wins = [(x0, y0) for y0 in sahi_axis(H, a.tile, a.ov) for x0 in sahi_axis(W, a.tile, a.ov)]; assert len(wins) == TI.B
        for b, (x0, y0) in enumerate(wins): TI.buf["raw"][b].copy_(fr[y0:y0 + a.tile, x0:x0 + a.tile])
        T["pre"] = time.perf_counter()
        dd = np.concatenate([to_frame(d, TI.S / a.tile, x0, y0) for d, (x0, y0) in zip(TI(), wins)], 0); T["inf"] = time.perf_counter()
        d = greedy_nmm_np(dd, 0.5) if a.merge == "greedy" else nms_np(dd, 0.6)[:300]; T["sel"] = time.perf_counter(); T["nwin"] = len(wins)
        return d[d[:, 4] >= conf_out]
    T["pre"] = time.perf_counter(); dc = to_frame(MC(fr.unsqueeze(0))[0], MC.S / W, 0, 0); T["inf"] = time.perf_counter()
    wins = greedy_windows(dc[dc[:, 4] >= a.tau], a.win, a.K, W, H); T["sel"] = time.perf_counter(); T["nwin"] = len(wins)
    if not wins: T["ref"] = T["fuse"] = time.perf_counter(); return dc[dc[:, 4] >= conf_out]
    Rm = R1 if len(wins) == 1 else R2
    for b, (x0, y0) in enumerate(wins): Rm.buf["raw"][b].copy_(fr[y0:y0 + a.win, x0:x0 + a.win])
    refs = [to_frame(d, Rm.S / a.win, x0, y0) for d, (x0, y0) in zip(Rm(), wins)]
    refs = [r[r[:, 4] >= conf_out] for r in refs]; T["ref"] = time.perf_counter()
    d = fuse(dc[dc[:, 4] >= conf_out], refs, wins, a.win, W, H); T["fuse"] = time.perf_counter(); return d
hdr = ["idx", "upload_ms", "engine_ms", "sel_ms", "ref_ms", "fuse_ms", "wall_ms", "n_win", "n_det"]; rows = []; preds = []; PIN = {}
fs = sorted(glob.glob(os.path.join(a.imgdir, "*.jpg"))); acc = a.mode == "valacc"; conf_out = 0.05 if acc else a.conf
seq = ([] if acc else [(-1, f) for f in fs[:100]]) + list(enumerate(fs))
for i, f in seq:
    im = cv2.imread(f); H, W = im.shape[:2]
    if im.shape not in PIN: PIN[im.shape] = torch.empty(im.shape, dtype=torch.uint8).pin_memory()
    pin = PIN[im.shape]; t0 = time.perf_counter(); pin.numpy()[:] = im; fr = pin.to(dev, non_blocking=True); sync(); tu = time.perf_counter()
    T = {}; d = run(fr, W, H, conf_out, T); te = time.perf_counter()
    if i < 0: continue
    p_ = T["pre"]; e_ = T["inf"]; s_ = T.get("sel", e_); r_ = T.get("ref", s_); f_ = T.get("fuse", r_)
    rows.append([i, (tu - t0) * 1e3, (e_ - tu) * 1e3, (s_ - e_) * 1e3, (r_ - s_) * 1e3, (f_ - r_) * 1e3, (te - t0) * 1e3, T["nwin"], len(d)])
    if acc:
        iid = int(os.path.basename(f)[:-4]); preds += [dict(image_id=iid, category_id=int(k) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s)) for x1, y1, x2, y2, s, k in d]
with open(a.out + "_frames.csv", "w", newline="") as fo: w = csv.writer(fo); w.writerow(hdr); w.writerows(rows)
A = np.array([r[1:] for r in rows], float); st = lambda x: dict(mean=round(float(x.mean()), 3), median=round(float(np.median(x)), 3), p99=round(float(np.percentile(x, 99)), 3))
summ = dict(args=vars(a), n=len(rows), **{h: st(A[:, k]) for k, h in enumerate(hdr[1:7])}, win_hist=np.bincount(A[:, 6].astype(int)).tolist(), fps=round(1000 / A[:, 5].mean(), 2))
json.dump(summ, open(a.out + "_summary.json", "w"), indent=1)
if preds: json.dump(preds, open(a.out + "_preds.json", "w"))
print(json.dumps({k: summ[k] for k in ["n", "upload_ms", "engine_ms", "sel_ms", "ref_ms", "fuse_ms", "wall_ms", "win_hist", "fps"]}))
