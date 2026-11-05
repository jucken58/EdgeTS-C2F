"""Inference and evaluation helpers for full-frame, c2f and SAHI (no additional training for the refinement stage). All methods share one predict path.
Detections: numpy array (N,6) = x1,y1,x2,y2,conf,cls in ORIGINAL 2048x2048 pixel coords; cls 0-based."""
import os, json, io, contextlib, numpy as np, cv2, torch, torchvision
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PRED_KW = dict(conf=0.001, iou=0.7, max_det=300, verbose=False, device="cpu")

# Use multi-label NMS as `yolo val` does (the predictor defaults to single-label).
import ultralytics.models.yolo.detect.predict as _dp
from ultralytics.utils import nms as _nms
MULTI_LABEL = True
class _NMSProxy:
    def __getattr__(self, k): return getattr(_nms, k)
    def non_max_suppression(self, *a, **kw):
        kw["multi_label"] = MULTI_LABEL
        return _nms.non_max_suppression(*a, **kw)
_dp.nms = _NMSProxy()

def load_model(p): return YOLO(p)

def predict(model, imgs, imgsz, batch=8):
    """imgs: list of BGR arrays (any size). Returns list of (N,6) arrays in each array's own coords."""
    out = []
    for i in range(0, len(imgs), batch):
        rs = model.predict(imgs[i:i+batch], imgsz=imgsz, **PRED_KW)
        for r in rs:
            b = r.boxes
            out.append(np.concatenate([b.xyxy.numpy(), b.conf.numpy()[:, None], b.cls.numpy()[:, None]], 1) if len(b) else np.zeros((0, 6), np.float32))
    return out

def nms_classwise(d, iou=0.6, max_det=300):
    if len(d) == 0: return d
    t = torch.from_numpy(d.astype(np.float32))
    keep = torchvision.ops.batched_nms(t[:, :4], t[:, 4], t[:, 5].long(), iou).numpy()
    return d[keep[:max_det]]

def greedy_windows(cands, S, K, W=2048, H=2048):
    """cands: (M,5+) coarse detections used as candidates. Choose up to K SxS windows, each centred on the
    highest-weight uncovered candidate cluster (window centre = candidate centre of the best-covering choice)."""
    if len(cands) == 0 or K == 0: return []
    cx = (cands[:, 0] + cands[:, 2]) / 2; cy = (cands[:, 1] + cands[:, 3]) / 2; w = cands[:, 4].copy()
    alive = np.ones(len(cands), bool); wins = []
    for _ in range(K):
        if not alive.any(): break
        idx = np.where(alive)[0]; best = None
        for j in idx:  # window centred at candidate j, clipped to image
            x0 = int(np.clip(cx[j] - S / 2, 0, W - S)); y0 = int(np.clip(cy[j] - S / 2, 0, H - S))
            inside = alive & (cx >= x0 + 16) & (cx < x0 + S - 16) & (cy >= y0 + 16) & (cy < y0 + S - 16)
            sc = w[inside].sum()
            if best is None or sc > best[0]: best = (sc, x0, y0, inside)
        wins.append((best[1], best[2])); alive &= ~best[3]
    return wins

def fuse_replace(coarse, refined_list, wins, S, margin=16, W=2048, H=2048, nms_iou=0.6):
    """Inside each window's interior, refined detections replace coarse ones; outside, coarse kept.
    Refined boxes whose centre lies in the window border margin (not at image edge) are dropped."""
    keep_c = np.ones(len(coarse), bool); parts = []
    ccx = (coarse[:, 0] + coarse[:, 2]) / 2; ccy = (coarse[:, 1] + coarse[:, 3]) / 2
    for (x0, y0), r in zip(wins, refined_list):
        lx = x0 + (margin if x0 > 0 else 0); rx = x0 + S - (margin if x0 + S < W else 0)
        ly = y0 + (margin if y0 > 0 else 0); ry = y0 + S - (margin if y0 + S < H else 0)
        keep_c &= ~((ccx >= lx) & (ccx < rx) & (ccy >= ly) & (ccy < ry))
        if len(r):
            r = r.copy(); r[:, [0, 2]] += x0; r[:, [1, 3]] += y0
            rcx = (r[:, 0] + r[:, 2]) / 2; rcy = (r[:, 1] + r[:, 3]) / 2
            parts.append(r[(rcx >= lx) & (rcx < rx) & (rcy >= ly) & (rcy < ry)])
    alld = np.concatenate([coarse[keep_c]] + parts, 0) if parts else coarse[keep_c]
    return nms_classwise(alld, nms_iou)

def to_coco(dets_by_img, img_ids):
    res = []
    for iid, d in zip(img_ids, dets_by_img):
        for x1, y1, x2, y2, c, k in d:
            res.append(dict(image_id=int(iid), category_id=int(k) + 1, bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(c)))
    return res

def coco_eval(gt_path, res, img_ids=None):
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO(gt_path); Dt = G.loadRes(res) if len(res) else None
        E = COCOeval(G, Dt, "bbox")
        if img_ids is not None: E.params.imgIds = list(img_ids)
        E.evaluate(); E.accumulate(); E.summarize()
    keys = ["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L"]
    return {k: round(float(v) * 100, 2) for k, v in zip(keys, E.stats[:6])}

def recall_by_size(gt_path, dets_by_img, img_ids, conf_thr=0.25, iou_thr=0.5, bins=(0, 16, 24, 32, 48, 96, 1e9)):
    """Class-aware recall at conf>=conf_thr, IoU>=0.5, binned by native sqrt(area)."""
    G = json.load(open(gt_path)); by = {}
    for a in G["annotations"]: by.setdefault(a["image_id"], []).append(a)
    hit = np.zeros(len(bins) - 1); tot = np.zeros(len(bins) - 1)
    for iid, d in zip(img_ids, dets_by_img):
        d = d[d[:, 4] >= conf_thr]
        for a in by.get(iid, []):
            x, y, w, h = a["bbox"]; s = np.sqrt(w * h); b = np.searchsorted(bins, s, side="right") - 1
            tot[b] += 1
            m = d[d[:, 5] == a["category_id"] - 1]
            if len(m):
                ix = np.clip(np.minimum(m[:, 2], x + w) - np.maximum(m[:, 0], x), 0, None); iy = np.clip(np.minimum(m[:, 3], y + h) - np.maximum(m[:, 1], y), 0, None)
                inter = ix * iy; iou = inter / ((m[:, 2] - m[:, 0]) * (m[:, 3] - m[:, 1]) + w * h - inter)
                hit[b] += iou.max() >= iou_thr
    lab = [f"{int(bins[i])}-{int(bins[i+1]) if bins[i+1] < 1e8 else 'inf'}" for i in range(len(bins) - 1)]
    return {f"R@{l}": round(100 * h_ / t, 1) if t else None for l, h_, t in zip(lab, hit, tot)}, dict(zip(lab, tot.astype(int).tolist()))


# ---------------- tiling (SAHI-style) ----------------
def run_windows(model, img, wins, S, insz, batch=16):
    """wins: list of (x0,y0); crops SxS, resized by predict's letterbox to insz. Returns list of per-window dets
    in GLOBAL coords (not yet filtered)."""
    crops = [img[y0:y0 + S, x0:x0 + S] for x0, y0 in wins]
    if not crops: return []
    ds = predict(model, crops, insz, batch=batch)
    out = []
    for (x0, y0), d in zip(wins, ds):
        d = d.copy(); d[:, [0, 2]] += x0; d[:, [1, 3]] += y0; out.append(d)
    return out

def greedy_nmm_merge(d, thr=0.5, metric="IOS"):
    """SAHI GREEDYNMM (class-wise): merged box = union, score = max (as sahi merge_object_prediction_pair)."""
    from sahi.postprocess.combine import batched_greedy_nmm
    if len(d) == 0: return d
    d = d.astype(np.float32)
    k2m = batched_greedy_nmm(d.copy(), metric, thr)
    out = []
    for k, ms in k2m.items():
        b = d[k].copy()
        for m in ms:
            b[0] = min(b[0], d[m, 0]); b[1] = min(b[1], d[m, 1]); b[2] = max(b[2], d[m, 2]); b[3] = max(b[3], d[m, 3]); b[4] = max(b[4], d[m, 4])
        out.append(b)
    out = np.stack(out); return out[np.argsort(-out[:, 4])][:300]
