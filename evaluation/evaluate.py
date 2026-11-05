"""Accuracy of full-frame, c2f and SAHI inference under the deployment protocol (PyTorch, CPU or GPU).

Usage:
  python evaluate.py --images TT100K45/images/test --gt gt_test.json --weights weights/ --model yolo11n \
                     --methods full640 full896 full1024 full1280 c2f sahiA sahiB --seeds 0 --out results_test.csv

Weights are looked up as {weights}/{model}_{size}_s{seed}.pt (e.g. yolo11n_1280_s0.pt).
With --cache DIR the detections are stored as DIR/<method>_s<seed>.pkl (c2f: (detections, windows per image)) and reused;
the post-hoc scripts in analysis/posthoc read them.
c2f seed k = 640 model of seed k (coarse) + 1280 model of seed k (refiner); SAHI-A uses the 1280 model, SAHI-B the 1024 model.
"""
import argparse, json, os, sys, pickle, numpy as np, cv2, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protolib as P
from sahi.slicing import get_slice_bboxes

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True); ap.add_argument("--gt", required=True); ap.add_argument("--weights", required=True)
ap.add_argument("--model", default="yolo11n"); ap.add_argument("--methods", nargs="+", default=["full640", "full1280", "c2f"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0]); ap.add_argument("--out", required=True)
ap.add_argument("--cache", help="directory for the per-method detections (reused if present)")
ap.add_argument("--tau", type=float, default=0.05); ap.add_argument("--win", type=int, default=1024); ap.add_argument("--K", type=int, default=2)
a = ap.parse_args()
gt = json.load(open(a.gt)); ids = [im["id"] for im in gt["images"]]; files = [os.path.join(a.images, im["file_name"]) for im in gt["images"]]
assert all(os.path.exists(f) for f in files), "missing images"
W = lambda size, s: os.path.join(a.weights, f"{a.model}_{size}_s{s}.pt")
CACHE = {}
if a.cache: os.makedirs(a.cache, exist_ok=True)

def cached(name, fn):
    """Detections of one method and seed, from memory, from the cache directory or computed."""
    if name in CACHE: return CACHE[name]
    fp = os.path.join(a.cache, name + ".pkl") if a.cache else None
    if fp and os.path.exists(fp): CACHE[name] = pickle.load(open(fp, "rb"))
    else:
        CACHE[name] = fn()
        if fp: pickle.dump(CACHE[name], open(fp, "wb"))
    return CACHE[name]

def full(size, s):
    def run():
        m = P.load_model(W(size, s)); d = []
        for i in range(0, len(files), 16): d += P.predict(m, [cv2.imread(f) for f in files[i:i + 16]], int(size), batch=8)
        return d
    return cached(f"full{size}_s{s}", run)

def c2f(s):
    def run():
        coarse = full("640", s); m = P.load_model(W("1280", s)); out, nw = [], []
        for j, f in enumerate(files):
            wins = P.greedy_windows(coarse[j][coarse[j][:, 4] >= a.tau], a.win, a.K); img = cv2.imread(f)
            ref = P.predict(m, [img[y0:y0 + a.win, x0:x0 + a.win] for x0, y0 in wins], 640, batch=8) if wins else []
            out.append(P.fuse_replace(coarse[j], ref, wins, a.win)); nw.append(len(wins))
        return out, nw
    out, nw = cached(f"c2f_s{s}", run)
    return out, float(np.mean(nw))

def sahi(tag, size, s, tile, merge):
    def run():
        m = P.load_model(W(size, s)); wins = [(b[0], b[1]) for b in get_slice_bboxes(2048, 2048, tile, tile, False, 0.2, 0.2)]; out = []
        for f in files:
            d = np.concatenate(P.run_windows(m, cv2.imread(f), wins, tile, 640), 0)
            out.append(P.greedy_nmm_merge(d[d[:, 4] >= 0.05], 0.5, "IOS") if merge == "greedy" else P.nms_classwise(d, 0.6))
        return out
    return cached(f"sahi{tag}_s{s}", run)

rows = []
for s in a.seeds:
    for meth in a.methods:
        extra = {}
        if meth.startswith("full"): dets = full(meth[4:], s)
        elif meth == "c2f": dets, extra["windows_per_image"] = c2f(s)
        elif meth == "sahiA": dets = sahi("A", "1280", s, 1024, "greedy")
        elif meth == "sahiB": dets = sahi("B", "1024", s, 1280, "nms")
        else: raise ValueError(meth)
        r = P.coco_eval(a.gt, P.to_coco(dets, ids)); rc, _ = P.recall_by_size(a.gt, dets, ids); r.update(rc); r.update(method=meth, seed=s, split=os.path.basename(os.path.normpath(a.images)), **extra); rows.append(r)
        print(meth, s, r["AP"], r["AP_S"], flush=True); pd.DataFrame(rows).to_csv(a.out, index=False)
