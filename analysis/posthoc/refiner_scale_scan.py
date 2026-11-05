"""Refiner input scan with fixed weights (Section 4.5; Figure 5, Table S12), validation set.

The coarse pass and the windows are those of c2f (640 model, tau 0.05, 1024-px windows, K = 2, replacement fusion); the
refiner is always the 1280-trained model of the same seed and only its input size S_in changes.
scale_ratio = (S_in / 1024) / (1280 / 2048) = S_in / 640 (1.0 = scale-matched).

Usage:
  python refiner_scale_scan.py --images TT100K45/images/val --gt gt_val.json --weights weights --out scale_scan_val.csv
"""
import argparse, json, os, sys, time
import numpy as np, cv2, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "evaluation"))
import protolib as P

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True); ap.add_argument("--gt", required=True); ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="yolo11n"); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--sizes", nargs="+", type=int, default=[384, 512, 640, 800, 896, 1280])
a = ap.parse_args()
gt = json.load(open(a.gt)); ids = [im["id"] for im in gt["images"]]; files = [os.path.join(a.images, im["file_name"]) for im in gt["images"]]
W = lambda size, s: os.path.join(a.weights, f"{a.model}_{size}_s{s}.pt")
rows = pd.read_csv(a.out).to_dict("records") if os.path.exists(a.out) else []; done = {(r["seed"], r["S_in"]) for r in rows}
for s in a.seeds:
    mc = P.load_model(W(640, s)); coarse = []
    for i in range(0, len(files), 16): coarse += P.predict(mc, [cv2.imread(f) for f in files[i:i + 16]], 640, batch=8)
    wins = [P.greedy_windows(c[c[:, 4] >= 0.05], 1024, 2) for c in coarse]; mr = P.load_model(W(1280, s))
    for S in a.sizes:
        if (s, S) in done: continue
        out = []
        for j, f in enumerate(files):
            img = cv2.imread(f); w = wins[j]
            ref = P.predict(mr, [img[y0:y0 + 1024, x0:x0 + 1024] for x0, y0 in w], S, batch=8) if w else []
            out.append(P.fuse_replace(coarse[j], ref, w, 1024))
        r = P.coco_eval(a.gt, P.to_coco(out, ids)); rc, _ = P.recall_by_size(a.gt, out, ids); r.update(rc)
        r.update(seed=s, S_in=S, scale_ratio=round(S / 640, 3), win_mean=float(np.mean([len(w) for w in wins]))); rows.append(r)
        pd.DataFrame(rows).to_csv(a.out, index=False); print(s, S, r["AP"], r["AP_S"], time.strftime("%H:%M"), flush=True)
