"""Precision, recall and F1 at the deployment threshold (Section 4.6; Tables S14 and S18).

A detection is a true positive if its class equals that of an unmatched ground-truth box and IoU >= 0.5 (greedy matching in
descending score order). Detections below --thr are discarded first.

Usage:
  python deploy_metrics.py --gt gt_test.json --preds deploy/test_c2f_preds.json deploy/test_full1280_preds.json [--thr 0.25]
The prediction files are written by gpu_pipe.py --mode valacc (with --deploy for the post-processing of the timing runs).
"""
import argparse, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True); ap.add_argument("--preds", nargs="+", required=True)
ap.add_argument("--thr", type=float, default=0.25); ap.add_argument("--iou", type=float, default=0.5); ap.add_argument("--out")
a = ap.parse_args()
gt = json.load(open(a.gt)); ids = [im["id"] for im in gt["images"]]; pos = {i: j for j, i in enumerate(ids)}
G = [[] for _ in ids]
for q in gt["annotations"]:
    x, y, w, h = q["bbox"]; G[pos[q["image_id"]]].append([x, y, x + w, y + h, q["category_id"]])
G = [np.array(g).reshape(-1, 5) for g in G]


def iou(p, q):
    xx1 = np.maximum(p[:, None, 0], q[None, :, 0]); yy1 = np.maximum(p[:, None, 1], q[None, :, 1])
    xx2 = np.minimum(p[:, None, 2], q[None, :, 2]); yy2 = np.minimum(p[:, None, 3], q[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None); ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(p)[:, None] + ar(q)[None] - inter + 1e-9)


def prf(preds):
    D = [[] for _ in ids]
    for q in preds:
        x, y, w, h = q["bbox"]; D[pos[q["image_id"]]].append([x, y, x + w, y + h, q["score"], q["category_id"]])
    TP = ND = 0
    for d, g in zip(D, G):
        d = np.array(d).reshape(-1, 6); d = d[d[:, 4] >= a.thr]; d = d[np.argsort(-d[:, 4])]; hit = np.zeros(len(g), bool); ND += len(d)
        if len(d) and len(g):
            M = iou(d[:, :4], g[:, :4]) * (d[:, 5:6] == g[None, :, 4])
            for i in range(len(d)):
                j = np.where((M[i] >= a.iou) & ~hit)[0]
                if len(j): hit[j[np.argmax(M[i, j])]] = True; TP += 1
    NG = sum(len(g) for g in G); p, r = TP / ND, TP / NG
    return dict(precision=100 * p, recall=100 * r, F1=200 * p * r / (p + r))


R = pd.DataFrame([dict(file=os.path.basename(f), **prf(json.load(open(f)))) for f in a.preds])
print(R.round(2).to_string(index=False))
if a.out: R.to_csv(a.out, index=False)
