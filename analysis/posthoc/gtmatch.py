"""Ground truth loading and class-aware matching shared by the post-hoc scripts."""
import json
import numpy as np


def load_gt(path):
    """Image ids in file order and per-image arrays [x1, y1, x2, y2, class] (class = category_id - 1)."""
    gt = json.load(open(path)); ids = [im["id"] for im in gt["images"]]; pos = {i: j for j, i in enumerate(ids)}
    G = [[] for _ in ids]
    for q in gt["annotations"]:
        x, y, w, h = q["bbox"]; G[pos[q["image_id"]]].append([x, y, x + w, y + h, q["category_id"] - 1])
    return gt, ids, [np.array(g, float).reshape(-1, 5) for g in G]


def iou(a, b):
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0]); yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2]); yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None); ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


def match(d, g, thr=0.25, iou_thr=0.5):
    """Greedy class-aware matching in descending score order; returns (TP, detections kept, hit flag per GT box)."""
    d = d[d[:, 4] >= thr]; d = d[np.argsort(-d[:, 4])]; hit = np.zeros(len(g), bool); tp = 0
    if len(d) and len(g):
        M = iou(d[:, :4], g[:, :4]) * (d[:, 5:6] == g[None, :, 4])
        for i in range(len(d)):
            j = np.where((M[i] >= iou_thr) & ~hit)[0]
            if len(j): hit[j[np.argmax(M[i, j])]] = True; tp += 1
    return tp, len(d), hit


def in_windows(g, wins, S=1024, margin=16, W=2048, H=2048):
    """GT boxes whose centre lies in a refined window, excluding the 16-px fusion margin at inner window borders."""
    cx, cy = (g[:, 0] + g[:, 2]) / 2, (g[:, 1] + g[:, 3]) / 2; inside = np.zeros(len(g), bool)
    for x0, y0 in wins:
        lx = x0 + (margin if x0 > 0 else 0); rx = x0 + S - (margin if x0 + S < W else 0)
        ly = y0 + (margin if y0 > 0 else 0); ry = y0 + S - (margin if y0 + S < H else 0)
        inside |= (cx >= lx) & (cx < rx) & (cy >= ly) & (cy < ry)
    return inside
