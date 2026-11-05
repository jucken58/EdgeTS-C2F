"""Sensitivity of the test results to near-duplicate scenes (Section 4.8; Tables S13 and S21).

A test image is a near-duplicate if max(pHash, dHash) Hamming distance to its nearest train/val image is <= t (t = 10, 12).
AP is recomputed on the remaining images from the stored detections (no new inference), and c2f is compared with the other
methods per seed (paired t-test).

Usage:
  python neardup.py --gt gt_test.json --cache cache_test --neardup ../../data/neardup_test_vs_trainval.csv --out-dir posthoc_out
"""
import argparse, json, os, pickle, sys
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "evaluation"))
import protolib as P

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--neardup", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--thresholds", nargs="+", type=int, default=[10, 12])
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
gt = json.load(open(a.gt)); ids = [im["id"] for im in gt["images"]]; fn2id = {im["file_name"].rsplit(".", 1)[0]: im["id"] for im in gt["images"]}
nd = pd.read_csv(a.neardup, dtype=str); nd["m"] = nd[["phash_hamming", "dhash_hamming"]].astype(int).max(axis=1)
CFG = [(m, s) for m in ["full640", "full896", "full1024", "full1280", "c2f", "sahiA"] for s in range(5)] + [("sahiB", 0)]
rows = []
for t in [None] + a.thresholds:
    excl = set() if t is None else {fn2id[i] for i in nd[nd.m <= t].test_id}; keep = [i for i in ids if i not in excl]
    for m, s in CFG:
        fp = os.path.join(a.cache, f"{m}_s{s}.pkl")
        if not os.path.exists(fp): continue
        d = pickle.load(open(fp, "rb")); extra = {}
        if m == "c2f":
            w = np.array(d[1])[[i not in excl for i in ids]]; d = d[0]; extra = dict(win_mean=float(w.mean()), win0=float((w == 0).mean()), win2=float((w == 2).mean()))
        r = P.coco_eval(a.gt, P.to_coco(d, ids), img_ids=keep)
        rows.append(dict(threshold="none" if t is None else t, n_images=len(keep), method=m, seed=s, AP=r["AP"], AP50=r["AP50"], AP_S=r["AP_S"], **extra))
        print(rows[-1], flush=True)
D = pd.DataFrame(rows); D.to_csv(os.path.join(a.out_dir, "neardup_test.csv"), index=False)
S = []
for t, g in D.groupby("threshold", sort=False):
    for b in ["full1280", "full1024", "full896", "sahiA"]:
        for met in ["AP", "AP_S"]:
            x = g[g.method == "c2f"].set_index("seed")[met]; y = g[g.method == b].set_index("seed")[met]; k = x.index.intersection(y.index)
            if len(k) < 2: continue
            diff = x[k] - y[k]; ci = stats.t.interval(0.95, len(k) - 1, diff.mean(), diff.std(ddof=1) / np.sqrt(len(k)))
            S.append(dict(threshold=t, n_images=g.n_images.iloc[0], comparison=f"c2f-{b}", metric=met, n_seeds=len(k), diff=diff.mean(), lo=ci[0], hi=ci[1], p_paired=stats.ttest_rel(x[k], y[k]).pvalue))
S = pd.DataFrame(S); S.to_csv(os.path.join(a.out_dir, "neardup_stats.csv"), index=False)
D["threshold"] = D.threshold.astype(str); A = D.groupby(["threshold", "method"]).AP.mean().unstack(0)
A["diff_t12"] = A["12"] - A["none"] if "12" in A else np.nan; A.to_csv(os.path.join(a.out_dir, "neardup_absolute_ap.csv"))
print(S.round(3).to_string(index=False)); print(A.round(2).to_string())
