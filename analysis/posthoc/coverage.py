"""Post-hoc analyses of the five-seed test detections (Figure 4, Tables S14, S15, S19).

(1) Precision, recall and F1 at the deployment threshold (score >= 0.25, IoU >= 0.5, class-aware), per method and seed.
(2) Two-stage coverage: for every GT sign, whether its centre lies in a refined window (16-px fusion margin excluded at inner
    borders) and whether coarse 640, full-frame 1280 and c2f detect it, by size (sqrt(area) in the original image).
(3) Signs outside the refined windows: whether the coarse pass produced a candidate (score >= tau, IoU >= 0.3, any class)
    and how many windows were used in that image.

Usage:
  python coverage.py --gt gt_test.json --cache cache_test --out-dir posthoc_out [--seeds 0 1 2 3 4]
cache_test is the --cache directory of evaluation/evaluate.py.
"""
import argparse, json, os, pickle, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "evaluation"))
import protolib as P
from gtmatch import load_gt, match, in_windows, iou

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4]); ap.add_argument("--tau", type=float, default=0.05)
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
_, ids, G = load_gt(a.gt); NG = sum(len(g) for g in G)
L = lambda n: pickle.load(open(os.path.join(a.cache, n + ".pkl"), "rb"))
prf, cov, outside = [], [], []
for s in a.seeds:
    D = {m: L(f"{m}_s{s}") for m in ["full640", "full896", "full1024", "full1280", "sahiA"] if os.path.exists(os.path.join(a.cache, f"{m}_s{s}.pkl"))}
    D["c2f"] = L(f"c2f_s{s}")[0]; hits = {}
    for m, dets in D.items():
        TP = ND = 0; H = []
        for d, g in zip(dets, G): tp, nd, h = match(d, g); TP += tp; ND += nd; H.append(h)
        p, r = TP / max(ND, 1), TP / NG; prf.append(dict(method=m, seed=s, precision=100 * p, recall=100 * r, F1=200 * p * r / (p + r))); hits[m] = H
    co = D["full640"]
    for j, g in enumerate(G):
        if not len(g): continue
        cand = co[j][co[j][:, 4] >= a.tau]; wins = P.greedy_windows(cand, 1024, 2); inside = in_windows(g, wins)
        sz = np.sqrt((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))
        hasc = (iou(g[:, :4], cand[:, :4]).max(1) >= 0.3) if len(cand) else np.zeros(len(g), bool)
        for q in range(len(g)):
            cov.append(dict(seed=s, inwin=bool(inside[q]), size=float(sz[q]), nwin=len(wins), coarse=bool(hits["full640"][j][q]),
                            full1280=bool(hits["full1280"][j][q]), c2f=bool(hits["c2f"][j][q])))
            if not inside[q]: outside.append(dict(seed=s, has_candidate=bool(hasc[q]), n_windows=len(wins), size=float(sz[q])))
PRF = pd.DataFrame(prf); PRF.to_csv(os.path.join(a.out_dir, "prf_conf025.csv"), index=False)
CV = pd.DataFrame(cov); CV["size_bin"] = pd.cut(CV["size"], [0, 16, 32, 1e9], labels=["<16", "16-32", ">=32"], right=False)
CS = CV.groupby(["inwin", "size_bin"], observed=True).agg(n=("c2f", "size"), coarse=("coarse", "mean"), full1280=("full1280", "mean"), c2f=("c2f", "mean")).reset_index()
CS["n"] = CS["n"] / len(a.seeds); CS[["coarse", "full1280", "c2f"]] *= 100; CS.to_csv(os.path.join(a.out_dir, "coverage.csv"), index=False)
OW = pd.DataFrame(outside); OW.to_csv(os.path.join(a.out_dir, "outside_windows.csv"), index=False)
S = dict(gt_in_windows_pct=100 * CV.inwin.mean(), gt_in_windows_small_pct=100 * CV[CV["size"] < 16].inwin.mean(), outside_per_seed=len(OW) / len(a.seeds),
         outside_no_candidate_pct=100 * (~OW.has_candidate).mean(), outside_candidate_two_windows_pct=100 * (OW.has_candidate & (OW.n_windows == 2)).mean(),
         outside_candidate_fewer_windows_pct=100 * (OW.has_candidate & (OW.n_windows < 2)).mean())
json.dump(S, open(os.path.join(a.out_dir, "coverage_summary.json"), "w"), indent=1)
print(PRF.groupby("method")[["precision", "recall", "F1"]].mean().round(2).to_string()); print(CS.round(1).to_string(index=False)); print(json.dumps({k: round(v, 2) for k, v in S.items()}))
