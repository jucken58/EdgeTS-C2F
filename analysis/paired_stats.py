"""Paired comparison of c2f with the other methods over seeds (Table 3).

c2f and the full-frame models of the same seed share weights (the 1280 model is the c2f refiner), so the primary test is a
paired t-test over seeds; Welch's t-test is reported as a sensitivity analysis.

Usage:
  python paired_stats.py --acc acc_test.csv [more.csv ...] [--out paired_stats.csv]
"""
import argparse
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument("--acc", nargs="+", required=True); ap.add_argument("--out")
ap.add_argument("--baselines", nargs="+", default=["full1280", "full1024", "full896", "sahiA"])
a = ap.parse_args()
te = pd.concat([pd.read_csv(x) for x in a.acc], ignore_index=True)
if "split" in te: te = te[te.split == "test"]
rows = []
for b in a.baselines:
    for met in ["AP", "AP_S"]:
        x = te[te.method == "c2f"].set_index("seed")[met]; y = te[te.method == b].set_index("seed")[met]; k = x.index.intersection(y.index); d = x[k] - y[k]
        ci = stats.t.interval(0.95, len(k) - 1, d.mean(), d.std(ddof=1) / np.sqrt(len(k)))
        rows.append(dict(comparison=f"c2f-{b}", metric=met, n=len(k), per_seed=";".join(f"{v:+.2f}" for v in d), diff=d.mean(), lo=ci[0], hi=ci[1],
                         p_paired=stats.ttest_rel(x[k], y[k]).pvalue, p_welch=stats.ttest_ind(x, y, equal_var=False).pvalue))
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False))
if a.out: R.to_csv(a.out, index=False)
