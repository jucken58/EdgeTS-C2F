"""Latency (or energy) of c2f relative to the full-frame curve at matched accuracy, with a seed-level bootstrap (Sections 4.2
and 4.6; Table S22).

The full-frame methods (640-1280) define a curve of cost against five-seed mean AP; the curve is evaluated at the AP of c2f
by linear or monotone cubic (PCHIP) interpolation, and pct = 100 (cost_c2f / curve - 1). For the interval, the seeds are
resampled with replacement as whole groups (all methods keep their shared seeds), 4000 times with numpy default_rng(0);
the costs are kept at their session means.

Usage:
  python bootstrap.py --acc acc_test.csv [more.csv ...] --cost cost.csv [--col wall_ms] [--n 4000]
acc_test.csv: columns method, seed, AP (evaluation/evaluate.py; split == test rows are used if a split column exists).
Several accuracy files are concatenated (e.g. seeds 0 and seeds 1-4 of one method).
cost.csv: columns method and the cost column, e.g. the per-session output of energy.py (averaged over sessions here).
"""
import argparse
import numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator

FULL = ["full640", "full896", "full1024", "full1280"]
ap = argparse.ArgumentParser()
ap.add_argument("--acc", nargs="+", required=True); ap.add_argument("--cost", required=True); ap.add_argument("--col", default="wall_ms")
ap.add_argument("--pipeline", help="filter the cost file by its pipeline column (standard or fused)")
ap.add_argument("--n", type=int, default=4000); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
acc = pd.concat([pd.read_csv(x) for x in a.acc], ignore_index=True)
if "split" in acc: acc = acc[acc.split == "test"]
A = acc[acc.method.isin(FULL + ["c2f"])].pivot_table(index="seed", columns="method", values="AP")
assert not A.isna().any().any(), "every method needs the same seeds:\n" + A.to_string()
C = pd.read_csv(a.cost)
if a.pipeline: C = C[C.pipeline == a.pipeline]
C = C.groupby("method")[a.col].mean()


def interp(ap_full, y_full, x0, kind):
    o = np.argsort(ap_full); x, y = np.asarray(ap_full)[o], np.asarray(y_full)[o]
    if x0 > x[-1]: return np.nan
    return float(np.interp(x0, x, y)) if kind == "linear" else float(PchipInterpolator(x, y)(x0))


rng = np.random.default_rng(a.seed); m0 = A.mean()
boot = [A.iloc[rng.integers(0, len(A), len(A))].mean() for _ in range(a.n)]
for kind in ["linear", "pchip"]:
    pt = interp(m0[FULL], C[FULL], m0["c2f"], kind); v = []
    for b in boot:
        c = interp(b[FULL], C[FULL], b["c2f"], kind)
        if not np.isnan(c): v.append(100 * (C["c2f"] / c - 1))
    print(f"{kind:6s}: curve {pt:.2f}, c2f {C['c2f']:.2f}, pct {100 * (C['c2f'] / pt - 1):+.1f}%, "
          f"95% range {np.percentile(v, 2.5):+.1f}% to {np.percentile(v, 97.5):+.1f}% ({len(v)}/{a.n} valid resamples, {len(A)} seeds)")
