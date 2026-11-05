"""Board energy per image (Section 3.8; Table 8, Tables S4, S10, S11).

tegrastats logs the whole run, including the JPEG decoding of every image on the CPU, which is excluded from the latency.
The paper therefore reports
    mJ_corrected = mJ_run_per_img - decode baseline,
where mJ_run_per_img is the board energy of the whole logged run divided by the processed images (timed + warm-up), and the
decode baseline is the same quantity for decode-only runs (gpu_pipe.py --mode decodeonly; measure.sh ... events).

Usage:
  python energy.py --runs timing/standard_s{1,2,3} [--runs-fused timing/fused_s{1,2,3}] --decode timing/events_s{1,2} [--out energy.csv]
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import METHODS, find, run_energy

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="standard-pipeline sessions (tegrastats logs next to the summaries)")
ap.add_argument("--runs-fused", nargs="*", default=[])
ap.add_argument("--decode", nargs="+", required=True, help="directories with decode_*_summary.json and decode_*_tegrastats.log")
ap.add_argument("--out")
a = ap.parse_args()

dec = []
for d in a.decode:
    for sj in sorted(glob.glob(os.path.join(d, "decode*_summary.json"))):
        n = json.load(open(sj))["n"]; dec.append(run_energy(sj.replace("_summary.json", "_tegrastats.log"), n)["mJ_run_per_img"])
DEC = float(np.mean(dec))
print(f"decode baseline: {DEC:.1f} mJ per image (mean of {len(dec)} decode-only runs, range {min(dec):.1f}-{max(dec):.1f})")
rows = []
for pipe, dirs in [("standard", a.runs), ("fused", a.runs_fused)]:
    for s, d in enumerate(dirs, 1):
        for m in METHODS:
            sj = find(d, m, ("", "img_", "time_", "sync_"))
            if not sj: continue
            S = json.load(open(sj)); e = run_energy(sj.replace("_summary.json", "_tegrastats.log"), S["n"])
            rows.append(dict(pipeline=pipe, session=s, method=m, wall_ms=S["wall_ms"]["mean"], **e, decode_baseline_mJ=DEC, mJ_corrected=e["mJ_run_per_img"] - DEC))
T = pd.DataFrame(rows)
M = T.groupby(["pipeline", "method"], sort=False)[["wall_ms", "P_W", "mJ_run_per_img", "mJ_corrected"]].mean()
print(M.round(1).to_string())
if a.out: T.to_csv(a.out, index=False)
