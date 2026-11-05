"""End-to-end cost model of the paper (Section 3.6, Equations (2)-(3); Table 7, Table S16, Table S17, Figure 6).

Every method is split as T = U + E + O:
  T  mean latency of the standard pipeline with stage synchronization (--standard sessions),
  U  upload time of the frame (same sessions),
  E  engine device time measured with CUDA events in runs with --nosync --events (--events sessions); for c2f the coarse
     engine plus all refinement engine calls,
  O  = T - U - E, the non-engine overhead (pre-processing, decoding, NMS, selection, fusion, launch and synchronization).
For c2f (c) against full-frame 1280 (f):  rho(k) = (U_c + E_c + k O_c) / (U_f + E_f + k O_f).
k_be solves rho(k) = 1 and k_15 solves rho(k) = 0.85. With --fused sessions the factor is back-solved per method,
k_m = (T_fused,m - U_m - E_m) / O_m; the mean of the c2f and full1280 values is used to predict the fused latency of the
other methods (out-of-sample test).

Usage:
  python cost_model.py --standard timing/standard_s{1,2,3} --events timing/events_s{1,2} --fused timing/fused_s{1,2,3} [--out cost.json]
YOLO11s with the factor calibrated on YOLO11n (Table 7): add --k 0.610.
The directories are those written by deployment/measure.sh (standard sync, standard events, fused).
"""
import argparse, json, os, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_sessions

ap = argparse.ArgumentParser()
ap.add_argument("--standard", nargs="+", required=True, help="standard-pipeline sessions with stage synchronization")
ap.add_argument("--events", nargs="+", required=True, help="standard-pipeline sessions run with --nosync --events")
ap.add_argument("--fused", nargs="*", default=[], help="fused-pipeline sessions (optional)")
ap.add_argument("--k", type=float, help="overhead factor for the fused predictions instead of the back-solved mean (e.g. the YOLO11n value when testing YOLO11s)")
ap.add_argument("--out", help="write all components to this JSON file")
a = ap.parse_args()

T = load_sessions(a.standard)
EV = load_sessions(a.events, prefixes=("nosync_", "events_", ""))
F = load_sessions(a.fused) if a.fused else {}


def parts(m):
    U = T[m]["upload"]; E = EV[m]["eng_main"] + (EV[m].get("eng_ref", 0.0) if m == "c2f" else 0.0)
    return dict(T=T[m]["wall"], U=U, E=E, O=T[m]["wall"] - U - E)


c, f = parts("c2f"), parts("full1280")
rho = lambda k: (c["U"] + c["E"] + k * c["O"]) / (f["U"] + f["E"] + k * f["O"])
R = dict(c2f=c, full1280=f, dE=f["E"] - c["E"], dO=c["O"] - f["O"], rho1=rho(1.0),
         k_be=brentq(lambda k: rho(k) - 1, 0, 20), k_15=brentq(lambda k: rho(k) - 0.85, 0, 20),
         c2f_E_coarse=EV["c2f"]["eng_main"], c2f_E_refine=EV["c2f"].get("eng_ref"))
print("standard pipeline, mean latency (ms):", {m: round(v["wall"], 2) for m, v in T.items()})
for n, p in [("c2f", c), ("full1280", f)]:
    print(f"{n:9s} T {p['T']:.2f} = U {p['U']:.2f} + E {p['E']:.2f} + O {p['O']:.2f} ms")
print(f"c2f engine: coarse {R['c2f_E_coarse']:.2f} ms, refinement {R['c2f_E_refine']:.2f} ms (CUDA events)")
print(f"dE (engine time saved) {R['dE']:.3f} ms, dO (extra overhead) {R['dO']:.3f} ms")
print(f"rho(1) = {R['rho1']:.3f}   k_be = {R['k_be']:.2f}   k_15 = {R['k_15']:.2f}")
if F:
    kf = (F["full1280"]["wall"] - f["U"] - f["E"]) / f["O"]; kc = (F["c2f"]["wall"] - c["U"] - c["E"]) / c["O"]; k = (kf + kc) / 2 if a.k is None else a.k
    R.update(k_full1280=kf, k_c2f=kc, k=k, ratio_pred=rho(k), ratio_meas=F["c2f"]["wall"] / F["full1280"]["wall"])
    print("fused pipeline, mean latency (ms):", {m: round(v["wall"], 2) for m, v in F.items()})
    print(f"back-solved k: full1280 {kf:.3f}, c2f {kc:.3f}, used k {k:.3f}; rho(k) = {rho(k):.3f}, measured {R['ratio_meas']:.3f}")
    oos = []
    for m in F:
        if m in T and m in EV:
            p = parts(m); pred = p["U"] + p["E"] + k * p["O"]; meas = F[m]["wall"]
            oos.append(dict(method=m, calibration=a.k is None and m in ("c2f", "full1280"), measured=meas, predicted=pred, error_pct=100 * (pred / meas - 1)))
            print(f"  {m:9s} fused measured {meas:6.2f}  predicted {pred:6.2f}  error {100 * (pred / meas - 1):+5.1f}%" + ("  (calibration)" if a.k is None and m in ("c2f", "full1280") else ""))
    R["out_of_sample"] = oos
if a.out: json.dump(R, open(a.out, "w"), indent=1)
