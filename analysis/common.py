"""Helpers shared by the analysis scripts: reading the *_summary.json and *_tegrastats.log files written on the Jetson."""
import os, re, json, datetime as dt, numpy as np

METHODS = ["full640", "full896", "full1024", "full1280", "c2f", "sahiA", "sahiB"]
FULL = ["full640", "full896", "full1024", "full1280"]
WARMUP = 100          # warm-up images processed before timing (gpu_pipe.py --warmup); they are part of the logged run


def find(d, m, prefixes):
    """Path of the summary of method m in directory d; file names are <prefix><method>_summary.json."""
    for p in prefixes:
        f = os.path.join(d, f"{p}{m}_summary.json")
        if os.path.exists(f): return f
    return None


def load_sessions(dirs, prefixes=("", "img_", "time_", "sync_"), keys=("wall_ms", "upload_ms", "pre_ms", "inf_ms", "post_ms", "sel_ms", "ref_ms", "fuse_ms",
                                                                     "eng_main_ms", "eng_ref_ms", "engine_ms")):
    """Mean over sessions of the per-session means: {method: {key: value, 'n_sessions': k, 'win_hist': summed histogram}}."""
    out = {}
    for m in METHODS:
        S = [json.load(open(f)) for f in (find(d, m, prefixes) for d in dirs) if f]
        if not S: continue
        r = {k[:-3]: float(np.mean([s[k]["mean"] for s in S])) for k in keys if all(k in s for s in S)}
        r["n_sessions"] = len(S); r["win_hist"] = np.sum([np.array(s["win_hist"]) for s in S], 0).tolist(); r["n"] = int(S[0]["n"])
        out[m] = r
    return out


def run_energy(tegra_log, n_timed, warmup=WARMUP):
    """Board energy per processed image of one logged run (mJ): mean VDD_IN over the last contiguous block of the log
    (a gap > 5 s separates an earlier block) x its duration / (timed + warm-up images). Image decoding is included."""
    L = open(tegra_log).read().strip().split("\n")
    ts = np.array([dt.datetime.strptime(l[:19], "%m-%d-%Y %H:%M:%S").timestamp() for l in L])
    g = np.where(np.diff(ts) > 5)[0]; st = g[-1] + 1 if len(g) else 0
    P = np.mean([int(re.search(r"VDD_IN (\d+)mW", l).group(1)) for l in L[st:]]) / 1000
    dur = ts[-1] - ts[st] + 1
    return dict(P_W=float(P), dur_s=float(dur), mJ_run_per_img=float(P * dur * 1000 / (n_timed + warmup)))
