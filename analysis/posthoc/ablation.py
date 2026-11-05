"""Ablation studies on the validation set, five seeds (Section 4.5; Figure 5, Table S6).

(1) Refiner scale: refiner weights trained at 640/896/1024/1280 on the same greedy 1024-px windows (input 640), K = 1 and 2;
    scale_ratio = training scale mismatch of the refiner (1.0 = matched).
(2) Window selection with the 1280 refiner: fixed centre window, two fixed windows, oracle windows from the GT, greedy K = 1, 2.

Usage:
  python ablation.py --images TT100K45/images/val --gt gt_val.json --weights weights --cache cache_val --out ablation_val.csv
cache_val is the --cache directory of evaluation/evaluate.py for the validation set (coarse 640 detections); the refined
windows are cached there as well.
"""
import argparse, json, os, pickle, sys, time
import numpy as np, cv2, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "evaluation"))
import protolib as P

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True); ap.add_argument("--gt", required=True); ap.add_argument("--weights", required=True)
ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True); ap.add_argument("--model", default="yolo11n")
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
a = ap.parse_args(); os.makedirs(a.cache, exist_ok=True)
gt = json.load(open(a.gt)); ids = [im["id"] for im in gt["images"]]; files = [os.path.join(a.images, im["file_name"]) for im in gt["images"]]
by = {}
for q in gt["annotations"]: by.setdefault(q["image_id"], []).append(q)
W = lambda size, s: os.path.join(a.weights, f"{a.model}_{size}_s{s}.pt")
rows = []


def ev(dets, **kw):
    r = P.coco_eval(a.gt, P.to_coco(dets, ids)); rc, _ = P.recall_by_size(a.gt, dets, ids); r.update(rc); r.update(kw); rows.append(r)
    print(kw, r["AP"], r["AP_S"], time.strftime("%H:%M"), flush=True); pd.DataFrame(rows).to_csv(a.out, index=False)


def coarse(s):
    fp = os.path.join(a.cache, f"full640_s{s}.pkl")
    if not os.path.exists(fp):
        m = P.load_model(W(640, s)); d = []
        for i in range(0, len(files), 16): d += P.predict(m, [cv2.imread(f) for f in files[i:i + 16]], 640, batch=8)
        pickle.dump(d, open(fp, "wb"))
    return pickle.load(open(fp, "rb"))


def refine(tag, s, wk, winfn):
    fp = os.path.join(a.cache, f"{tag}_w{wk}_s{s}.pkl"); co = coarse(s)
    if not os.path.exists(fp):
        m = P.load_model(W(wk, s)); rec = []
        for j, f in enumerate(files):
            wins = winfn(j, co[j]); img = cv2.imread(f)
            rec.append((wins, P.predict(m, [img[y0:y0 + 1024, x0:x0 + 1024] for x0, y0 in wins], 640, batch=8) if wins else []))
        pickle.dump(rec, open(fp, "wb"))
    return pickle.load(open(fp, "rb")), co


greedy = lambda j, co: P.greedy_windows(co[co[:, 4] >= 0.05], 1024, 2)
oracle = lambda j, co: P.greedy_windows(np.array([[q["bbox"][0], q["bbox"][1], q["bbox"][0] + q["bbox"][2], q["bbox"][1] + q["bbox"][3], 1, 0]
                                                  for q in by.get(ids[j], [])], np.float32).reshape(-1, 6), 1024, 2)
for s in a.seeds:
    for wk in ["640", "896", "1024", "1280"]:
        rec, co = refine("greedyK2", s, wk, greedy)
        for K in [1, 2]:
            ev([P.fuse_replace(co[j], rec[j][1][:K], rec[j][0][:K], 1024) for j in range(len(files))], study="scale", refiner=wk,
               scale_ratio={"640": 2.0, "896": 1.43, "1024": 1.25, "1280": 1.0}[wk], K=K, seed=s)
    for tag, fn in [("center", lambda j, co: [(512, 512)]), ("band2", lambda j, co: [(0, 512), (1024, 512)]), ("oracle", oracle)]:
        rec, co = refine(tag, s, "1280", fn)
        ev([P.fuse_replace(co[j], rec[j][1], rec[j][0], 1024) for j in range(len(files))], study="window", selector=tag,
           win_mean=float(np.mean([len(r[0]) for r in rec])), seed=s)
    rec, co = refine("greedyK2", s, "1280", greedy)
    for K in [1, 2]:
        ev([P.fuse_replace(co[j], rec[j][1][:K], rec[j][0][:K], 1024) for j in range(len(files))], study="window", selector=f"greedyK{K}",
           win_mean=float(np.mean([len(r[0][:K]) for r in rec])), seed=s)
