"""Nearest train/val image of every test image by 64-bit pHash (DCT of the 32x32 grey image) and 64-bit dHash, as in the
companion study (Section 4.8). Writes test_id, nearest_trainval_id, phash_hamming, dhash_hamming; the result for TT100K45
is included as data/neardup_test_vs_trainval.csv.

Usage:
  python neardup_hash.py --images TT100K45/images --out neardup_test_vs_trainval.csv
"""
import argparse, csv, os
import numpy as np
from PIL import Image
from scipy.fft import dct
from concurrent.futures import ThreadPoolExecutor


def h(p):
    im = Image.open(p); im.draft("L", (256, 256)); g = np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].flatten(); ph = d > np.median(d[1:])
    s = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16); dh = (s[:, 1:] > s[:, :-1]).flatten()
    return ph, dh


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    lst = lambda sp: sorted(os.path.join(a.images, sp, f) for f in os.listdir(os.path.join(a.images, sp)) if f.endswith(".jpg"))
    tr = lst("train") + lst("val"); te = lst("test")
    with ThreadPoolExecutor(8) as ex: H = list(ex.map(h, tr + te, chunksize=32))
    PH = np.array([x[0] for x in H]); DH = np.array([x[1] for x in H]); n = len(tr); rows = []
    for j in range(len(te)):
        dp = (PH[:n] != PH[n + j]).sum(1); dd = (DH[:n] != DH[n + j]).sum(1); k = int(np.argmin(dp + dd))
        rows.append((os.path.basename(te[j])[:-4], os.path.basename(tr[k])[:-4], int(dp[k]), int(dd[k])))
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["test_id", "nearest_trainval_id", "phash_hamming", "dhash_hamming"]); w.writerows(sorted(rows, key=lambda r: r[2] + r[3]))
    print(f"{len(te)} test images, {n} train/val images; near-duplicates (max distance <= 12): {sum(max(r[2], r[3]) <= 12 for r in rows)}")
