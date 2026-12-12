"""
Batch evaluation on a dataset folder.

Example (UIEB):
    python evaluate.py --raw data/UIEB/raw-890 --ref data/UIEB/reference-890 --limit 100
Example (EUVP paired):
    python evaluate.py --raw data/EUVP/Paired/underwater_dark/trainA \
                       --ref data/EUVP/Paired/underwater_dark/trainB
No ground truth (e.g. UIEB challenging-60):
    python evaluate.py --raw data/UIEB/challenging-60

Outputs (in --out):
    enhanced/<method>/<image>.png   every enhanced image
    metrics_per_image.csv           all scores
    metrics_summary.csv             mean score per method  -> put in your report
    comparisons/<image>.png         side-by-side grids     -> put in your report
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

from enhance import METHODS, to_float, to_uint8
from metrics import all_metrics

EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def find_ref(ref_dir, name):
    if not ref_dir:
        return None
    stem = os.path.splitext(name)[0]
    for ext in EXTS:
        p = os.path.join(ref_dir, stem + ext)
        if os.path.exists(p):
            return cv2.imread(p)
    return None


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_grid(tiles, cols=4):
    h, w = tiles[0].shape[:2]
    tiles = [cv2.resize(t, (w, h)) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder of degraded underwater images")
    ap.add_argument("--ref", default=None, help="folder of reference images (same file names)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0, help="only use first N images (0 = all)")
    ap.add_argument("--max-side", type=int, default=640, help="resize for speed (0 = original)")
    ap.add_argument("--grids", type=int, default=10, help="number of comparison grids to save")
    args = ap.parse_args()

    names = sorted(f for f in os.listdir(args.raw) if f.lower().endswith(EXTS))
    if args.limit:
        names = names[:args.limit]
    os.makedirs(os.path.join(args.out, "comparisons"), exist_ok=True)
    for m in METHODS:
        os.makedirs(os.path.join(args.out, "enhanced", m), exist_ok=True)

    rows = []
    for i, name in enumerate(names, 1):
        img = cv2.imread(os.path.join(args.raw, name))
        if img is None:
            continue
        if args.max_side and max(img.shape[:2]) > args.max_side:
            s = args.max_side / max(img.shape[:2])
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ref = find_ref(args.ref, name)
        if ref is not None:
            ref = cv2.resize(ref, (img.shape[1], img.shape[0]))

        rows.append({"image": name, "method": "Input (raw)", **all_metrics(img, ref)})
        tiles = [label(img, "Input")]
        for m, fn in METHODS.items():
            t0 = time.perf_counter()
            out = to_uint8(fn(to_float(img)))
            dt = time.perf_counter() - t0
            cv2.imwrite(os.path.join(args.out, "enhanced", m, os.path.splitext(name)[0] + ".png"), out)
            rows.append({"image": name, "method": m, "time_s": dt, **all_metrics(out, ref)})
            tiles.append(label(out, m))
        if ref is not None:
            tiles.append(label(ref, "Reference"))
        if i <= args.grids:
            cv2.imwrite(os.path.join(args.out, "comparisons", os.path.splitext(name)[0] + ".png"),
                        make_grid(tiles))
        print(f"[{i}/{len(names)}] {name}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "metrics_per_image.csv"), index=False)
    summary = df.drop(columns="image").groupby("method", sort=False).mean().round(4)
    summary.to_csv(os.path.join(args.out, "metrics_summary.csv"))
    print("\nMean scores (higher is better):\n")
    print(summary.to_string())


if __name__ == "__main__":
    main()
