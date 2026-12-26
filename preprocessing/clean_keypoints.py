"""
preprocessing/clean_keypoints.py
----------------------------------
Unified keypoint cleaning for all datasets.
Interpolate NaN, remove outliers, Butterworth filter.

Uses native FPS from datasets.yaml for correct Butterworth cutoff.

Input:  data/processed/{dataset}/keypoints/*.npy
Output: data/processed/{dataset}/keypoints_clean/*.npy

Usage:
    python preprocessing/clean_keypoints.py --dataset UP-Fall
    python preprocessing/clean_keypoints.py --dataset Le2i
"""

import argparse
import yaml
import numpy as np
from scipy.signal import butter, filtfilt
from pathlib import Path

CONFIG_PATH = Path("configs/datasets.yaml")
BUTTERWORTH_FC = 10
BUTTERWORTH_ORDER = 2


def interpolate_keypoints(kpts):
    T, J, C = kpts.shape
    out = kpts.copy()
    for j in range(J):
        for c in range(C):
            data = out[:, j, c]
            valid = ~np.isnan(data)
            if valid.sum() == 0:
                continue
            x = np.arange(T)
            out[:, j, c] = np.interp(x, x[valid], data[valid])
    return out


def remove_outliers(kpts):
    out = kpts.copy()
    T, J, _ = out.shape
    diff = out[1:] - out[:-1]
    speed = np.linalg.norm(diff, axis=-1)
    vals = speed[~np.isnan(speed)]
    if len(vals) == 0:
        return out
    threshold = np.percentile(vals, 99)
    for j in range(J):
        for t in range(T - 1):
            if speed[t, j] > threshold:
                out[t + 1, j, :] = np.nan
    return out


def butterworth_filter(kpts, fps):
    T, J, C = kpts.shape
    nyq = 0.5 * fps
    if BUTTERWORTH_FC >= nyq:
        return kpts  # can't filter above Nyquist
    b, a = butter(BUTTERWORTH_ORDER, BUTTERWORTH_FC / nyq, btype='low')
    out = kpts.copy()
    for j in range(J):
        for c in range(C):
            data = out[:, j, c]
            if not np.isnan(data).any() and len(data) > 12:
                out[:, j, c] = filtfilt(b, a, data)
    return out


def clean_keypoints(kpts, fps):
    kpts = interpolate_keypoints(kpts)
    kpts = remove_outliers(kpts)
    kpts = interpolate_keypoints(kpts)
    kpts = butterworth_filter(kpts, fps)
    return kpts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--config", type=str, default=str(CONFIG_PATH))
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        full_config = yaml.safe_load(f)

    cfg = full_config["datasets"][args.dataset]
    fps = cfg["native_fps"]

    in_dir = Path(f"data/processed/{args.dataset}/keypoints")
    out_dir = Path(f"data/processed/{args.dataset}/keypoints_clean")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*_kpts.npy"))
    print(f"Cleaning {args.dataset} — {len(files)} files, fps={fps}")

    for f in files:
        kpts = np.load(f)
        nan_before = np.isnan(kpts).sum()
        kpts_clean = clean_keypoints(kpts, fps)
        nan_after = np.isnan(kpts_clean).sum()
        np.save(out_dir / f.name, kpts_clean)
        print(f"  {f.name}: NaN {nan_before} -> {nan_after}")

    print(f"\nDone. Next: python preprocessing/normalize_keypoints.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()
