"""
preprocessing/normalize_keypoints.py
--------------------------------------
Unified body-relative normalization for all datasets.
Center = mean(left_shoulder, right_shoulder, left_hip, right_hip).

Input:  data/processed/{dataset}/keypoints_clean/*.npy
Output: data/processed/{dataset}/keypoints_norm/*.npy

Usage:
    python preprocessing/normalize_keypoints.py --dataset UP-Fall
"""

import argparse
import numpy as np
from pathlib import Path

# Joint indices after 13-joint selection (COCO order minus eyes/ears)
LSHOULDER, RSHOULDER, LHIP, RHIP = 1, 2, 7, 8


def normalize_skeleton(kpts):
    out = kpts.copy()
    center = (out[:, LSHOULDER] + out[:, RSHOULDER] +
              out[:, LHIP] + out[:, RHIP]) / 4.0
    out -= center[:, np.newaxis, :]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    args = parser.parse_args()

    in_dir = Path(f"data/processed/{args.dataset}/keypoints_clean")
    out_dir = Path(f"data/processed/{args.dataset}/keypoints_norm")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*_kpts.npy"))
    print(f"Normalizing {args.dataset} — {len(files)} files")

    for f in files:
        kpts = np.load(f)
        kpts_norm = normalize_skeleton(kpts)
        np.save(out_dir / f.name, kpts_norm)
        print(f"  {f.name} -> {kpts_norm.shape}")

    print(f"\nDone. Next: python preprocessing/resample_to_30fps.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()
