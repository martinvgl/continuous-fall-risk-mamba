"""
preprocessing/resample_to_30fps.py
------------------------------------
Resample keypoints to 30fps using linear interpolation.
Skips datasets already at 30fps.

Input:  data/processed/{dataset}/keypoints_norm/*.npy
Output: data/processed/{dataset}/keypoints_30fps/*.npy

Usage:
    python preprocessing/resample_to_30fps.py --dataset Le2i    # 25 -> 30
    python preprocessing/resample_to_30fps.py --dataset UP-Fall # 18 -> 30
    python preprocessing/resample_to_30fps.py --dataset URFD    # 30 -> 30 (skip)
"""

import argparse
import yaml
import numpy as np
from pathlib import Path
from scipy.interpolate import interp1d

CONFIG_PATH = Path("configs/datasets.yaml")
TARGET_FPS = 30


def resample_keypoints(kpts, src_fps, dst_fps):
    """Resample (N_src, J, 2) from src_fps to dst_fps."""
    N_src, n_joints, n_coords = kpts.shape
    duration = (N_src - 1) / src_fps

    t_src = np.arange(N_src) / src_fps
    N_dst = int(round(duration * dst_fps)) + 1
    t_dst = np.arange(N_dst) / dst_fps
    t_dst = t_dst[t_dst <= t_src[-1]]
    N_dst = len(t_dst)

    kpts_resampled = np.zeros((N_dst, n_joints, n_coords), dtype=np.float32)

    for j in range(n_joints):
        for c in range(n_coords):
            signal = kpts[:, j, c]
            valid = ~np.isnan(signal)

            if valid.sum() < 2:
                kpts_resampled[:, j, c] = np.nanmean(signal) if valid.any() else 0.0
                continue

            f = interp1d(t_src[valid], signal[valid],
                         kind='linear', fill_value='extrapolate')
            kpts_resampled[:, j, c] = f(t_dst)

    return kpts_resampled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--config", type=str, default=str(CONFIG_PATH))
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        full_config = yaml.safe_load(f)

    cfg = full_config["datasets"][args.dataset]
    src_fps = cfg["native_fps"]

    in_dir = Path(f"data/processed/{args.dataset}/keypoints_norm")
    out_dir = Path(f"data/processed/{args.dataset}/keypoints_30fps")

    # Skip if already at target FPS
    if src_fps == TARGET_FPS:
        print(f"{args.dataset} already at {TARGET_FPS}fps — creating symlink")
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        if out_dir.exists():
            print(f"  {out_dir} already exists")
        else:
            out_dir.symlink_to(in_dir.resolve())
            print(f"  {out_dir} -> {in_dir}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*_kpts.npy"))
    print(f"Resampling {args.dataset} — {len(files)} files, {src_fps} -> {TARGET_FPS}fps")

    total_src = 0
    total_dst = 0

    for f in files:
        kpts = np.load(f)
        N_src = kpts.shape[0]
        kpts_resampled = resample_keypoints(kpts, src_fps, TARGET_FPS)
        N_dst = kpts_resampled.shape[0]

        np.save(out_dir / f.name, kpts_resampled)
        print(f"  {f.name}: {N_src} -> {N_dst} frames")

        total_src += N_src
        total_dst += N_dst

    ratio = total_dst / total_src if total_src > 0 else 0
    print(f"\nTotal: {total_src} -> {total_dst} frames ({ratio:.2f}x)")
    print(f"Done.")


if __name__ == "__main__":
    main()
