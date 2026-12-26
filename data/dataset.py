"""
data/dataset.py
---------------
Shared PyTorch Dataset for windowed skeleton sequences (OmniFall + legacy).

Used by:
    training/train.py      — train and validation splits
    evaluation/evaluate.py — test split

Data format:
    X_*.npy     : float32 (N, T, 13, 2)
    y_*.npy     : int8    (N,)      last-frame label in {-1, 0, 1}
    y_seq_*.npy : int8    (N, T)    per-frame labels in {-1, 0, 1}   (optional)

Label semantics (continuous-risk / OmniFall mapping):
    -1 = stable
     0 = transient (is falling)
     1 = fall (on ground)

Frame-level risk target (soft ramp, built in make_windows.py):
    stable    -> 0.0
    transient -> linear ramp 0.0 -> 1.0 across the fall transition
    fall       -> 1.0
    -> a smooth, progressively rising latent-risk curve for assistive robotics.

__getitem__ returns:
    (x, y, risk_seq)
        x        : (T, 13, 2) float32
        y        : ()         long, last-frame class in {0,1,2}  (kept for compat)
        risk_seq : (T,)       float32 in [0,1]                   (soft target)

If risk_seq_*.npy is not available, falls back to a binary target built from
y_seq (transient/fall = 1), or broadcasts the last-frame label.

Augmentations (training only):
    Gaussian noise, horizontal flip, random scale, joint dropout.
"""

import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset


# COCO 13-joint left/right pairs (after removing eyes/ears)
#   0=nose, 1=L.shoulder, 2=R.shoulder, 3=L.elbow, 4=R.elbow,
#   5=L.wrist, 6=R.wrist, 7=L.hip, 8=R.hip,
#   9=L.knee, 10=R.knee, 11=L.ankle, 12=R.ankle
FLIP_PAIRS = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
]


def _risk_target_from_labels(labels):
    """
    BCE-A mapping: {-1 stable} -> 0.0, {0 transient, 1 fall} -> 1.0
    labels: tensor of shape (...,) with values in {-1, 0, 1}
    returns float tensor same shape in {0.0, 1.0}
    """
    return (labels >= 0).float()


class SkeletonWindowDataset(Dataset):
    """
    Windowed skeleton keypoints with frame-level risk targets.

    Args:
        X_path      : path to X_*.npy        (N, T, 13, 2)
        y_path      : path to y_*.npy        (N,)   last-frame label {-1,0,1}
        risk_path   : path to risk_seq_*.npy (N, T) soft target in [0,1]
                      (preferred; the progressively-rising latent-risk curve)
        y_seq_path  : path to y_seq_*.npy    (N, T) per-frame labels {-1,0,1}
                      (fallback if risk_path is missing)
        augment     : apply random augmentations (training only)
    """

    def __init__(self, X_path: str, y_path: str,
                 risk_path: str = None,
                 y_seq_path: str = None,
                 augment: bool = False,
                 noise_std: float = 0.02,
                 flip_prob: float = 0.5,
                 scale_range: tuple = (0.85, 1.15),
                 dropout_prob: float = 0.05):
        self.X = torch.from_numpy(np.load(X_path)).float()       # (N, T, 13, 2)
        y_raw = torch.from_numpy(np.load(y_path)).long()         # (N,) in {-1,0,1}
        self.y = y_raw + 1                                       # -> {0,1,2} (compat)

        # Per-frame risk target — prefer the precomputed soft ramp
        if risk_path is not None and Path(risk_path).exists():
            self.risk_seq = torch.from_numpy(np.load(risk_path)).float()  # (N, T) in [0,1]
        elif y_seq_path is not None and Path(y_seq_path).exists():
            # Fallback: binary target from per-frame labels
            y_seq = torch.from_numpy(np.load(y_seq_path)).long()  # (N, T) in {-1,0,1}
            self.risk_seq = _risk_target_from_labels(y_seq)       # (N, T) in {0.,1.}
        else:
            # Last resort: broadcast last-frame label across the window
            T = self.X.shape[1]
            risk_last = _risk_target_from_labels(y_raw)           # (N,)
            self.risk_seq = risk_last[:, None].repeat(1, T)       # (N, T)

        self.augment = augment
        self.noise_std = noise_std
        self.flip_prob = flip_prob
        self.scale_range = scale_range
        self.dropout_prob = dropout_prob

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x = self.X[idx]              # (T, 13, 2)
        y = self.y[idx]              # ()  in {0,1,2}
        risk_seq = self.risk_seq[idx]  # (T,) in {0.,1.}

        if self.augment:
            x = self._apply_augmentation(x)

        return x, y, risk_seq

    def _apply_augmentation(self, x):
        x = x.clone()

        # 1. Gaussian noise
        if self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std

        # 2. Horizontal flip (swap L/R joints, negate x)
        if torch.rand(1).item() < self.flip_prob:
            for l, r in FLIP_PAIRS:
                x[:, l, :], x[:, r, :] = x[:, r, :].clone(), x[:, l, :].clone()
            x[:, :, 0] = -x[:, :, 0]

        # 3. Random scale
        scale = torch.empty(1).uniform_(*self.scale_range).item()
        x = x * scale

        # 4. Joint dropout (never drop nose)
        if self.dropout_prob > 0:
            drop_mask = torch.rand(13) < self.dropout_prob
            drop_mask[0] = False
            if drop_mask.any():
                x[:, drop_mask, :] = 0.0

        return x


# Backwards-compatible alias (old code imports URFDDataset)
URFDDataset = SkeletonWindowDataset