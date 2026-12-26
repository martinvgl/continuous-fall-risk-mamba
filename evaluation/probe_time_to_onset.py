"""
evaluation/probe_time_to_onset.py
---------------------------------
Probe whether the trained latent h(t) encodes TIME-TO-ONSET: how many frames
remain before the fall starts, evaluated on windows that sit BEFORE the onset
(the person is still labelled stable). This is a DYNAMIC, anticipatory target —
unlike com_height (a static coordinate), it cannot be read off the current pose
by a random projection, so a positive result would mean the latent encodes
anticipatory dynamics, exactly the learned-observer claim.

Rigor (given only ~1000 eligible windows):
  - Split train/test BY VIDEO, never by window: windows from the same video are
    highly correlated (overlapping frames), so a per-window split leaks and
    inflates R². We hold out whole videos.
  - Two mandatory controls: raw keypoints (last frame) and an UNTRAINED model.
  - Report mean ± std over several random video splits (confidence, small n).

Verdict:
  - trained h beats BOTH controls  -> latent encodes anticipatory dynamics.
  - trained h ≈ untrained/raw       -> it does not; clean negative result.

Usage:
    python evaluation/probe_time_to_onset.py \
        --checkpoint results/checkpoints/mamba_seed42_T30_best.pth \
        --model mamba \
        --windows data/processed/omnifall/windows_T30 \
        --max_ahead 30 --n_splits 5
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from probing import build_model, load_trained, extract_hidden

_STABLE = 0  # after +1 shift


# ── Time-to-onset target (pre-onset windows only) ────────────────────────────

def compute_time_to_onset(y_seq, vids, max_ahead):
    """
    For each window whose last frame is stable and sits within max_ahead frames
    before the video's fall onset, target = frames-to-onset. Else NaN.
    Returns (N,) float target.
    """
    N = len(vids)
    tto = np.full(N, np.nan)
    for vid in np.unique(vids):
        idx = np.where(vids == vid)[0]
        last_labels = y_seq[idx, -1]
        non_stable = np.where(last_labels > _STABLE)[0]
        if len(non_stable) == 0:
            continue
        onset_local = non_stable[0]
        for j in range(len(last_labels)):
            if last_labels[j] == _STABLE and j < onset_local:
                ahead = onset_local - j
                if ahead <= max_ahead:
                    tto[idx[j]] = ahead
    return tto


# ── Ridge with train/test split BY VIDEO ─────────────────────────────────────

def ridge_r2_by_video(features, target, vids, alpha=1.0, n_splits=5,
                      test_frac=0.3, seed0=0):
    """
    Ridge regression features->target, but the train/test split holds out whole
    VIDEOS (not windows). Returns mean and std of test R² over n_splits random
    video partitions.
    """
    mask = np.isfinite(target) & np.all(np.isfinite(features), axis=1)
    F = features[mask]
    y = target[mask]
    v = vids[mask]
    uniq = np.unique(v)
    if len(uniq) < 5 or len(y) < 30:
        return np.nan, np.nan

    r2s = []
    for s in range(n_splits):
        rng = np.random.default_rng(seed0 + s)
        perm = rng.permutation(uniq)
        n_test_vid = max(1, int(len(uniq) * test_frac))
        test_vids = set(perm[:n_test_vid].tolist())
        te = np.array([vi in test_vids for vi in v])
        tr = ~te
        if tr.sum() < 10 or te.sum() < 5:
            continue

        Xtr, Xte = F[tr], F[te]
        ytr, yte = y[tr], y[te]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd
        ytr_m = ytr.mean()
        A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1])
        w = np.linalg.solve(A, Xtr.T @ (ytr - ytr_m))
        pred = Xte @ w + ytr_m
        ss_res = np.sum((yte - pred) ** 2)
        ss_tot = np.sum((yte - yte.mean()) ** 2) + 1e-12
        r2s.append(1.0 - ss_res / ss_tot)

    if not r2s:
        return np.nan, np.nan
    r2s = np.array(r2s)
    return float(r2s.mean()), float(r2s.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model", required=True,
                    choices=["mamba", "lstm", "transformer"])
    ap.add_argument("--windows", required=True)
    ap.add_argument("--max_ahead", type=int, default=30)
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    wdir = Path(args.windows)
    X = np.load(wdir / "X_test.npy")
    y_seq = np.load(wdir / "y_seq_test.npy") + 1
    vids = np.load(wdir / "video_ids_test.npy")

    # Target
    tto = compute_time_to_onset(y_seq, vids, args.max_ahead)
    eligible = np.isfinite(tto)
    print(f"Eligible pre-onset windows: {eligible.sum()} "
          f"from {len(np.unique(vids[eligible]))} videos\n")
    if eligible.sum() < 50:
        print("Too few eligible windows — cannot probe reliably.")
        return

    # Representations (extract once each). We only need eligible rows, but extract
    # on all then index, to reuse the batched extractor.
    print("Extracting h(t) from trained model ...", flush=True)
    trained = load_trained(args.model, args.checkpoint, args.device)
    h_tr = extract_hidden(trained, X, args.device)
    del trained

    print("Extracting h(t) from untrained model ...", flush=True)
    untrained = build_model(args.model).to(args.device).eval()
    h_un = extract_hidden(untrained, X, args.device)
    del untrained

    raw = X[:, -1, :, :].reshape(X.shape[0], -1)   # (N,26) last-frame keypoints

    # Probe each representation on the eligible windows, split by video
    print("Probing (train/test split BY VIDEO) ...\n")
    rt_m, rt_s = ridge_r2_by_video(h_tr, tto, vids, n_splits=args.n_splits)
    rr_m, rr_s = ridge_r2_by_video(raw, tto, vids, n_splits=args.n_splits)
    ru_m, ru_s = ridge_r2_by_video(h_un, tto, vids, n_splits=args.n_splits)

    print("=" * 66)
    print(f"  PROBING TIME-TO-ONSET — {Path(args.checkpoint).stem}")
    print(f"  target: frames until fall onset (pre-onset windows)")
    print("=" * 66)
    print(f"  {'representation':22}{'R² (mean ± std over splits)':>30}")
    print("-" * 66)
    print(f"  {'trained latent h(t)':22}{rt_m:>15.3f} ± {rt_s:<10.3f}")
    print(f"  {'raw keypoints (ctrl)':22}{rr_m:>15.3f} ± {rr_s:<10.3f}")
    print(f"  {'untrained model (ctrl)':22}{ru_m:>15.3f} ± {ru_s:<10.3f}")
    print("=" * 66)

    margin = 0.05
    if rt_m > rr_m + margin and rt_m > ru_m + margin:
        print("  ✓ Trained latent BEATS both controls: it encodes anticipatory")
        print("    dynamics (time-to-onset), not just static geometry.")
    elif rt_m > max(rr_m, ru_m):
        print("  ~ Trained latent slightly above controls (small margin).")
        print("    Confirm on other seeds/horizons before claiming anything.")
    else:
        print("  ✗ Trained latent does NOT beat controls: the latent does not")
        print("    encode time-to-onset beyond what is trivially available.")
        print("    Clean negative result on a valid, non-trivial target.")
    print("=" * 66)
    if rt_m < 0 and rr_m < 0 and ru_m < 0:
        print("  Note: all R² negative → nobody predicts time-to-onset at all")
        print("  (the target is simply not linearly present anywhere).")
        print("=" * 66)


if __name__ == "__main__":
    main()
