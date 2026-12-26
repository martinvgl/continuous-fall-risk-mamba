"""
evaluation/time_to_onset_diagnostic.py
--------------------------------------
Before probing the latent for "time-to-onset" (how many frames until the fall
starts), we must check that this target is NOT trivially encoded. Two failure
modes make a high R2 meaningless:

  1. Stereotyped timing: if falls always start at roughly the same frame of the
     window, "time-to-onset" ≈ "position in the window", which any model (even
     random) trivially recovers. We need a BROAD, varied distribution.

  2. Degenerate coverage: if almost no window sits BEFORE an onset (all windows
     are during/after the fall), there is nothing to anticipate.

Definition
----------
For each window we look at the per-frame labels y_seq (shifted to {0,1,2}:
stable=0, transient=1, fall=2). The ONSET is the first frame in the *video*
where the label leaves 'stable' (becomes transient/fall). For a window whose
last frame is still stable, time-to-onset = (frames from the window's last frame
until the onset), if the onset occurs shortly after. We compute it per window
using the video-level label sequence reconstructed from stride-1 windows.

This script ONLY diagnoses the distribution. It does not train any probe.

Usage
-----
    python evaluation/time_to_onset_diagnostic.py \
        --windows data/processed/omnifall/windows_T30 --max_ahead 30
"""

import argparse
from pathlib import Path
import numpy as np

_STABLE, _TRANSIENT, _FALL = 0, 1, 2


def video_label_sequence(y_seq, vids):
    """
    Reconstruct, per video, the sequence of LAST-frame labels of its stride-1
    windows. Because consecutive windows advance by one frame, the last-frame
    labels form the video's per-frame label timeline (from frame T-1 onward).
    Returns dict vid -> (indices, last_labels).
    """
    out = {}
    for vid in np.unique(vids):
        idx = np.where(vids == vid)[0]
        last_labels = y_seq[idx, -1]           # (n_win,)
        out[vid] = (idx, last_labels)
    return out


def time_to_onset_per_window(y_seq, vids, max_ahead):
    """
    For each window whose last frame is STABLE, compute how many frames ahead the
    fall onset occurs (first transition to transient/fall in that video, after the
    current position). Returns:
        tto  : (N,) float, frames-to-onset for eligible windows, NaN otherwise
    A window is eligible if its last frame is stable AND an onset occurs within
    max_ahead frames after it.
    """
    N = len(vids)
    tto = np.full(N, np.nan)
    for vid in np.unique(vids):
        idx = np.where(vids == vid)[0]
        last_labels = y_seq[idx, -1]           # per-frame timeline for this video
        n = len(last_labels)
        # onset positions (in this local timeline): first frame where label>stable
        non_stable = np.where(last_labels > _STABLE)[0]
        if len(non_stable) == 0:
            continue                            # no fall in this video
        onset_local = non_stable[0]             # first non-stable frame
        for j in range(n):
            if last_labels[j] == _STABLE and j < onset_local:
                ahead = onset_local - j
                if ahead <= max_ahead:
                    tto[idx[j]] = ahead
    return tto


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--max_ahead", type=int, default=30,
                    help="Only count onsets within this many frames ahead")
    args = ap.parse_args()

    wdir = Path(args.windows)
    y_seq = np.load(wdir / "y_seq_test.npy") + 1        # -> {0,1,2}
    vids = np.load(wdir / "video_ids_test.npy")

    tto = time_to_onset_per_window(y_seq, vids, args.max_ahead)
    eligible = np.isfinite(tto)
    vals = tto[eligible]

    print("=" * 70)
    print("  TIME-TO-ONSET DISTRIBUTION DIAGNOSTIC")
    print("=" * 70)
    print(f"  Windows total            : {len(vids)}")
    print(f"  Eligible (pre-onset)     : {eligible.sum()} "
          f"({100*eligible.mean():.1f}%)")
    print(f"  Videos with a fall       : "
          f"{sum(1 for v in np.unique(vids) if (y_seq[vids==v, -1] > 0).any())}"
          f" / {len(np.unique(vids))}")
    if eligible.sum() < 30:
        print("\n  Too few pre-onset windows to probe time-to-onset reliably.")
        print("  (Most windows sit during/after the fall, not before it.)")
        print("=" * 70)
        return

    print(f"\n  time-to-onset (frames)   : "
          f"min={vals.min():.0f}  max={vals.max():.0f}  "
          f"mean={vals.mean():.1f}  std={vals.std():.1f}")
    print(f"  time-to-onset (ms @30fps): "
          f"mean={vals.mean()*1000/30:.0f}ms  std={vals.std()*1000/30:.0f}ms")

    # Histogram
    print("\n  Distribution (frames-to-onset):")
    bins = [0, 3, 6, 9, 12, 15, 20, 25, 30]
    hist, edges = np.histogram(vals, bins=bins)
    for i in range(len(hist)):
        bar = "#" * int(50 * hist[i] / max(hist.max(), 1))
        print(f"    {int(edges[i]):2d}-{int(edges[i+1]):2d} frames: "
              f"{hist[i]:5d}  {bar}")

    # Verdict on triviality
    print("\n" + "=" * 70)
    print("  VERDICT:")
    cv = vals.std() / (vals.mean() + 1e-9)   # coefficient of variation
    print(f"  Coefficient of variation : {cv:.2f}")
    if cv < 0.3:
        print("  ⚠ NARROW distribution — time-to-onset is nearly constant.")
        print("    Probing it would be trivial (≈ position in window). NOT a")
        print("    valid target. Do not proceed.")
    elif eligible.sum() < 100:
        print("  ⚠ Few eligible windows — result would be noisy. Proceed with")
        print("    caution and wide confidence intervals.")
    else:
        print("  ✓ BROAD distribution and enough windows — time-to-onset is a")
        print("    non-trivial target. Probing it is meaningful: if the trained")
        print("    latent beats both controls here, it encodes anticipatory")
        print("    dynamics, not static geometry.")
    print("=" * 70)


if __name__ == "__main__":
    main()
