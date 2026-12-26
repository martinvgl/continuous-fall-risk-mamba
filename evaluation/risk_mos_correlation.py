"""
evaluation/risk_mos_correlation.py
----------------------------------
Test whether the model's output risk signal r(t) tracks the biomechanical
instability, by correlating r(t) against the (vertical) margin of stability
computed from the same keypoints, frame by frame.

This is the APPLICATIVE-level validation (contribution C): does the signal a
robot would consume actually follow a physical instability measure? It is
distinct from probing, which looks INSIDE the model at h(t). Here we look at
what comes OUT, r(t).

Alignment is exact and free: the windowed inputs X (shape (N, T, 13, 2)) and the
per-window risk predictions risk (shape (N, T)) are already paired by
construction. For each window i, risk[i, -1] is the prediction on its last
frame; we compute the biomechanical proxy on that same last frame. Grouping by
video_id reconstructs one aligned (r_t, mos_t) pair per video frame.

Expected result: r(t) should rise as instability increases, i.e. r(t) should be
NEGATIVELY correlated with the vertical margin of stability (which falls during a
fall). We report Pearson and Spearman correlations, per video and pooled.

Usage:
    python evaluation/risk_mos_correlation.py \
        --risk   results/metrics/mamba_seed42_T30_risk.npy \
        --windows data/processed/omnifall/windows_T30 \
        --fps 30

    # batch over all runs of one horizon
    python evaluation/risk_mos_correlation.py \
        --batch results/metrics --windows_root data/processed/omnifall --fps 30
"""

import argparse
import glob
import re
from pathlib import Path
from collections import defaultdict
import numpy as np

from biomech import compute_biomech_signals, compute_video_scale


# ── Per-window biomech on the LAST frame ─────────────────────────────────────

def mos_per_window_lastframe(X, target="mos_vertical", fps=30):
    """
    For each window (T,13,2), compute the biomechanical target on its LAST frame,
    which is the frame the risk prediction refers to.

    Computing biomech per isolated window is noisy for velocity terms, so we
    compute the signal over the whole window and take the last value. For the
    vertical margin (position-based) this is stable; velocity uses the window's
    own frames.

    Returns (N,) array of the target at each window's last frame.
    """
    N = X.shape[0]
    out = np.full(N, np.nan)
    for i in range(N):
        sig = compute_biomech_signals(X[i], fps=fps)
        out[i] = sig[target][-1]
    return out


# ── Correlation helpers (no scipy) ───────────────────────────────────────────

def pearson(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3:
        return np.nan
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


# ── Core ─────────────────────────────────────────────────────────────────────

def correlate_run(risk_path, windows_dir, target="mos_vertical", fps=30,
                  verbose=False):
    """
    Load one run's risk + the matching windows, compute the biomech target per
    window, and correlate r(t) against it.

    OPTIMIZATION: instead of recomputing biomechanics on every window (millions
    of Python calls), we exploit the fact that windows of the same video are
    overlapping slices of one keypoint sequence. We compute biomechanics ONCE per
    contiguous block of windows sharing a video_id, using each window's last
    frame. Since the last frames of consecutive stride-1 windows are consecutive
    video frames, we reconstruct the per-frame target directly from the last
    frame of each window (X[:, -1, :, :]) grouped by video.
    """
    risk = np.load(risk_path)                                  # (N, T)
    X = np.load(Path(windows_dir) / "X_test.npy")             # (N, T, 13, 2)
    vids = np.load(Path(windows_dir) / "video_ids_test.npy")  # (N,)

    if risk.shape[0] != X.shape[0]:
        raise ValueError(f"Mismatch: risk N={risk.shape[0]} vs X N={X.shape[0]}")

    r_last = risk[:, -1]                        # (N,) prediction per window
    mos_last = np.full(len(r_last), np.nan)

    # Process one video at a time: the last frames of its windows form a
    # contiguous keypoint sequence, so one biomech call covers all its windows.
    unique_vids = np.unique(vids)
    for k, vid in enumerate(unique_vids):
        idx = np.where(vids == vid)[0]
        # sequence of last-frames = the video's frames (from frame T-1 onward)
        last_frames = X[idx, -1, :, :]          # (n_win, 13, 2)
        # Compute a STABLE video-level body scale over the whole sequence, then
        # pass it in, so per-frame biomech is not destabilized by frames where
        # the torso is collapsed (person on the ground during the fall).
        vscale, vleg = compute_video_scale(last_frames)
        sig = compute_biomech_signals(last_frames, fps=fps,
                                      body_scale=vscale, leg_length=vleg)
        mos_last[idx] = sig[target]
        if verbose and (k % 50 == 0):
            print(f"      ...{k}/{len(unique_vids)} videos", flush=True)

    # Pooled correlation over all windows
    pooled_p = pearson(r_last, mos_last)
    pooled_s = spearman(r_last, mos_last)

    # Per-video correlation, then averaged
    per_video_p, per_video_s = [], []
    for vid in unique_vids:
        m = vids == vid
        if m.sum() < 5:
            continue
        p = pearson(r_last[m], mos_last[m])
        s = spearman(r_last[m], mos_last[m])
        if np.isfinite(p):
            per_video_p.append(p)
        if np.isfinite(s):
            per_video_s.append(s)

    return {
        "pooled_pearson": pooled_p,
        "pooled_spearman": pooled_s,
        "mean_video_pearson": float(np.mean(per_video_p)) if per_video_p else np.nan,
        "mean_video_spearman": float(np.mean(per_video_s)) if per_video_s else np.nan,
        "n_videos": len(per_video_p),
        "n_windows": len(r_last),
    }


def parse_prefix(risk_path):
    base = Path(risk_path).stem.replace("_risk", "")
    model = base.split("_")[0]
    seed_m = re.search(r"seed(\d+)", base)
    seed = int(seed_m.group(1)) if seed_m else -1
    t_m = re.search(r"_(T\d+)", base)
    T = t_m.group(1) if t_m else "T30"
    return model, T, seed, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--risk", help="One *_risk.npy")
    ap.add_argument("--windows", help="Matching windows_T** folder")
    ap.add_argument("--batch", help="Folder of *_risk.npy to sweep")
    ap.add_argument("--windows_root", default="data/processed/omnifall")
    ap.add_argument("--target", default="mos_vertical",
                    choices=["mos_vertical", "com_height", "trunk_angle",
                             "v_com_vertical", "mos_horizontal"],
                    help="Biomechanical target to correlate r(t) against")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    if args.batch:
        risk_files = sorted(glob.glob(str(Path(args.batch) / "*_risk.npy")))
        if not risk_files:
            print(f"No *_risk.npy in {args.batch}")
            return

        # Collect per-seed results, keyed by (model, T)
        per_config = defaultdict(lambda: {"pearson": [], "spearman": []})
        detail_rows = []

        print(f"Processing {len(risk_files)} runs...", flush=True)
        for ri, rf in enumerate(risk_files):
            model, T, seed, base = parse_prefix(rf)
            wdir = Path(args.windows_root) / f"windows_{T}"
            if not (wdir / "X_test.npy").exists():
                print(f"  skip {base}: no X_test in {wdir}", flush=True)
                continue
            print(f"  [{ri+1}/{len(risk_files)}] {base} ...", flush=True)
            try:
                res = correlate_run(rf, wdir, target=args.target, fps=args.fps)
            except Exception as e:
                print(f"  skip {base}: {e}", flush=True)
                continue
            p = res["mean_video_pearson"]
            s = res["mean_video_spearman"]
            if np.isfinite(p):
                per_config[(model, T)]["pearson"].append(p)
            if np.isfinite(s):
                per_config[(model, T)]["spearman"].append(s)
            detail_rows.append([model, T, seed, f"{p:+.3f}", f"{s:+.3f}",
                                res["n_videos"]])

        # Aggregated table (mean ± std over seeds)
        def mstd(xs):
            if not xs:
                return None, None
            m = sum(xs) / len(xs)
            if len(xs) < 2:
                return m, 0.0
            v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
            return m, v ** 0.5

        print("\n" + "=" * 84)
        print(f"  r(t) vs {args.target}  —  correlation aggregated over seeds")
        print("  (negative = risk rises as the vertical stability margin falls)")
        print("=" * 84)
        print("{:<12}{:<6}{:>18}{:>18}{:>8}".format(
            "Model", "T", "Pearson (m±s)", "Spearman (m±s)", "seeds"))
        print("-" * 84)

        def tkey(t):
            return int(t[1:])
        agg_rows = []
        for (model, T) in sorted(per_config.keys(), key=lambda x: (tkey(x[1]), x[0])):
            c = per_config[(model, T)]
            pm, ps = mstd(c["pearson"])
            sm, ss = mstd(c["spearman"])
            n = len(c["pearson"])
            pstr = f"{pm:+.3f}±{ps:.3f}" if pm is not None else "   -   "
            sstr = f"{sm:+.3f}±{ss:.3f}" if sm is not None else "   -   "
            print("{:<12}{:<6}{:>18}{:>18}{:>8}".format(model, T, pstr, sstr, n))
            agg_rows.append([model, T, pstr, sstr, n])
        print("=" * 84)

        if args.csv and agg_rows:
            import csv
            with open(args.csv, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["model", "T", "pearson_mean_std",
                            "spearman_mean_std", "n_seeds"])
                w.writerows(agg_rows)
            print(f"CSV written to {args.csv}")

    elif args.risk and args.windows:
        res = correlate_run(args.risk, args.windows, target=args.target,
                            fps=args.fps)
        model, T, seed, base = parse_prefix(args.risk)
        print(f"\n=== r(t) vs {args.target} — {base} ===")
        print(f"  Pooled   Pearson : {res['pooled_pearson']:+.3f}")
        print(f"  Pooled   Spearman: {res['pooled_spearman']:+.3f}")
        print(f"  Per-video Pearson (mean) : {res['mean_video_pearson']:+.3f}")
        print(f"  Per-video Spearman (mean): {res['mean_video_spearman']:+.3f}")
        print(f"  ({res['n_videos']} videos, {res['n_windows']} windows)")
        print("  Note: negative correlation is expected and good — risk rises as")
        print("  the vertical stability margin falls.")
    else:
        ap.error("Provide --risk with --windows, or --batch.")


if __name__ == "__main__":
    main()