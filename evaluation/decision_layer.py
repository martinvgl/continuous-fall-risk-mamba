"""
evaluation/decision_layer.py
-----------------------------
Assistance-oriented decision layer applied on top of the raw continuous risk
signal r(t), plus a before/after evaluation of decision stability (flickering)
and anticipation (lead time).

Motivation
----------
The raw risk signal of the state-space model is more reactive, hence noisier at
the decision boundary (higher flickering) than the baselines. A control system
does not consume r(t) directly: it consumes a *decision*. This module turns the
raw signal into a stable decision through three composable mechanisms, and
measures how much flickering is removed and at what cost in lead time.

Mechanisms (each can be turned on/off):
  1. EMA smoothing       : r_s(t) = a * r(t) + (1-a) * r_s(t-1)   (first-order low-pass)
  2. Two-state deadband  : alarm turns ON above `high`, OFF below `low`, and holds
                           its state in between (hysteresis). Single ON/OFF state,
                           no noisy intermediate "warning" level.
  3. Debounce (k frames) : the alarm only turns ON after r has stayed above `high`
                           for `k` consecutive frames (rejects single-frame spikes).

Everything runs on the per-video reconstructed signals, so NO retraining and NO
GPU are needed. It reads the same arrays the evaluation already saves.

Usage
-----
    # point it at the saved arrays of one run (prefix = e.g. mamba_seed42_T30)
    python evaluation/decision_layer.py \
        --risk   results/arrays/mamba_seed42_T30_risk.npy \
        --y_seq  data/processed/omnifall/windows_T30/y_seq_test.npy \
        --vids   data/processed/omnifall/windows_T30/video_ids_test.npy \
        --fps 30 --alpha 0.3 --high 0.65 --low 0.35 --debounce 3

    # or sweep several configs and print a before/after table
    python evaluation/decision_layer.py --batch results/arrays --fps 30
"""

import argparse
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path
import numpy as np


# ── Reconstruction (mirrors metrics.reconstruct_video_signals) ───────────────

def reconstruct_video_signals(risk, y_seq, video_ids):
    """One continuous (risk, labels) pair per video, from last-frame-of-window."""
    videos = []
    for vid_id in np.unique(video_ids):
        mask = video_ids == vid_id
        videos.append({
            "video_id": int(vid_id),
            "risk": risk[mask][:, -1].astype(float),     # (n_frames,)
            "labels": y_seq[mask][:, -1].astype(int),    # (n_frames,)
        })
    return videos


# ── The decision layer ───────────────────────────────────────────────────────

def ema_smooth(r, alpha):
    """First-order exponential moving average. alpha in (0,1]; 1.0 = no smoothing."""
    if alpha >= 1.0:
        return r.copy()
    out = np.empty_like(r, dtype=float)
    acc = r[0]
    for t in range(len(r)):
        acc = alpha * r[t] + (1.0 - alpha) * acc
        out[t] = acc
    return out


def decide(r, high=0.65, low=0.35, debounce=1):
    """
    Two-state hysteresis decision with optional debounce.

    Returns a binary decision array d(t) in {0,1}:
      - turns ON  (0->1) once r has been >= high for `debounce` consecutive frames
      - turns OFF (1->0) as soon as r < low
      - holds otherwise (deadband between low and high)

    debounce=1 means "turn on as soon as r >= high once".
    """
    d = np.zeros(len(r), dtype=int)
    state = 0
    above_count = 0
    for t in range(len(r)):
        if state == 0:
            if r[t] >= high:
                above_count += 1
                if above_count >= debounce:
                    state = 1
            else:
                above_count = 0
        else:  # state == 1
            if r[t] < low:
                state = 0
                above_count = 0
        d[t] = state
    return d


def count_switches(decision):
    """Number of 0<->1 transitions in a binary decision array."""
    return int(np.sum(np.abs(np.diff(decision))))


# ── Metrics on the decided signal ────────────────────────────────────────────

def first_fall_frame(labels):
    """First frame whose label is the 'fallen' state (2 after +1 shift)."""
    idx = np.where(labels == 2)[0]
    return int(idx[0]) if len(idx) else None


def video_lead_time_from_decision(decision, labels, fps=30):
    """
    Lead time (ms) between the first alarm and the fall onset, on one video.

    Aligned with metrics.compute_video_lead_time: the alarm is searched over the
    WHOLE signal (not only before the fall), and lead = t_fall - t_alarm may be
    negative (alarm after fall onset = late detection). A video counts as
    detected as soon as the decision fires at any point. Returns (lead_ms,
    detected).
    """
    t_fall = first_fall_frame(labels)
    if t_fall is None:
        return None, None  # no fall in this video
    alarms = np.where(decision == 1)[0]  # anywhere in the signal
    if len(alarms) == 0:
        return None, False  # never fired = not detected
    t_alarm = int(alarms[0])
    lead_ms = (t_fall - t_alarm) * (1000.0 / fps)
    return lead_ms, True


def has_fall(labels):
    return first_fall_frame(labels) is not None


def evaluate_decision(videos, high, low, debounce, alpha, fps=30):
    """
    Apply the decision layer to every video and aggregate:
      - mean switches per video (flickering)
      - median lead time over detected videos (may include negative leads,
        matching metrics.compute_video_lead_time)
      - detection rate (fraction of fall videos where the alarm fires at all)
    """
    switches, leads = [], []
    n_fall, n_detected = 0, 0
    for v in videos:
        r = ema_smooth(v["risk"], alpha) if alpha < 1.0 else v["risk"]
        d = decide(r, high=high, low=low, debounce=debounce)
        switches.append(count_switches(d))
        if has_fall(v["labels"]):
            n_fall += 1
            lead_ms, detected = video_lead_time_from_decision(
                d, v["labels"], fps=fps)
            if detected:
                n_detected += 1
                leads.append(lead_ms)
    return {
        "mean_switches": float(np.mean(switches)) if switches else None,
        "median_lead_ms": float(np.median(leads)) if leads else None,
        "detection_rate": (n_detected / n_fall) if n_fall else None,
        "n_fall_videos": n_fall,
    }


# ── Raw baseline (3-state hysteresis, matching the existing metric) ──────────

def raw_flickering(videos, threshold=0.65):
    """
    Instability of the RAW signal: number of alarm on/off transitions per video
    obtained by naive thresholding of r(t), with no smoothing, no hysteresis and
    no debounce.

    This must count the SAME object as the post-decision measure, namely binary
    alarm-state transitions at the same operating threshold. An earlier version
    used a three-state count here (calm / warning / alarm) while the "after"
    figure counted two-state transitions; the ratio between the two was then
    meaningless. The naive threshold is also the right baseline conceptually: it
    is exactly what a controller consuming r(t) without a decision layer would
    do.
    """
    switches = []
    for v in videos:
        d = (np.asarray(v["risk"]) > threshold).astype(int)
        switches.append(int(np.sum(d[1:] != d[:-1])) if len(d) > 1 else 0)
    return float(np.mean(switches)) if switches else None


# ── I/O helpers ──────────────────────────────────────────────────────────────

def load_run(risk_path, y_seq_path, vids_path):
    risk = np.load(risk_path)
    # evaluate.py loads y_seq as raw {-1,0,1} and shifts to {0,1,2} with +1.
    # We must do the same, otherwise the FALL label (2 after shift) is never found.
    y_seq = np.load(y_seq_path) + 1
    vids = np.load(vids_path)
    return reconstruct_video_signals(risk, y_seq, vids)


def parse_prefix(risk_path):
    base = Path(risk_path).stem.replace("_risk", "")
    model = base.split("_")[0]
    t_m = re.search(r"_(T\d+)", base)
    T = t_m.group(1) if t_m else "T30"
    return model, T, base


# ── Main ─────────────────────────────────────────────────────────────────────

def run_single(args):
    videos = load_run(args.risk, args.y_seq, args.vids)
    model, T, base = parse_prefix(args.risk)

    before = raw_flickering(videos, threshold=args.high)
    after = evaluate_decision(videos, high=args.high, low=args.low,
                              debounce=args.debounce, alpha=args.alpha, fps=args.fps)

    print(f"\n=== Decision layer on {base} ===")
    print(f"  Params: alpha={args.alpha}, high={args.high}, low={args.low}, "
          f"debounce={args.debounce}")
    print(f"  Flickering  (mean switches/video)")
    print(f"      before (raw 3-state):     {before:.3f}")
    print(f"      after  (decision layer):  {after['mean_switches']:.3f}")
    if before and after['mean_switches'] is not None and before > 0:
        red = 100.0 * (before - after['mean_switches']) / before
        print(f"      reduction:                {red:+.1f}%")
    print(f"  Lead time (median, ms):       {after['median_lead_ms']}")
    print(f"  Detection rate:               {after['detection_rate']}")


def run_batch(args):
    """Sweep all *_risk.npy in a folder; needs matching y_seq/video_ids per T."""
    risk_files = sorted(glob.glob(str(Path(args.batch) / "*_risk.npy")))
    risk_files = [f for f in risk_files if "_novelocity" not in f]   
    if not risk_files:
        print(f"No *_risk.npy files in {args.batch}")
        return

    # Horizons where the reconstruction truncates the pre-fall phase, making the
    # lead time not meaningful (same issue as the main results table).
    LEAD_NA_HORIZONS = {"T90", "T120"}

    # Collect per-seed rows, keyed by (model, T) for later aggregation.
    per_config = defaultdict(lambda: {"flick_before": [], "flick_after": [],
                                      "reduction": [], "lead": [], "detect": []})

    for rf in risk_files:
        model, T, base = parse_prefix(rf)
        wdir = Path(args.windows_root) / f"windows_{T}"
        y_seq_p = wdir / "y_seq_test.npy"
        vids_p = wdir / "video_ids_test.npy"
        if not (y_seq_p.exists() and vids_p.exists()):
            print(f"  skip {base}: missing {y_seq_p} or {vids_p}")
            continue
        videos = load_run(rf, y_seq_p, vids_p)
        before = raw_flickering(videos, threshold=args.high)
        after = evaluate_decision(videos, high=args.high, low=args.low,
                                  debounce=args.debounce, alpha=args.alpha,
                                  fps=args.fps)
        red = (100.0 * (before - after['mean_switches']) / before
               if before and after['mean_switches'] is not None and before > 0
               else None)
        c = per_config[(model, T)]
        c["flick_before"].append(before)
        c["flick_after"].append(after['mean_switches'])
        if red is not None:
            c["reduction"].append(red)
        # Lead time is only meaningful at short horizons
        if T not in LEAD_NA_HORIZONS and after['median_lead_ms'] is not None:
            c["lead"].append(after['median_lead_ms'])
        if after['detection_rate'] is not None:
            c["detect"].append(after['detection_rate'])

    # ── Aggregated table (mean ± std across seeds) ──
    def mstd(xs):
        if not xs:
            return None, None
        m = sum(xs) / len(xs)
        if len(xs) < 2:
            return m, 0.0
        v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
        return m, math.sqrt(v)

    print("\n" + "=" * 100)
    print("  DECISION LAYER — aggregated over seeds (mean ± std)")
    print(f"  params: alpha={args.alpha}, high={args.high}, low={args.low}, "
          f"debounce={args.debounce}")
    print("=" * 100)
    hdr = ("{:<12}{:<6}{:>16}{:>16}{:>10}{:>16}{:>12}"
           .format("Model", "T", "Flick_before", "Flick_after",
                   "Reduc%", "Lead_ms", "Detect"))
    print(hdr)
    print("-" * 100)

    agg_rows = []
    for (model, T) in sorted(per_config.keys(), key=lambda x: (x[1], x[0])):
        c = per_config[(model, T)]
        fb_m, fb_s = mstd(c["flick_before"])
        fa_m, fa_s = mstd(c["flick_after"])
        rd_m, _ = mstd(c["reduction"])
        ld_m, ld_s = mstd(c["lead"])
        dt_m, dt_s = mstd(c["detect"])

        fb = f"{fb_m:.2f}±{fb_s:.2f}" if fb_m is not None else "  -  "
        fa = f"{fa_m:.2f}±{fa_s:.2f}" if fa_m is not None else "  -  "
        rd = f"{rd_m:+.1f}" if rd_m is not None else "  -  "
        ld = f"{ld_m:.0f}±{ld_s:.0f}" if ld_m is not None else "  N/A "
        dt = f"{dt_m:.3f}" if dt_m is not None else "  -  "

        print("{:<12}{:<6}{:>16}{:>16}{:>10}{:>16}{:>12}"
              .format(model, T, fb, fa, rd, ld, dt))
        agg_rows.append([model, T, fb, fa, rd, ld, dt])

    print("=" * 100)
    print("  Lead_ms is N/A at T90/T120: long windows truncate the pre-fall phase,")
    print("  so anticipation is not measurable there (same limitation as the main table).")
    print("=" * 100)

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "T", "flick_before_mean_std",
                        "flick_after_mean_std", "reduction_%",
                        "lead_ms_mean_std", "detection_mean"])
            w.writerows(agg_rows)
        print(f"CSV written to {args.csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--risk", help="Path to one *_risk.npy")
    ap.add_argument("--y_seq", help="Path to matching y_seq_test.npy")
    ap.add_argument("--vids", help="Path to matching video_ids_test.npy")
    ap.add_argument("--batch", help="Folder of *_risk.npy to sweep")
    ap.add_argument("--windows_root",
                    default="data/processed/omnifall",
                    help="Root holding windows_T30/ etc. (for batch mode)")
    ap.add_argument("--alpha", type=float, default=0.3,
                    help="EMA smoothing factor in (0,1]; 1.0 = no smoothing")
    ap.add_argument("--high", type=float, default=0.65)
    ap.add_argument("--low", type=float, default=0.35)
    ap.add_argument("--debounce", type=int, default=3,
                    help="Consecutive frames above 'high' required to fire")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    if args.batch:
        run_batch(args)
    elif args.risk and args.y_seq and args.vids:
        run_single(args)
    else:
        ap.error("Provide either --batch, or --risk with --y_seq and --vids.")


if __name__ == "__main__":
    main()