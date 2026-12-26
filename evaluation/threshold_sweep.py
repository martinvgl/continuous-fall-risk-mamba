"""
evaluation/threshold_sweep.py
------------------------------
Compute detection rate and false alarm rate at multiple thresholds
from saved risk predictions. No re-inference needed.

Loads:
    - {model}_strategy2_risk.npy   (N, T) risk predictions
    - {model}_strategy2_y_true.npy (N,) window labels
    - video_ids_test.npy           video index per window
    - video_names_test.json        video names
    - y_seq_test.npy               per-frame labels

Uses video-level signal reconstruction (same as evaluate.py):
    last-frame prediction per window → continuous r_t per video.

Output: table of detection rate / false alarm rate per threshold per model.

Usage:
    python evaluation/threshold_sweep.py \
        --models lstm transformer mamba \
        --metrics_dir results/metrics \
        --data_dir data/processed/Le2i/windows
"""

import argparse
import json
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from evaluation.metrics import reconstruct_video_signals

# ── Config ────────────────────────────────────────────────────────────────────

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]

_STABLE = 0
_TRANSIENT = 1
_FALL = 2


# ── Functions ─────────────────────────────────────────────────────────────────

def compute_at_threshold(videos, threshold):
    """
    Compute detection rate and false alarm rate at a given threshold.
    
    Detection: fraction of fall videos where r_t > threshold before fall onset.
    False alarm: fraction of videos with stable phase where r_t > threshold
                 during that stable phase.
    """
    # Detection rate
    n_fall = 0
    n_detected = 0
    lead_times = []

    for v in videos:
        r = v['risk']
        labels = v['labels']

        fall_frames = np.where(labels == _FALL)[0]
        if len(fall_frames) == 0:
            continue  # ADL video for detection metric

        n_fall += 1
        t_fall = fall_frames[0]

        alarm_frames = np.where(r > threshold)[0]
        if len(alarm_frames) > 0:
            n_detected += 1
            t_alarm = alarm_frames[0]
            lead_times.append((t_fall - t_alarm) * 33.333)  # 30fps → 33.3ms/frame

    det_rate = n_detected / n_fall if n_fall > 0 else 0.0

    if lead_times:
        median_lead = float(np.median(lead_times))
    else:
        median_lead = 0.0

    # False alarm rate
    n_with_stable = 0
    n_false_alarm = 0

    for v in videos:
        r = v['risk']
        labels = v['labels']

        non_stable = np.where(labels > _STABLE)[0]
        if len(non_stable) == 0:
            stable_end = len(r)
        else:
            stable_end = non_stable[0]

        if stable_end < 2:
            continue

        n_with_stable += 1
        r_stable = r[:stable_end]

        if np.any(r_stable > threshold):
            n_false_alarm += 1

    fa_rate = n_false_alarm / n_with_stable if n_with_stable > 0 else 0.0

    return {
        'detection_rate': det_rate,
        'false_alarm_rate': fa_rate,
        'n_detected': n_detected,
        'n_fall': n_fall,
        'n_false_alarm': n_false_alarm,
        'n_with_stable': n_with_stable,
        'median_lead_ms': median_lead,
    }


def load_model_predictions(model_name, metrics_dir, data_dir, seed=42, t_tag="T30"):
    """Load saved predictions and auxiliary data for a model at a given seed/T."""
    prefix = f"{model_name}_seed{seed}_{t_tag}"

    risk = np.load(metrics_dir / f"{prefix}_risk.npy")
    y_true = np.load(metrics_dir / f"{prefix}_y_true.npy")

    y_seq = np.load(data_dir / "y_seq_test.npy") + 1  # raw → shifted
    video_ids = np.load(data_dir / "video_ids_test.npy")

    with open(data_dir / "video_names_test.json") as f:
        video_names = json.load(f)

    videos = reconstruct_video_signals(risk, y_seq, video_ids)

    return videos, video_names


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=['lstm', 'transformer', 'mamba'])
    parser.add_argument('--metrics_dir', type=str, default='results/metrics')
    parser.add_argument('--data_dir', type=str,
                        default='data/processed/omnifall/windows_T30')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--t_tag', type=str, default='T30',
                        help='Window tag matching the data_dir (T30/T60/T90/T120)')
    args = parser.parse_args()

    metrics_dir = Path(args.metrics_dir)
    data_dir = Path(args.data_dir)

    # Header
    models = args.models
    header = f"{'Threshold':>10}"
    for m in models:
        header += f" | {m.upper():>8} Det. {m.upper():>8} FA  {m.upper():>8} Lead"
    print(header)
    print("-" * len(header))

    # Collect results
    all_results = {}

    for model_name in models:
        print(f"\nLoading {model_name}...", end=" ", flush=True)
        try:
            videos, _ = load_model_predictions(model_name, metrics_dir, data_dir,
                                                seed=args.seed, t_tag=args.t_tag)
            print(f"OK ({len(videos)} videos)")
        except FileNotFoundError as e:
            print(f"SKIP ({e})")
            continue

        all_results[model_name] = {}
        for thresh in THRESHOLDS:
            result = compute_at_threshold(videos, thresh)
            all_results[model_name][thresh] = result

    # Print table
    print(f"\n{'='*80}")
    print("THRESHOLD SWEEP — Detection Rate / False Alarm Rate / Median Lead Time")
    print(f"{'='*80}\n")

    # Table header
    col_header = f"{'τ':>6}"
    for m in models:
        if m in all_results:
            col_header += f"  |  {m.upper():^28}"
    print(col_header)

    sub_header = f"{'':>6}"
    for m in models:
        if m in all_results:
            sub_header += f"  |  {'Det%':>7}  {'FA%':>7}  {'Lead(ms)':>9}"
    print(sub_header)
    print("-" * len(sub_header))

    for thresh in THRESHOLDS:
        row = f"{thresh:>6.2f}"
        for m in models:
            if m not in all_results:
                continue
            r = all_results[m][thresh]
            det = r['detection_rate'] * 100
            fa = r['false_alarm_rate'] * 100
            lead = r['median_lead_ms']
            row += f"  |  {det:>6.1f}%  {fa:>6.1f}%  {lead:>8.0f}"
        print(row)

    # Find best operating point per model (FA < 5%)
    print(f"\n{'='*80}")
    print("BEST OPERATING POINT (FA < 5%)")
    print(f"{'='*80}\n")

    for m in models:
        if m not in all_results:
            continue
        best = None
        for thresh in THRESHOLDS:
            r = all_results[m][thresh]
            if r['false_alarm_rate'] <= 0.05:
                if best is None or r['detection_rate'] > best['detection_rate']:
                    best = r
                    best['threshold'] = thresh

        if best:
            print(f"  {m.upper():>12}: τ={best['threshold']:.2f} → "
                  f"Detection={best['detection_rate']*100:.1f}% "
                  f"FA={best['false_alarm_rate']*100:.1f}% "
                  f"Lead={best['median_lead_ms']:.0f}ms")
        else:
            print(f"  {m.upper():>12}: No threshold achieves FA < 5%")

    # Save results as JSON
    output_file = metrics_dir / f"threshold_sweep_seed{args.seed}_{args.t_tag}.json"
    save_data = {}
    for m in models:
        if m in all_results:
            save_data[m] = {
                str(t): {k: v for k, v in r.items()}
                for t, r in all_results[m].items()
            }

    with open(output_file, 'w') as f:
        json.dump(save_data, f, indent=2)
    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()