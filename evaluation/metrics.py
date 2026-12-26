"""
evaluation/metrics.py
---------------------
Metrics for fall detection evaluation.

Strategy 1: Classification (accuracy, F1, precision, recall)

Strategy 2: Control-oriented metrics at TWO levels:

    VIDEO-LEVEL (primary — comparable to Cho et al.):
        Reconstructs a continuous r_t signal per video from overlapping windows
        (stride=1, last-frame prediction). Then computes:
        - Lead time: ms between first threshold crossing and fall onset
        - Detection rate: fraction of videos where fall is detected
        - Monotonicity: smoothness of the risk rise approaching the fall
        - Rise decisiveness: speed of the 0.35→0.65 transition

    WINDOW-LEVEL (secondary):
        - False alarm rate, flickering, stable suppression, signal separation
        These remain per-window because they don't require video reconstruction.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)


# ══════════════════════════════════════════════════════════════════════════════
# Strategy 1 — Classification
# ══════════════════════════════════════════════════════════════════════════════

def compute_classification_metrics(y_true, y_pred, class_names=None):
    if class_names is None:
        class_names = ["stable", "transient", "fall"]
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
    f1_per = f1_score(y_true, y_pred, average=None, zero_division=0)
    prec_per = precision_score(y_true, y_pred, average=None, zero_division=0)
    rec_per = recall_score(y_true, y_pred, average=None, zero_division=0)
    for i, cn in enumerate(class_names):
        metrics[f"f1_{cn}"] = f1_per[i] if i < len(f1_per) else 0.0
        metrics[f"precision_{cn}"] = prec_per[i] if i < len(prec_per) else 0.0
        metrics[f"recall_{cn}"] = rec_per[i] if i < len(rec_per) else 0.0
    return metrics

def compute_confusion_matrix(y_true, y_pred, class_names=None):
    return confusion_matrix(y_true, y_pred)

def get_classification_report(y_true, y_pred, class_names=None):
    if class_names is None:
        class_names = ["stable", "transient", "fall"]
    return classification_report(y_true, y_pred, target_names=class_names,
                                 output_dict=True, zero_division=0)

def compute_per_class_distribution(y_true, class_names=None):
    if class_names is None:
        class_names = ["stable", "transient", "fall"]
    unique, counts = np.unique(y_true, return_counts=True)
    distribution = {}
    for cls, count in zip(unique, counts):
        if cls < len(class_names):
            distribution[class_names[cls]] = int(count)
    return distribution


# ══════════════════════════════════════════════════════════════════════════════
# Strategy 2 — Video-Level Signal Reconstruction
# ══════════════════════════════════════════════════════════════════════════════

# Label encoding (after SkeletonWindowDataset +1 shift): 0=stable, 1=transient, 2=fall
_STABLE = 0
_TRANSIENT = 1
_FALL = 2


def reconstruct_video_signals(risk, y_seq, video_ids):
    """
    Reconstruct per-video continuous r_t and label signals from per-window
    predictions.

    With stride=1, consecutive windows overlap by T-1 frames. The last frame
    of window i corresponds to global video frame (T-1 + i_within_video).
    Taking risk[:, -1] from each window gives one prediction per video frame,
    starting at frame T-1 (= frame 29 for T=30).

    Args:
        risk       : (N, T)  per-frame risk within each window
        y_seq      : (N, T)  per-frame labels within each window (shifted to {0,1,2})
        video_ids  : (N,)    video index per window

    Returns:
        list of dicts, one per video:
            {'video_id': int, 'risk': 1D array, 'labels': 1D array}
    """
    videos = []

    for vid_id in np.unique(video_ids):
        mask = video_ids == vid_id
        vid_risk = risk[mask]      # (n_windows, T)
        vid_yseq = y_seq[mask]     # (n_windows, T)

        # Last-frame prediction per window → one value per video frame
        r_continuous = vid_risk[:, -1]       # (n_windows,)
        labels_continuous = vid_yseq[:, -1]  # (n_windows,)

        videos.append({
            'video_id': int(vid_id),
            'risk': r_continuous,
            'labels': labels_continuous,
        })

    return videos


# ══════════════════════════════════════════════════════════════════════════════
# Strategy 2 — Video-Level Metrics (primary, comparable to Cho et al.)
# ══════════════════════════════════════════════════════════════════════════════

def compute_video_lead_time(videos, threshold=0.65, fps=30):
    """
    Lead time per video: time (ms) between the first alarm (r_t > threshold)
    and the first frame labeled as fall.

    Positive = alarm BEFORE fall onset (anticipation).
    Negative = alarm AFTER fall onset (late detection).
    Zero     = alarm exactly at fall onset.

    This is the standard definition used by Cho et al. (2025) and comparable
    to other fall detection literature.
    """
    per_video = []

    for v in videos:
        r = v['risk']
        labels = v['labels']

        # First fall frame in the video signal
        fall_frames = np.where(labels == _FALL)[0]
        if len(fall_frames) == 0:
            continue  # no fall in this video (shouldn't happen in URFD)
        t_fall = fall_frames[0]

        # First alarm (threshold crossing)
        alarm_frames = np.where(r > threshold)[0]
        detected = len(alarm_frames) > 0

        if detected:
            t_alarm = alarm_frames[0]
            lead_frames = t_fall - t_alarm  # positive = before fall
            lead_ms = lead_frames * (1000.0 / fps)
        else:
            t_alarm = None
            lead_frames = None
            lead_ms = None

        per_video.append({
            'video_id': v['video_id'],
            'detected': detected,
            't_alarm': int(t_alarm) if t_alarm is not None else None,
            't_fall': int(t_fall),
            'lead_frames': int(lead_frames) if lead_frames is not None else None,
            'lead_ms': float(lead_ms) if lead_ms is not None else None,
            'n_frames': len(r),
        })

    # Aggregate
    detected_videos = [p for p in per_video if p['detected']]
    lead_times_ms = [p['lead_ms'] for p in detected_videos]

    n_total = len(per_video)
    n_detected = len(detected_videos)

    if lead_times_ms:
        arr = np.array(lead_times_ms)
        mean_ms = float(np.mean(arr))
        median_ms = float(np.median(arr))
        std_ms = float(np.std(arr))
    else:
        mean_ms = median_ms = std_ms = 0.0

    return {
        'mean_lead_time_ms': mean_ms,
        'median_lead_time_ms': median_ms,
        'std_lead_time_ms': std_ms,
        'n_detected': n_detected,
        'n_total': n_total,
        'detection_rate': float(n_detected / n_total) if n_total > 0 else 0.0,
        'per_video': per_video,
    }


def compute_video_monotonicity(videos, phase_threshold=0.15):
    """
    Monotonicity of the risk rise on the video-level signal.

    Measures the fraction of frame-to-frame steps where r_{t+1} >= r_t
    during the approach phase (from first r_t > phase_threshold to the fall
    onset). Computed on the continuous per-video signal, not per window.

    1.0 = perfectly smooth rise. 0.5 = random noise.
    """
    scores = []

    for v in videos:
        r = v['risk']
        labels = v['labels']

        fall_frames = np.where(labels == _FALL)[0]
        if len(fall_frames) == 0:
            continue
        t_fall = fall_frames[0]

        # Active phase: from first threshold crossing to fall onset
        above = np.where(r[:t_fall] > phase_threshold)[0]
        if len(above) < 2:
            continue

        t_start = above[0]
        r_approach = r[t_start:t_fall]

        if len(r_approach) < 2:
            continue

        diffs = np.diff(r_approach)
        mono = float(np.sum(diffs >= 0) / len(diffs))
        scores.append(mono)

    if not scores:
        return {'mean_monotonicity': 0.0, 'std_monotonicity': 0.0, 'n_videos': 0}

    return {
        'mean_monotonicity': float(np.mean(scores)),
        'std_monotonicity': float(np.std(scores)),
        'n_videos': len(scores),
        'scores': [float(s) for s in scores],
    }


def compute_video_rise_decisiveness(videos, low=0.35, high=0.65, fps=30):
    """
    Rise decisiveness on the video-level signal: time (ms) for r_t to
    transit from *low* to *high* threshold.

    Shorter = sharper state transition. An SSM should produce a faster
    transition than a smoothing-biased LSTM.
    """
    durations = []

    for v in videos:
        r = v['risk']

        above_low = np.where(r > low)[0]
        if len(above_low) == 0:
            continue
        t_low = above_low[0]

        above_high = np.where(r[t_low:] > high)[0]
        if len(above_high) == 0:
            continue

        dur = above_high[0]  # frames from t_low to first frame > high
        durations.append(dur)

    if not durations:
        return {'mean_rise_ms': 0.0, 'median_rise_ms': 0.0,
                'std_rise_ms': 0.0, 'n_videos': 0}

    arr = np.array(durations)
    return {
        'mean_rise_ms': float(np.mean(arr) * (1000.0 / fps)),
        'median_rise_ms': float(np.median(arr) * (1000.0 / fps)),
        'std_rise_ms': float(np.std(arr) * (1000.0 / fps)),
        'n_videos': len(durations),
        'durations_frames': [int(d) for d in durations],
    }


def compute_video_false_alarm(videos, threshold=0.65):
    """
    Video-level false alarm: did r_t exceed threshold during the stable
    portion of the video (before any transient/fall frames)?
    """
    n_videos_with_stable = 0
    n_false_alarms = 0

    for v in videos:
        r = v['risk']
        labels = v['labels']

        # Find end of stable phase
        non_stable = np.where(labels > _STABLE)[0]
        if len(non_stable) == 0:
            # Entire video is stable
            stable_end = len(r)
        else:
            stable_end = non_stable[0]

        if stable_end < 2:
            continue  # no meaningful stable phase

        n_videos_with_stable += 1
        r_stable = r[:stable_end]

        if np.any(r_stable > threshold):
            n_false_alarms += 1

    rate = n_false_alarms / n_videos_with_stable if n_videos_with_stable > 0 else 0.0

    return {
        'false_alarm_rate': float(rate),
        'n_false_alarms': int(n_false_alarms),
        'n_videos_with_stable': int(n_videos_with_stable),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Strategy 2 — Window-Level Metrics (secondary)
# ══════════════════════════════════════════════════════════════════════════════

def compute_decision_flickering(risk, thresholds=(0.65, 0.35)):
    """Per-window flickering: state transitions under hysteresis."""
    high, low = thresholds
    switches_list = []

    for i in range(len(risk)):
        r_seq = risk[i]
        state = 0
        n_switches = 0

        for t in range(len(r_seq)):
            r = r_seq[t]
            if state == 0:
                if r >= high:
                    state = 2; n_switches += 1
                elif r >= low:
                    state = 1; n_switches += 1
            elif state == 1:
                if r >= high:
                    state = 2; n_switches += 1
                elif r < low:
                    state = 0; n_switches += 1
            elif state == 2:
                if r < low:
                    state = 0; n_switches += 1
                elif r < high:
                    state = 1; n_switches += 1

        switches_list.append(n_switches)

    return {
        'mean_switches': float(np.mean(switches_list)),
        'median_switches': float(np.median(switches_list)),
        'std_switches': float(np.std(switches_list)),
        'max_switches': int(np.max(switches_list)),
        'min_switches': int(np.min(switches_list)),
    }


def compute_stable_suppression(risk, y_true):
    """How well r_t stays low on stable windows. Lower = better."""
    max_per_window = []
    mean_per_window = []
    for i in range(len(y_true)):
        if y_true[i] != _STABLE:
            continue
        max_per_window.append(np.max(risk[i]))
        mean_per_window.append(np.mean(risk[i]))
    if not max_per_window:
        return {}
    return {
        'global_max_risk': float(np.max(max_per_window)),
        'mean_peak_risk': float(np.mean(max_per_window)),
        'std_peak_risk': float(np.std(max_per_window)),
        'mean_avg_risk': float(np.mean(mean_per_window)),
        'n_stable': len(max_per_window),
    }


def compute_signal_separation(risk, y_true):
    """Gap between fall risk at crossing and stable peak risk."""
    stable_maxes = []
    fall_r_at_cross = []
    for i in range(len(y_true)):
        if y_true[i] == _STABLE:
            stable_maxes.append(np.max(risk[i]))
        elif y_true[i] == _FALL:
            above = np.where(risk[i] > 0.65)[0]
            if len(above) > 0:
                fall_r_at_cross.append(risk[i][above[0]])
    if not stable_maxes or not fall_r_at_cross:
        return {'margin': 0.0}
    stable_level = float(np.mean(stable_maxes))
    fall_level = float(np.mean(fall_r_at_cross))
    return {
        'margin': float(fall_level - stable_level),
        'stable_mean_max': stable_level,
        'fall_mean_at_crossing': fall_level,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Strategy 2 — Compute All
# ══════════════════════════════════════════════════════════════════════════════

def compute_all_strategy2_metrics(risk, y_true, y_seq=None, video_ids=None,
                                   threshold=0.65, hyst=(0.65, 0.35), fps=30):
    """
    Compute all Strategy 2 metrics.

    If video_ids and y_seq are provided, computes video-level metrics
    (lead time, monotonicity, rise decisiveness). Otherwise, only
    window-level metrics are computed.
    """
    results = {}

    # ── Video-level metrics (primary) ──
    if video_ids is not None and y_seq is not None:
        videos = reconstruct_video_signals(risk, y_seq, video_ids)
        results['video_lead_time'] = compute_video_lead_time(videos, threshold, fps)
        results['video_monotonicity'] = compute_video_monotonicity(videos)
        results['video_rise_decisiveness'] = compute_video_rise_decisiveness(
            videos, low=hyst[1], high=hyst[0], fps=fps)
        results['video_false_alarm'] = compute_video_false_alarm(videos, threshold)
    else:
        print("WARNING: video_ids not provided — skipping video-level metrics.")

    # ── Window-level metrics (secondary) ──
    results['flickering'] = compute_decision_flickering(risk, hyst)
    results['stable_suppression'] = compute_stable_suppression(risk, y_true)
    results['signal_separation'] = compute_signal_separation(risk, y_true)

    return results


# ── Legacy ────────────────────────────────────────────────────────────────────

def aggregate_metrics(all_metrics):
    aggregated = {}
    if not all_metrics:
        return aggregated
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics if key in m]
        if values and isinstance(values[0], (int, float)):
            aggregated[f"{key}_mean"] = np.mean(values)
            aggregated[f"{key}_std"] = np.std(values)
    return aggregated