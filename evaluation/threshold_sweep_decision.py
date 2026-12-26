"""
evaluation/threshold_sweep_decision.py
--------------------------------------
Detection / false-alarm sweep on the risk signal AFTER the decision layer, and a
side-by-side comparison with the RAW-signal sweep. The point: the raw continuous
signal is controllable but has a high false-alarm floor (a single stable frame
above threshold condemns the whole video). The decision layer (EMA smoothing +
two-state hysteresis + debounce) is designed to suppress exactly those isolated
excursions. This script quantifies how much the decision layer lowers the FA
floor while keeping detection — i.e. whether signal shaping unlocks an operating
point that the raw signal cannot reach.

For each operating threshold τ we:
  RAW   : alarm if r(t) > τ anywhere in the stable phase (as in threshold_sweep).
  DECIDED: run the decision layer with the high threshold = τ (low = τ - band,
           EMA alpha, debounce k), then alarm if the DECISION fires.

Detection: a fall video counts as detected if the alarm/decision fires at all.
False alarm: a video with a stable phase counts as FA if the alarm/decision
             fires during that stable phase.

Usage:
    python evaluation/threshold_sweep_decision.py \
        --models mamba lstm transformer \
        --metrics_dir results/metrics \
        --data_dir data/processed/omnifall/windows_T30 \
        --seed 42 --t_tag T30 \
        --alpha 0.3 --debounce 3 --band 0.30
"""

import argparse
from pathlib import Path
import numpy as np

_STABLE, _TRANSIENT, _FALL = 0, 1, 2
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]


# ── Signal reconstruction (per video) ────────────────────────────────────────

def reconstruct_video_signals(risk, y_seq, video_ids):
    """Group per-window last-frame risk/labels into per-video sequences."""
    videos = []
    for vid in np.unique(video_ids):
        idx = np.where(video_ids == vid)[0]
        videos.append({
            "risk": risk[idx, -1].astype(float),
            "labels": y_seq[idx, -1].astype(int),
        })
    return videos


# ── Decision layer (EMA + 2-state hysteresis + debounce) ─────────────────────

def ema_smooth(r, alpha):
    if alpha >= 1.0:
        return r
    out = np.empty_like(r)
    out[0] = r[0]
    for t in range(1, len(r)):
        out[t] = alpha * r[t] + (1 - alpha) * out[t - 1]
    return out


def decide(r, high, low, debounce):
    """Two-state hysteresis with debounce. Returns a 0/1 decision array."""
    d = np.zeros(len(r), dtype=int)
    state = 0
    above = 0
    for t in range(len(r)):
        if state == 0:
            if r[t] > high:
                above += 1
                if above >= debounce:
                    state = 1
                    above = 0
            else:
                above = 0
        else:  # state == 1
            if r[t] < low:
                state = 0
        d[t] = state
    return d


# ── Metrics from a per-video binary alarm signal ─────────────────────────────

def metrics_from_alarm(videos, alarm_fn):
    """
    alarm_fn(risk) -> 0/1 array. Compute detection rate, FA rate, median lead.
    """
    n_fall = n_det = 0
    n_stable = n_fa = 0
    leads = []
    for v in videos:
        r, labels = v["risk"], v["labels"]
        a = alarm_fn(r)
        fired = np.where(a > 0)[0]

        fall_frames = np.where(labels == _FALL)[0]
        if len(fall_frames) > 0:
            n_fall += 1
            if len(fired) > 0:
                n_det += 1
                leads.append((fall_frames[0] - fired[0]) * (1000.0 / 30))

        non_stable = np.where(labels > _STABLE)[0]
        stable_end = non_stable[0] if len(non_stable) > 0 else len(r)
        if stable_end >= 2:
            n_stable += 1
            if np.any(a[:stable_end] > 0):
                n_fa += 1

    return {
        "detection_rate": n_det / n_fall if n_fall else 0.0,
        "false_alarm_rate": n_fa / n_stable if n_stable else 0.0,
        "median_lead_ms": float(np.median(leads)) if leads else 0.0,
    }


def raw_alarm(threshold):
    return lambda r: (r > threshold).astype(int)


def decided_alarm(threshold, alpha, band, debounce):
    low = max(0.0, threshold - band)
    return lambda r: decide(ema_smooth(r, alpha), high=threshold, low=low,
                            debounce=debounce)


# ── Loading ──────────────────────────────────────────────────────────────────

def load_videos(model_name, metrics_dir, data_dir, seed, t_tag):
    prefix = f"{model_name}_seed{seed}_{t_tag}"
    risk = np.load(Path(metrics_dir) / f"{prefix}_risk.npy")
    y_seq = np.load(Path(data_dir) / "y_seq_test.npy") + 1
    vids = np.load(Path(data_dir) / "video_ids_test.npy")
    return reconstruct_video_signals(risk, y_seq, vids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mamba", "lstm", "transformer"])
    ap.add_argument("--metrics_dir", default="results/metrics")
    ap.add_argument("--data_dir", default="data/processed/omnifall/windows_T30")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 7, 1, 2024])
    ap.add_argument("--t_tag", default="T30")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--debounce", type=int, default=3)
    ap.add_argument("--band", type=float, default=0.30,
                    help="hysteresis width: low = high - band")
    args = ap.parse_args()

    def mstd(xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return None, None
        m = sum(xs) / len(xs)
        s = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
        return m, s

    for model_name in args.models:
        # collect over seeds
        raw_fa = {t: [] for t in THRESHOLDS}
        raw_det = {t: [] for t in THRESHOLDS}
        dec_fa = {t: [] for t in THRESHOLDS}
        dec_det = {t: [] for t in THRESHOLDS}

        n_ok = 0
        for seed in args.seeds:
            try:
                videos = load_videos(model_name, args.metrics_dir, args.data_dir,
                                     seed, args.t_tag)
            except FileNotFoundError:
                continue
            n_ok += 1
            for t in THRESHOLDS:
                mr = metrics_from_alarm(videos, raw_alarm(t))
                md = metrics_from_alarm(videos,
                                        decided_alarm(t, args.alpha, args.band,
                                                      args.debounce))
                raw_fa[t].append(mr["false_alarm_rate"] * 100)
                raw_det[t].append(mr["detection_rate"] * 100)
                dec_fa[t].append(md["false_alarm_rate"] * 100)
                dec_det[t].append(md["detection_rate"] * 100)

        if n_ok == 0:
            print(f"\n{model_name.upper()}: no checkpoints found, skipping.")
            continue

        print("\n" + "=" * 96)
        print(f"  {model_name.upper()}  —  RAW signal vs AFTER decision layer "
              f"(alpha={args.alpha}, debounce={args.debounce}, band={args.band})")
        print(f"  averaged over {n_ok} seed(s)")
        print("=" * 96)
        print(f"{'τ':>6} | {'RAW Det%':>13} {'RAW FA%':>13} | "
              f"{'DEC Det%':>13} {'DEC FA%':>13}")
        print("-" * 96)
        for t in THRESHOLDS:
            rd, rds = mstd(raw_det[t]); rf, rfs = mstd(raw_fa[t])
            dd, dds = mstd(dec_det[t]); df, dfs = mstd(dec_fa[t])
            print(f"{t:>6.2f} | {rd:>8.1f}±{rds:<4.1f} {rf:>8.1f}±{rfs:<4.1f} | "
                  f"{dd:>8.1f}±{dds:<4.1f} {df:>8.1f}±{dfs:<4.1f}")
        print("=" * 96)

        # best operating point under FA<5% and FA<10%, raw vs decided
        for cap in (5.0, 10.0):
            def best(det_d, fa_d):
                cand = [(t, mstd(det_d[t])[0], mstd(fa_d[t])[0]) for t in THRESHOLDS]
                cand = [(t, d, f) for (t, d, f) in cand if f is not None and f <= cap]
                if not cand:
                    return None
                return max(cand, key=lambda x: x[1])
            br = best(raw_det, raw_fa)
            bd = best(dec_det, dec_fa)
            print(f"  Best op. point FA<{cap:.0f}%:")
            print(f"    RAW    : " + (f"τ={br[0]:.2f} Det={br[1]:.1f}% FA={br[2]:.1f}%"
                                      if br else "unreachable"))
            print(f"    DECIDED: " + (f"τ={bd[0]:.2f} Det={bd[1]:.1f}% FA={bd[2]:.1f}%"
                                      if bd else "unreachable"))
        print("=" * 96)


if __name__ == "__main__":
    main()