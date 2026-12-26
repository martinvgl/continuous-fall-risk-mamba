"""
evaluation/paper_figures.py
---------------------------
Publication-quality figures for the continuous fall-risk study on OmniFall-Staged.

Rewritten for the current setup:
  - naming convention  {model}_seed{seed}_{T}_risk.npy
  - 30 fps, OmniFall-Staged (7 staged datasets, cross-subject)
  - aggregation over seeds (mean +/- std) everywhere
  - no hardcoded dataset names in titles

All metrics are recomputed from the saved risk arrays, so the figures never
depend on the structure of the *_results.json files.

Figures produced
----------------
  fig1_horizon_study.png   detection / false alarms / lead time vs window length T
  fig2_operating_point.png detection-vs-false-alarm curve as the threshold sweeps,
                           raw signal and after the decision layer
  fig3_decision_layer.png  flickering before/after the decision layer, and the
                           lead time it preserves
  fig4_signal_examples.png r(t) traces on representative fall videos, all three
                           models overlaid with the ground-truth ramp

Usage
-----
    python evaluation/paper_figures.py \
        --metrics_dir results/metrics \
        --windows_root data/processed/omnifall \
        --output_dir results/figures

    # subset of figures
    python evaluation/paper_figures.py --figures 1 3
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Constants ────────────────────────────────────────────────────────────────

FPS = 30
MS_PER_FRAME = 1000.0 / FPS

MODELS = ["mamba", "lstm", "transformer"]
SEEDS = [42, 123, 7]   # default; overridden by --seeds on the command line
HORIZONS = ["T30", "T60", "T90", "T120"]

# Horizons where the reconstruction truncates the pre-fall phase, so the lead
# time is not measurable (same limitation as in the results tables).
LEAD_VALID = {"T30", "T60"}

COLORS = {
    "mamba": "#C1272D",        # deep red
    "lstm": "#2E5A88",         # slate blue
    "transformer": "#3F7D3F",  # forest green
}
LABELS = {
    "mamba": "Mamba (SSM)",
    "lstm": "LSTM",
    "transformer": "Transformer",
}
MARKERS = {"mamba": "o", "lstm": "s", "transformer": "^"}

SHOW_TITLES = True   # set False (or pass --no_titles) for camera-ready figures:
# in a paper the caption carries this information, and an in-figure title
# duplicates it — with the risk of the two drifting apart.


def _suptitle(fig, text, **kw):
    """Draw a figure title only when titles are enabled."""
    if SHOW_TITLES:
        fig.suptitle(text, **kw)


THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
# Capped at 0.65: this is the hysteresis high threshold used throughout, and
# the range over which the reported results are documented. Sweeping further
# would display an operating regime the text does not cover.

_STABLE, _TRANSIENT, _FALL = 0, 1, 2

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 110,
})


# ── Loading and reconstruction ───────────────────────────────────────────────

def reconstruct_video_signals(risk, y_seq, video_ids, risk_true=None):
    """
    Group stride-1 windows back into per-video sequences. The last frame of each
    window is the prediction frame, so the sequence of last frames is the video's
    per-frame timeline (from frame T-1 onward).
    """
    videos = []
    for vid in np.unique(video_ids):
        idx = np.where(video_ids == vid)[0]
        v = {
            "vid": int(vid),
            "risk": risk[idx, -1].astype(float),
            "labels": y_seq[idx, -1].astype(int),
        }
        if risk_true is not None:
            v["truth"] = risk_true[idx, -1].astype(float)
        videos.append(v)
    return videos


def load_run(metrics_dir, windows_root, model, seed, t_tag, want_truth=False):
    """Load one run and return per-video signals, or None if files are missing."""
    risk_path = Path(metrics_dir) / f"{model}_seed{seed}_{t_tag}_risk.npy"
    wdir = Path(windows_root) / f"windows_{t_tag}"
    if not risk_path.exists() or not (wdir / "y_seq_test.npy").exists():
        return None

    risk = np.load(risk_path)
    y_seq = np.load(wdir / "y_seq_test.npy") + 1        # raw {-1,0,1} -> {0,1,2}
    vids = np.load(wdir / "video_ids_test.npy")
    if risk.shape[0] != y_seq.shape[0]:
        print(f"  ! size mismatch for {risk_path.name}, skipping")
        return None

    truth = None
    if want_truth and (wdir / "risk_seq_test.npy").exists():
        truth = np.load(wdir / "risk_seq_test.npy")
    return reconstruct_video_signals(risk, y_seq, vids, truth)


def load_video_names(windows_root, t_tag):
    p = Path(windows_root) / f"windows_{t_tag}" / "video_names_test.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


# ── Metrics recomputed from the signals ──────────────────────────────────────

def ema_smooth(r, alpha):
    if alpha >= 1.0:
        return r
    out = np.empty_like(r)
    out[0] = r[0]
    for t in range(1, len(r)):
        out[t] = alpha * r[t] + (1 - alpha) * out[t - 1]
    return out


def decide(r, high, low, debounce):
    """Two-state hysteresis with debounce; returns a 0/1 decision array."""
    d = np.zeros(len(r), dtype=int)
    state, above = 0, 0
    for t in range(len(r)):
        if state == 0:
            if r[t] > high:
                above += 1
                if above >= debounce:
                    state, above = 1, 0
            else:
                above = 0
        else:
            if r[t] < low:
                state = 0
        d[t] = state
    return d


def metrics_at_threshold(videos, threshold, decision=None):
    """
    Detection rate, false-alarm rate and median lead time at a given threshold.
    If `decision` is a dict(alpha, band, debounce), the decision layer is applied
    and the alarm is the decision instead of a bare threshold crossing.
    """
    n_fall = n_det = n_stable = n_fa = 0
    leads = []
    for v in videos:
        r, labels = v["risk"], v["labels"]
        if decision is None:
            alarm = (r > threshold).astype(int)
        else:
            low = max(0.0, threshold - decision["band"])
            alarm = decide(ema_smooth(r, decision["alpha"]),
                           high=threshold, low=low,
                           debounce=decision["debounce"])
        fired = np.where(alarm > 0)[0]

        fall_frames = np.where(labels == _FALL)[0]
        if len(fall_frames) > 0:
            n_fall += 1
            if len(fired) > 0:
                n_det += 1
                leads.append((fall_frames[0] - fired[0]) * MS_PER_FRAME)

        non_stable = np.where(labels > _STABLE)[0]
        stable_end = non_stable[0] if len(non_stable) > 0 else len(r)
        if stable_end >= 2:
            n_stable += 1
            if np.any(alarm[:stable_end] > 0):
                n_fa += 1

    return {
        "detection": 100.0 * n_det / n_fall if n_fall else np.nan,
        "false_alarm": 100.0 * n_fa / n_stable if n_stable else np.nan,
        "lead_ms": float(np.median(leads)) if leads else np.nan,
    }


def count_switches(d):
    """Number of state changes in a binary decision sequence."""
    return int(np.sum(d[1:] != d[:-1])) if len(d) > 1 else 0


def raw_flickering(videos, threshold=0.65):
    """
    Instability of the RAW signal: binary alarm on/off transitions per video from
    naive thresholding of r(t), with no smoothing, hysteresis or debounce.
    Identical definition to evaluation/decision_layer.py, so that the before/after
    ratio compares the same object.
    """
    switches = []
    for v in videos:
        d = (np.asarray(v["risk"]) > threshold).astype(int)
        switches.append(int(np.sum(d[1:] != d[:-1])) if len(d) > 1 else 0)
    return float(np.mean(switches)) if switches else np.nan


def flickering(videos, high, low, decision=None):
    """
    Mean alarm state transitions per video. Without a decision config this is the
    naive-threshold count on the raw signal; with one it is the count after
    smoothing, hysteresis and debounce. Both count the same object.
    """
    if decision is None:
        return raw_flickering(videos, threshold=high)
    sw = []
    for v in videos:
        d = decide(ema_smooth(v["risk"], decision["alpha"]),
                   high=high, low=low, debounce=decision["debounce"])
        sw.append(count_switches(d))
    return float(np.mean(sw)) if sw else np.nan


def mean_std(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return np.nan, np.nan
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, s


# ── Figure 1: horizon study ──────────────────────────────────────────────────

def fig_horizon_study(metrics_dir, windows_root, out_path, threshold=0.65,
                      seeds=None):
    seeds = seeds or SEEDS
    """Detection, false alarms and lead time as a function of window length T."""
    data = {m: {"det": [], "det_s": [], "fa": [], "fa_s": [],
                "lead": [], "lead_s": []} for m in MODELS}

    for model in MODELS:
        for t_tag in HORIZONS:
            dets, fas, leads = [], [], []
            for seed in seeds:
                videos = load_run(metrics_dir, windows_root, model, seed, t_tag)
                if videos is None:
                    continue
                m = metrics_at_threshold(videos, threshold)
                dets.append(m["detection"])
                fas.append(m["false_alarm"])
                if t_tag in LEAD_VALID:
                    leads.append(m["lead_ms"])
            dm, ds = mean_std(dets)
            fm, fs = mean_std(fas)
            lm, ls = mean_std(leads)
            data[model]["det"].append(dm);   data[model]["det_s"].append(ds)
            data[model]["fa"].append(fm);    data[model]["fa_s"].append(fs)
            data[model]["lead"].append(lm);  data[model]["lead_s"].append(ls)

    x = np.arange(len(HORIZONS))
    xticklabels = [f"{t[1:]}\n({int(t[1:])/FPS:.1f}s)" for t in HORIZONS]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    panels = [
        ("det", "det_s", "Detection rate (%)", "Detection", None),
        ("fa", "fa_s", "False alarm rate (%)", "False alarms", None),
        ("lead", "lead_s", "Median lead time (ms)", "Anticipation", None),
    ]
    for ax, (key, skey, ylab, title, _) in zip(axes, panels):
        for model in MODELS:
            y = np.array(data[model][key], dtype=float)
            e = np.array(data[model][skey], dtype=float)
            ax.errorbar(x, y, yerr=e, label=LABELS[model], color=COLORS[model],
                        marker=MARKERS[model], markersize=5, capsize=3,
                        linewidth=1.6, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(xticklabels)
        ax.set_xlabel("Window length T (frames)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle=":")

    # mark the horizons where lead time is not measurable
    ax = axes[2]
    for i, t_tag in enumerate(HORIZONS):
        if t_tag not in LEAD_VALID:
            ax.axvspan(i - 0.4, i + 0.4, color="0.85", alpha=0.6, zorder=0)
    ax.text(0.98, 0.04, "shaded: lead time not measurable\n(pre-fall phase truncated)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
            color="0.35")

    axes[0].legend(frameon=False, loc="lower right")
    _suptitle(fig, f"Effect of the temporal horizon at equal capacity "
                 f"(OmniFall-Staged, {len(seeds)} seeds, τ = {threshold})",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


# ── Figure 2: operating point (threshold sweep) ──────────────────────────────

def fig_operating_point(metrics_dir, windows_root, out_path, t_tag="T30",
                        alpha=0.3, band=0.30, debounce=3, seeds=None):
    seeds = seeds or SEEDS
    """Detection vs false alarms as the threshold sweeps, raw and after decision."""
    dec_cfg = {"alpha": alpha, "band": band, "debounce": debounce}
    curves = {m: {"raw_det": [], "raw_fa": [], "dec_det": [], "dec_fa": []}
              for m in MODELS}

    for model in MODELS:
        for thr in THRESHOLDS:
            rd, rf, dd, df = [], [], [], []
            for seed in seeds:
                videos = load_run(metrics_dir, windows_root, model, seed, t_tag)
                if videos is None:
                    continue
                mr = metrics_at_threshold(videos, thr)
                md = metrics_at_threshold(videos, thr, decision=dec_cfg)
                rd.append(mr["detection"]); rf.append(mr["false_alarm"])
                dd.append(md["detection"]); df.append(md["false_alarm"])
            curves[model]["raw_det"].append(mean_std(rd)[0])
            curves[model]["raw_fa"].append(mean_std(rf)[0])
            curves[model]["dec_det"].append(mean_std(dd)[0])
            curves[model]["dec_fa"].append(mean_std(df)[0])

    # Side by side, rendered across both columns (figure* in the paper).
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # left: operating characteristic
    ax = axes[0]
    for model in MODELS:
        ax.plot(curves[model]["raw_fa"], curves[model]["raw_det"],
                color=COLORS[model], marker=MARKERS[model], markersize=4,
                linewidth=1.5, alpha=0.55, linestyle="--",
                label=f"{LABELS[model]} — raw")
        ax.plot(curves[model]["dec_fa"], curves[model]["dec_det"],
                color=COLORS[model], marker=MARKERS[model], markersize=4,
                linewidth=1.9, label=f"{LABELS[model]} — decision layer")
    ax.set_xlabel("False alarm rate (%)")
    ax.set_ylabel("Detection rate (%)")
    ax.set_title("Operating characteristic")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # right: false alarms vs threshold, showing controllability
    ax = axes[1]
    for model in MODELS:
        ax.plot(THRESHOLDS, curves[model]["raw_fa"], color=COLORS[model],
                linestyle="--", linewidth=1.5, alpha=0.55,
                marker=MARKERS[model], markersize=4)
        ax.plot(THRESHOLDS, curves[model]["dec_fa"], color=COLORS[model],
                linewidth=1.9, marker=MARKERS[model], markersize=4,
                label=LABELS[model])
    ax.set_xlabel("Decision threshold τ")
    ax.set_ylabel("False alarm rate (%)")
    ax.set_title("Controllability of the false-alarm rate")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.02, 0.04, "dashed: raw signal    solid: after decision layer",
            transform=ax.transAxes, fontsize=7.5, color="0.35")

    _suptitle(fig, f"Operating point analysis ({t_tag}, {len(seeds)} seeds)",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


# ── Figure 3: decision layer ─────────────────────────────────────────────────

def _parse_mean_std(cell):
    """Parse a 'mean±std' cell from decision_layer.csv into (mean, std)."""
    if cell is None:
        return np.nan, np.nan
    cell = str(cell).strip()
    if cell in ("", "-", "N/A", "  -  ", "  N/A "):
        return np.nan, np.nan
    sep = "±" if "±" in cell else ("+/-" if "+/-" in cell else None)
    if sep is None:
        try:
            return float(cell), 0.0
        except ValueError:
            return np.nan, np.nan
    m, s = cell.split(sep, 1)
    try:
        return float(m), float(s)
    except ValueError:
        return np.nan, np.nan


def load_decision_csv(path, t_tag="T30"):
    """
    Read the aggregated table written by evaluation/decision_layer.py.

    Reading the CSV rather than recomputing guarantees the figure and the paper
    quote the same numbers. Recomputation drifted from decision_layer.py in past
    versions (different metric definitions, stale seed sets), which is exactly
    the failure mode this avoids. Returns None if the file is absent, in which
    case the caller falls back to recomputation.
    """
    import csv
    p = Path(path)
    if not p.exists():
        return None
    out = {}
    with open(p, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("T") != t_tag:
                continue
            out[row["model"]] = {
                "before": _parse_mean_std(row.get("flick_before_mean_std")),
                "after": _parse_mean_std(row.get("flick_after_mean_std")),
                "lead": _parse_mean_std(row.get("lead_ms_mean_std")),
            }
    return out or None


def fig_decision_layer(metrics_dir, windows_root, out_path,
                       high=0.65, low=0.35, alpha=0.3, debounce=3, seeds=None,
                       decision_csv="results/decision_layer.csv"):
    """
    Flickering before/after the decision layer, and the lead time preserved.

    Values are read from decision_layer.csv when available so that the figure
    cannot diverge from the numbers reported in the text; otherwise they are
    recomputed from the risk arrays.
    """
    seeds = seeds or SEEDS
    t_tag = "T30"
    dec_cfg = {"alpha": alpha, "band": high - low, "debounce": debounce}
    before = {m: (np.nan, np.nan) for m in MODELS}
    after = {m: (np.nan, np.nan) for m in MODELS}
    lead_after = {m: (np.nan, np.nan) for m in MODELS}

    csv_data = load_decision_csv(decision_csv, t_tag=t_tag)
    if csv_data is not None:
        print(f"    reading {decision_csv} (authoritative)")
        for model in MODELS:
            if model in csv_data:
                before[model] = csv_data[model]["before"]
                after[model] = csv_data[model]["after"]
                lead_after[model] = csv_data[model]["lead"]
    else:
        print(f"    {decision_csv} not found, recomputing")
        for model in MODELS:
            b, a, l = [], [], []
            for seed in seeds:
                videos = load_run(metrics_dir, windows_root, model, seed, t_tag)
                if videos is None:
                    continue
                b.append(flickering(videos, high, low, decision=None))
                a.append(flickering(videos, high, low, decision=dec_cfg))
                l.append(metrics_at_threshold(videos, high,
                                              decision=dec_cfg)["lead_ms"])
            before[model] = mean_std(b)
            after[model] = mean_std(a)
            lead_after[model] = mean_std(l)

    # Stacked vertically so each panel spans the full width of a single
    # column, keeping bar labels and axis text readable at print size.
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 7.5))
    x = np.arange(len(MODELS))
    w = 0.36

    # left: flickering before/after
    ax = axes[0]
    bm = [before[m][0] for m in MODELS]
    bs = [before[m][1] for m in MODELS]
    am = [after[m][0] for m in MODELS]
    as_ = [after[m][1] for m in MODELS]
    ax.bar(x - w / 2, bm, w, yerr=bs, capsize=3, label="raw signal",
           color="0.72", edgecolor="0.35")
    ax.bar(x + w / 2, am, w, yerr=as_, capsize=3, label="after decision layer",
           color=[COLORS[m] for m in MODELS], edgecolor="0.25")
    for i, m in enumerate(MODELS):
        if np.isfinite(bm[i]) and bm[i] > 0:
            red = 100.0 * (bm[i] - am[i]) / bm[i]
            ax.text(i, max(bm[i], am[i]) * 1.06, f"−{red:.0f}%",
                    ha="center", fontsize=8.5, color="0.25")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in MODELS], fontsize=9)
    ax.set_ylabel("Alarm state switches per video")
    ax.set_title("Decision instability")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="y", linestyle=":")

    # right: lead time preserved
    ax = axes[1]
    lm = [lead_after[m][0] for m in MODELS]
    ls = [lead_after[m][1] for m in MODELS]
    ax.bar(x, lm, 0.5, yerr=ls, capsize=3,
           color=[COLORS[m] for m in MODELS], edgecolor="0.25")
    for i, val in enumerate(lm):
        if np.isfinite(val):
            ax.text(i, val + max(ls[i], 8), f"{val:.0f} ms",
                    ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in MODELS], fontsize=9)
    ax.set_ylabel("Median lead time (ms)")
    ax.set_title("Median lead time after shaping")
    ax.grid(alpha=0.25, axis="y", linestyle=":")

    _suptitle(fig, f"Decision layer (α = {alpha}, hysteresis {low}–{high}, "
                 f"debounce = {debounce}) — {t_tag}, {len(seeds)} seeds",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


# ── Figure 4: example risk traces ────────────────────────────────────────────

def fig_signal_examples(metrics_dir, windows_root, out_path, t_tag="T30",
                        seed=42, n_examples=4, high=0.65):
    """Overlay the three models' r(t) on a few representative fall videos."""
    per_model = {}
    for model in MODELS:
        v = load_run(metrics_dir, windows_root, model, seed, t_tag,
                     want_truth=True)
        if v is not None:
            per_model[model] = {x["vid"]: x for x in v}
    if not per_model:
        print("  ! no runs found for the example figure")
        return

    names = load_video_names(windows_root, t_tag)

    # pick fall videos long enough to show a pre-fall phase
    ref = per_model[MODELS[0]] if MODELS[0] in per_model else next(iter(per_model.values()))
    candidates = []
    for vid, v in ref.items():
        falls = np.where(v["labels"] == _FALL)[0]
        if len(falls) == 0:
            continue
        onset = falls[0]
        if onset >= 20 and len(v["risk"]) - onset >= 10:
            candidates.append((vid, onset, len(v["risk"])))
    candidates.sort(key=lambda c: -c[1])          # longest pre-fall phase first
    chosen = candidates[:n_examples]
    if not chosen:
        print("  ! no suitable fall videos found")
        return

    n = len(chosen)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.2), squeeze=False)
    axes = axes[0]

    for ax, (vid, onset, length) in zip(axes, chosen):
        t = np.arange(length) / FPS
        for model in MODELS:
            if model not in per_model or vid not in per_model[model]:
                continue
            v = per_model[model][vid]
            ax.plot(t[:len(v["risk"])], v["risk"], color=COLORS[model],
                    linewidth=1.5, label=LABELS[model], alpha=0.9)
        # ground-truth ramp
        v0 = ref[vid]
        if "truth" in v0 and v0["truth"] is not None:
            ax.plot(t[:len(v0["truth"])], v0["truth"], color="0.4",
                    linewidth=1.2, linestyle=":", label="target ramp")
        ax.axvline(onset / FPS, color="0.2", linestyle="--", linewidth=1.1)
        ax.axhline(high, color="0.55", linestyle="-.", linewidth=0.9)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("Time (s)")
        title = f"video {vid}"
        if names and vid < len(names):
            title = names[vid].split("/")[-1][:24]
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.2, linestyle=":")

    axes[0].set_ylabel("Risk r(t)")
    axes[0].text(0.03, 0.93, "dashed: fall onset\ndash-dot: τ",
                 transform=axes[0].transAxes, fontsize=7.5, va="top",
                 color="0.35")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    _suptitle(fig, f"Continuous risk signals on fall videos ({t_tag}, seed {seed})",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_dir", default="results/metrics")
    ap.add_argument("--windows_root", default="data/processed/omnifall")
    ap.add_argument("--output_dir", default="results/figures")
    ap.add_argument("--figures", nargs="+", type=int, default=[1, 2, 3, 4],
                    help="which figures to generate (1-4)")
    ap.add_argument("--t_tag", default="T30",
                    help="horizon used for figures 2 and 4")
    ap.add_argument("--threshold", type=float, default=0.65)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--debounce", type=int, default=3)
    ap.add_argument("--low", type=float, default=0.35)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS,
                    help="random seeds to aggregate over")
    ap.add_argument("--no_titles", action="store_true",
                    help="drop in-figure titles (camera-ready: the caption\n                          carries this information)")
    ap.add_argument("--decision_csv", default="results/decision_layer.csv",
                    help="aggregated table from decision_layer.py; read as the\n                          authoritative source for figure 3")
    args = ap.parse_args()

    global SHOW_TITLES
    SHOW_TITLES = not args.no_titles

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Generating figures into {out}\n")

    if 1 in args.figures:
        print("Figure 1 — horizon study")
        fig_horizon_study(args.metrics_dir, args.windows_root,
                          out / "fig1_horizon_study.png",
                          threshold=args.threshold, seeds=args.seeds)

    if 2 in args.figures:
        print("Figure 2 — operating point")
        fig_operating_point(args.metrics_dir, args.windows_root,
                            out / "fig2_operating_point.png",
                            t_tag=args.t_tag, alpha=args.alpha,
                            band=args.threshold - args.low,
                            debounce=args.debounce, seeds=args.seeds)

    if 3 in args.figures:
        print("Figure 3 — decision layer")
        fig_decision_layer(args.metrics_dir, args.windows_root,
                           out / "fig3_decision_layer.png",
                           high=args.threshold, low=args.low,
                           alpha=args.alpha, debounce=args.debounce,
                           seeds=args.seeds, decision_csv=args.decision_csv)

    if 4 in args.figures:
        print("Figure 4 — signal examples")
        fig_signal_examples(args.metrics_dir, args.windows_root,
                            out / "fig4_signal_examples.png",
                            t_tag=args.t_tag)

    print("\nDone.")


if __name__ == "__main__":
    main()