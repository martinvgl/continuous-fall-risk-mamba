"""
evaluation/show_results.py
--------------------------
Aggregate and display evaluation results from results/metrics/*.json
in a readable table, with mean ± std across seeds.

Usage:
    python evaluation/show_results.py
    python evaluation/show_results.py --metrics_dir results/metrics
    python evaluation/show_results.py --csv results/summary.csv   # also write CSV
"""

import argparse
import json
import glob
import re
from pathlib import Path
from collections import defaultdict
import statistics


def parse_name(fname):
    """
    Extract (model, T, seed) from a results filename like
    'mamba_seed42_T60_results.json' or 'mamba_seed42_results.json'.
    """
    base = Path(fname).stem.replace("_results", "")
    model = base.split("_")[0]
    seed_m = re.search(r"seed(\d+)", base)
    seed = int(seed_m.group(1)) if seed_m else None
    t_m = re.search(r"_(T\d+)", base)
    T = t_m.group(1) if t_m else "T30"
    novel = "novelocity" in base
    return model, T, seed, novel


def extract_metrics(data):
    """Pull the key control-oriented metrics from a results dict (robust to missing keys)."""
    out = {}

    vlt = data.get("video_lead_time", {})            # confirmation (tau=0.65)
    vlt_e = data.get("video_lead_time_early", {})     # early warning (tau=0.35)
    vfa = data.get("video_false_alarm", {})
    mono = data.get("video_monotonicity", {})
    sep = data.get("signal_separation", {})
    flick = data.get("flickering", {})

    # Detection rate comes from the lead-time block
    out["detection_%"] = vlt.get("detection_rate", None)
    out["false_alarm_%"] = vfa.get("false_alarm_rate", None)
    out["lead_conf_ms"] = vlt.get("median_lead_time_ms", None)
    out["lead_early_ms"] = vlt_e.get("median_lead_time_ms", None)
    out["monotonicity"] = mono.get("mean_monotonicity", None)
    out["separation"] = sep.get("margin", None)
    out["flicker_mean"] = flick.get("mean_switches", None)
    return out


def fmt(val, pct=False):
    if val is None:
        return "  -  "
    if pct:
        # detection/FA stored as fraction or percent?
        v = val * 100 if val <= 1.0 else val
        return f"{v:5.1f}"
    return f"{val:6.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_dir", default="results/metrics")
    ap.add_argument("--csv", default=None, help="Optional path to also write a CSV")
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.metrics_dir) / "*results*.json")))
    if not files:
        print(f"No result JSON files found in {args.metrics_dir}")
        return

    # group[(model, T)][metric] = list of values across seeds
    group = defaultdict(lambda: defaultdict(list))
    seeds_seen = defaultdict(set)

    for f in files:
        model, T, seed, novel = parse_name(f)
        if novel:
            model = model + "(no-vel)"
        try:
            with open(f) as fh:
                data = json.load(fh)
        except Exception as e:
            print(f"  skip {f}: {e}")
            continue
        m = extract_metrics(data)
        for k, v in m.items():
            if v is not None:
                group[(model, T)][k].append(v)
        seeds_seen[(model, T)].add(seed)

    # Build table
    metric_cols = ["detection_%", "false_alarm_%", "lead_early_ms", "lead_conf_ms",
                   "monotonicity", "separation", "flicker_mean"]
    headers = ["Model", "T", "seeds", "Detect%", "FA%", "LeadEarly", "LeadConf",
               "Mono", "Sep", "Flick"]

    print()
    print("=" * 100)
    print("  EVALUATION SUMMARY  (mean ± std across seeds)")
    print("=" * 100)
    rowfmt = "{:<16}{:<6}{:<7}{:<10}{:<9}{:<11}{:<10}{:<8}{:<8}{:<8}"
    print(rowfmt.format(*headers))
    print("-" * 100)

    csv_rows = [headers]

    for (model, T) in sorted(group.keys()):
        n_seeds = len([s for s in seeds_seen[(model, T)] if s is not None])
        cells = []
        for col in metric_cols:
            vals = group[(model, T)][col]
            if not vals:
                cells.append("  -  ")
                continue
            mean = statistics.mean(vals)
            std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            pct = col in ("detection_%", "false_alarm_%")
            if pct:
                mean_d = mean * 100 if mean <= 1.0 else mean
                std_d = std * 100 if mean <= 1.0 else std
                cells.append(f"{mean_d:4.1f}±{std_d:3.1f}")
            elif col in ("lead_early_ms", "lead_conf_ms"):
                cells.append(f"{mean:5.0f}±{std:<3.0f}")
            else:
                cells.append(f"{mean:.3f}")
        print(rowfmt.format(model, T, n_seeds, *cells))
        csv_rows.append([model, T, n_seeds] + cells)

    print("=" * 100)
    print("Detect% = fall detection rate (tau=0.65) | FA% = false alarm rate (lower better)")
    print("LeadEarly = median lead @ tau=0.35 (anticipation) | LeadConf = median lead @ tau=0.65")
    print("Mono = monotonicity | Sep = signal separation margin | Flick = mean state switches")
    print()

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as fh:
            csv.writer(fh).writerows(csv_rows)
        print(f"CSV written to {args.csv}")


if __name__ == "__main__":
    main()