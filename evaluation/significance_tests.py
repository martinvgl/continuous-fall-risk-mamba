"""
evaluation/significance_tests.py
--------------------------------
Statistical comparison of models across seeds, from results/metrics/*.json.

For each horizon T and each metric, compares Mamba vs each baseline (LSTM,
Transformer) using:
  - Welch's t-test (does not assume equal variance)
  - Cohen's d (effect size — more informative than p-value at small n)
  - 95% confidence interval on the mean difference

IMPORTANT — read before interpreting:
  With only 3 seeds per configuration, statistical power is very low. A
  "non-significant" result (p > 0.05) does NOT mean the models are equal; it
  means 3 seeds are not enough to prove a difference. At this sample size, the
  EFFECT SIZE (Cohen's d) is the more meaningful number:
      |d| < 0.2  negligible
      |d| ~ 0.5  medium
      |d| > 0.8  large
  Report both, and be honest that n=3 limits statistical conclusions.

Usage:
    python evaluation/significance_tests.py
    python evaluation/significance_tests.py --metrics_dir results/metrics
    python evaluation/significance_tests.py --csv results/significance.csv
"""

import argparse
import json
import glob
import re
from pathlib import Path
from collections import defaultdict
import math


# ── Parse filenames (same convention as show_results.py) ─────────────────────

def parse_name(fname):
    base = Path(fname).stem.replace("_results", "")
    model = base.split("_")[0]
    seed_m = re.search(r"seed(\d+)", base)
    seed = int(seed_m.group(1)) if seed_m else None
    t_m = re.search(r"_(T\d+)", base)
    T = t_m.group(1) if t_m else "T30"
    novel = "novelocity" in base
    return model, T, seed, novel


def extract_metrics(data):
    """Same keys as show_results.py, so both scripts agree."""
    vlt = data.get("video_lead_time", {})
    vlt_e = data.get("video_lead_time_early", {})
    vfa = data.get("video_false_alarm", {})
    mono = data.get("video_monotonicity", {})
    sep = data.get("signal_separation", {})
    flick = data.get("flickering", {})
    return {
        "detection_%": vlt.get("detection_rate", None),
        "false_alarm_%": vfa.get("false_alarm_rate", None),
        "lead_conf_ms": vlt.get("median_lead_time_ms", None),
        "lead_early_ms": vlt_e.get("median_lead_time_ms", None),
        "monotonicity": mono.get("mean_monotonicity", None),
        "separation": sep.get("margin", None),
        "flicker_mean": flick.get("mean_switches", None),
    }


# ── Statistics (no scipy dependency; implemented directly) ───────────────────

def mean(xs):
    return sum(xs) / len(xs)


def sample_var(xs):
    """Sample variance (n-1 denominator)."""
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def welch_t_test(a, b):
    """
    Welch's t-test for two independent samples.
    Returns (t_statistic, degrees_of_freedom, p_value_two_sided).
    p-value via a t-distribution approximation (no scipy).
    """
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None, None, None
    ma, mb = mean(a), mean(b)
    va, vb = sample_var(a), sample_var(b)
    if va == 0 and vb == 0:
        return None, None, None
    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return None, None, None
    t = (ma - mb) / se
    # Welch–Satterthwaite degrees of freedom
    num = (va / na + vb / nb) ** 2
    den = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    df = num / den if den > 0 else 1.0
    p = _t_sf_two_sided(abs(t), df)
    return t, df, p


def _t_sf_two_sided(t, df):
    """
    Two-sided p-value for Student's t via the regularized incomplete beta
    function. Pure-Python, adequate for reporting.
    """
    x = df / (df + t * t)
    p = _betai(df / 2.0, 0.5, x)  # this is P(|T| > t) two-sided
    return max(0.0, min(1.0, p))


def _betai(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x)) / a
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x)
    else:
        return 1.0 - math.exp(
            lbeta + b * math.log(1.0 - x) + a * math.log(x)
        ) / b * _betacf(b, a, 1.0 - x)


def _betacf(a, b, x, itmax=200, eps=3e-12):
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def cohens_d(a, b):
    """Cohen's d with pooled standard deviation."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    va, vb = sample_var(a), sample_var(b)
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if pooled == 0:
        return None
    return (mean(a) - mean(b)) / pooled


def ci95_diff(a, b):
    """Rough 95% CI on the mean difference (a - b), normal approx."""
    na, nb = len(a), len(b)
    va, vb = sample_var(a), sample_var(b)
    se = math.sqrt(va / na + vb / nb)
    diff = mean(a) - mean(b)
    return diff - 1.96 * se, diff + 1.96 * se


def interpret_d(d):
    if d is None:
        return "n/a"
    ad = abs(d)
    if ad < 0.2:
        return "negligible"
    if ad < 0.5:
        return "small"
    if ad < 0.8:
        return "medium"
    return "large"


# ── Main ─────────────────────────────────────────────────────────────────────

# Metrics where LOWER is better (sign of "advantage" flips)
LOWER_IS_BETTER = {"false_alarm_%", "flicker_mean"}
# Lead-time metrics are unreliable at long horizons (window eats pre-fall phase)
SKIP_AT_LONG_T = {"lead_conf_ms", "lead_early_ms"}
LONG_T = {"T90", "T120"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_dir", default="results/metrics")
    ap.add_argument("--reference", default="mamba",
                    help="Model to compare the others against (default: mamba)")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.metrics_dir) / "*results*.json")))
    if not files:
        print(f"No result JSON files found in {args.metrics_dir}")
        return

    # data[(model, T)][metric] = [values across seeds]
    data = defaultdict(lambda: defaultdict(list))
    for f in files:
        model, T, seed, novel = parse_name(f)
        if novel:
            continue  # skip ablation runs here
        try:
            with open(f) as fh:
                d = json.load(fh)
        except Exception as e:
            print(f"  skip {f}: {e}")
            continue
        m = extract_metrics(d)
        for k, v in m.items():
            if v is not None:
                data[(model, T)][k].append(v)

    models = sorted({m for (m, T) in data.keys()})
    horizons = sorted({T for (m, T) in data.keys()},
                      key=lambda s: int(s[1:]))
    ref = args.reference
    others = [m for m in models if m != ref]

    metric_cols = ["detection_%", "false_alarm_%", "separation",
                   "monotonicity", "flicker_mean",
                   "lead_early_ms", "lead_conf_ms"]

    print()
    print("=" * 96)
    print(f"  SIGNIFICANCE TESTS  —  reference model: {ref}")
    print("=" * 96)
    print("  n=3 seeds → low power. Read Cohen's d (effect size) alongside p.")
    print("  d: <0.2 negligible | 0.2-0.5 small | 0.5-0.8 medium | >0.8 large")
    print("=" * 96)

    csv_rows = [["T", "metric", "ref", "other",
                 "ref_mean", "other_mean", "diff",
                 "t", "df", "p_value", "cohens_d", "effect",
                 "favors", "significant_0.05"]]

    for T in horizons:
        print(f"\n──────────────── Horizon {T} ────────────────")
        for metric in metric_cols:
            if metric in SKIP_AT_LONG_T and T in LONG_T:
                continue
            ref_vals = data.get((ref, T), {}).get(metric, [])
            if len(ref_vals) < 2:
                continue
            for other in others:
                oth_vals = data.get((other, T), {}).get(metric, [])
                if len(oth_vals) < 2:
                    continue

                t, df, p = welch_t_test(ref_vals, oth_vals)
                d = cohens_d(ref_vals, oth_vals)
                lo, hi = ci95_diff(ref_vals, oth_vals)
                rm, om = mean(ref_vals), mean(oth_vals)
                diff = rm - om

                # Which model is favored (accounting for lower-is-better)
                if metric in LOWER_IS_BETTER:
                    favors = ref if rm < om else other
                else:
                    favors = ref if rm > om else other

                sig = (p is not None and p < 0.05)
                pstr = f"{p:.3f}" if p is not None else "n/a"
                dstr = f"{d:+.2f}" if d is not None else "n/a"
                tstr = f"{t:+.2f}" if t is not None else "n/a"

                print(f"  {metric:14s} {ref} vs {other:12s} "
                      f"{rm:7.3f} vs {om:7.3f} "
                      f"| d={dstr} ({interpret_d(d):10s}) "
                      f"| p={pstr} {'*' if sig else ' '} "
                      f"| favors {favors}")

                csv_rows.append([T, metric, ref, other,
                                 f"{rm:.4f}", f"{om:.4f}", f"{diff:.4f}",
                                 tstr, f"{df:.1f}" if df else "n/a", pstr,
                                 dstr, interpret_d(d), favors,
                                 "yes" if sig else "no"])

    print("\n" + "=" * 96)
    print("  Reading guide:")
    print("  * = p < 0.05 (rare at n=3). Absence of * ≠ 'models are equal',")
    print("    it means 3 seeds cannot prove the difference. Trust the effect size.")
    print("  'favors' already accounts for lower-is-better metrics (FA, flicker).")
    print("=" * 96)

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as fh:
            csv.writer(fh).writerows(csv_rows)
        print(f"\nCSV written to {args.csv}")


if __name__ == "__main__":
    main()
