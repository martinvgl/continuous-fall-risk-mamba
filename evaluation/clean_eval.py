#!/usr/bin/env python3
"""
evaluation/clean_eval.py (11/11/2026) — chapitre 2 du mémoire (RESTCON) recalculé sans les vidéos de test
qui sont aussi des vidéos d'entraînement.

Les fichiers de découpage d'OmniFall mettent les sujets 15 et 16 d'UP-Fall à la fois en entraînement et en
test (mémoire, section 2.6.3). Ce script relit les sorties déjà calculées par evaluate.py
(results/metrics/<modèle>_seed<g>_T<T>_risk.npy), retire les fenêtres de ces vidéos, et recalcule avec les
MÊMES fonctions que le chapitre :
  - signal brut (evaluation/metrics.py, compute_all_strategy2_metrics, seuil 0,65) : détection, fausses
    alarmes en phase stable, avance médiane (jusqu'au label « fallen ») ;
  - après la couche de décision (evaluation/decision_layer.py, evaluate_decision : EMA 0,3, 0,65 / 0,35,
    anti-rebond 3) : changements d'état par vidéo, avance médiane, détection.
Pas d'inférence, pas de GPU, pas d'entraînement.

Contrôle : sur le test complet, les chiffres doivent redonner les JSON d'evaluate.py (<préfixe>_results.json).

Usage (depuis fall-risk-mamba, venv activé) :
    python3 evaluation/clean_eval.py 2>&1 | tee results/clean_eval.txt
    python3 evaluation/clean_eval.py --T T30,T60 --csv results/clean_eval.csv
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from evaluation.metrics import compute_all_strategy2_metrics, reconstruct_video_signals  # noqa: E402
from evaluation.decision_layer import evaluate_decision  # noqa: E402
from evaluation.significance_tests import welch_t_test  # noqa: E402

SUBJ = re.compile(r"[Ss]ubject[_\s-]?(\d+)")


def windows_dir(root, T):
    for d in (Path(root) / f"windows_{T}", Path(root) / "windows"):
        if (d / "video_ids_test.npy").exists():
            return d
    raise SystemExit(f"[!] pas de dossier de fenêtres pour {T} dans {root}")


def load_windows(root, T):
    d = windows_dir(root, T)
    w = dict(dir=d,
             y=np.load(d / "y_test.npy"),
             y_seq=np.load(d / "y_seq_test.npy") + 1,          # comme evaluate.py : {-1,0,1} → {0,1,2}
             vids=np.load(d / "video_ids_test.npy"),
             ds=np.load(d / "dataset_ids_test.npy", allow_pickle=True).astype(str),
             names=json.load(open(d / "video_names_test.json")))
    return w


def contaminated_mask(w, subjects):
    """True pour les fenêtres des vidéos UP-Fall des sujets donnés."""
    bad_vids, unparsed = set(), []
    for vid, name in enumerate(w["names"]):
        if not name.lower().startswith("up_fall"):
            continue
        m = SUBJ.search(name)
        if m is None:
            unparsed.append(name)
            continue
        if int(m.group(1)) in subjects:
            bad_vids.add(vid)
    if unparsed:
        raise SystemExit(f"[!] {len(unparsed)} noms UP-Fall sans numéro de sujet, ex. {unparsed[:3]} : arrêt")
    return np.isin(w["vids"], list(bad_vids)), bad_vids


def metrics(risk, w, keep, args):
    r, y, ys, v = risk[keep], w["y"][keep], w["y_seq"][keep], w["vids"][keep]
    m = compute_all_strategy2_metrics(r, y, y_seq=ys, video_ids=v, threshold=0.65, hyst=(0.65, 0.35), fps=30)
    dl = evaluate_decision(reconstruct_video_signals(r, ys, v), high=0.65, low=0.35,
                           debounce=args.debounce, alpha=args.alpha, fps=30)
    return {"detection": m["video_lead_time"]["detection_rate"],
            "false_alarm": m["video_false_alarm"]["false_alarm_rate"],
            "lead_raw_ms": m["video_lead_time"]["median_lead_time_ms"],
            "n_fall_videos": m["video_lead_time"]["n_total"],
            "n_stable_videos": m["video_false_alarm"]["n_videos_with_stable"],
            "switches_dl": dl["mean_switches"],
            "lead_dl_ms": dl["median_lead_ms"],
            "detection_dl": dl["detection_rate"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_dir", default="results/metrics")
    ap.add_argument("--windows_root", default="data/processed/omnifall")
    ap.add_argument("--T", default="T30,T60,T90,T120")
    ap.add_argument("--models", default="mamba,lstm,transformer")
    ap.add_argument("--exclude_subjects", default="15,16", help="sujets UP-Fall retirés du test")
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--debounce", type=int, default=3)
    ap.add_argument("--csv", default="results/clean_eval.csv")
    args = ap.parse_args()
    subjects = {int(s) for s in args.exclude_subjects.split(",")}
    KEYS = ["detection", "false_alarm", "lead_raw_ms", "switches_dl", "lead_dl_ms", "detection_dl"]

    rows, agg = [], defaultdict(lambda: defaultdict(list))
    for T in args.T.split(","):
        w = load_windows(args.windows_root, T)
        bad, bad_vids = contaminated_mask(w, subjects)
        keep_all = np.ones(len(w["vids"]), bool)
        print(f"\n=== {T} ({w['dir']}) : {len(w['names'])} vidéos de test ; retirées (UP-Fall sujets "
              f"{sorted(subjects)}) : {len(bad_vids)} vidéos, {int(bad.sum())} fenêtres "
              f"({100 * bad.mean():.1f} % des fenêtres)")
        for model in args.models.split(","):
            files = sorted(f for f in Path(args.metrics_dir).glob(f"{model}_seed*_{T}_risk.npy")
                           if "novelocity" not in f.name)
            if not files:
                print(f"   [!] aucun {model}_seed*_{T}_risk.npy dans {args.metrics_dir}")
                continue
            for f in files:
                seed = int(re.search(r"seed(\d+)", f.name).group(1))
                risk = np.load(f)
                if len(risk) != len(w["vids"]):
                    raise SystemExit(f"[!] {f.name} : {len(risk)} fenêtres, {len(w['vids'])} attendues ({w['dir']})")
                full, clean = metrics(risk, w, keep_all, args), metrics(risk, w, ~bad, args)
                # contrôle contre le JSON d'evaluate.py
                js = f.with_name(f.name.replace("_risk.npy", "_results.json"))
                ctrl = ""
                if js.exists():
                    J = json.load(open(js))
                    d1 = abs(J["video_lead_time"]["detection_rate"] - full["detection"])
                    d2 = abs(J["video_false_alarm"]["false_alarm_rate"] - full["false_alarm"])
                    ctrl = "contrôle OK" if max(d1, d2) < 1e-9 else f"[!] ÉCART avec le JSON ({d1:.4f}, {d2:.4f})"
                print(f"   {model:11s} g{seed:<5d} complet : dét {100*full['detection']:5.1f} % | FA {100*full['false_alarm']:5.1f} % | "
                      f"avance {full['lead_raw_ms']:6.0f} ms  ||  propre : dét {100*clean['detection']:5.1f} % | "
                      f"FA {100*clean['false_alarm']:5.1f} % | avance {clean['lead_raw_ms']:6.0f} ms | "
                      f"après décision {clean['switches_dl']:.2f} chgts, "
                      f"{'—' if clean['lead_dl_ms'] is None else format(clean['lead_dl_ms'], '.0f')} ms   {ctrl}")
                for part, mm in (("complet", full), ("propre", clean)):
                    rows.append(dict(T=T, model=model, seed=seed, test=part, **mm))
                    for k in KEYS:
                        if mm[k] is not None:
                            agg[(T, part, model)][k].append(mm[k])

    print("\n=== Moyenne ± écart-type sur les graines, et test de Welch contre Mamba (test propre) ===")
    for T in args.T.split(","):
        for part in ("complet", "propre"):
            print(f"\n   {T}, test {part} :")
            for model in args.models.split(","):
                a = agg[(T, part, model)]
                if not a:
                    continue
                s = " | ".join(f"{k} {np.mean(a[k]) * (100 if k in ('detection', 'false_alarm', 'detection_dl') else 1):.2f}"
                               f" ± {np.std(a[k], ddof=1) * (100 if k in ('detection', 'false_alarm', 'detection_dl') else 1):.2f}"
                               for k in KEYS if len(a[k]) > 1)
                print(f"      {model:11s} (n = {len(a['detection'])}) {s}")
            if part == "propre":
                for model in args.models.split(",")[1:]:
                    for k in ("detection", "false_alarm", "lead_raw_ms"):
                        m_, b_ = agg[(T, part, "mamba")][k], agg[(T, part, model)][k]
                        t, df, p = welch_t_test(m_, b_)
                        if p is not None:
                            print(f"      Welch mamba − {model:11s} {k:12s} : écart {np.mean(m_) - np.mean(b_):+.4f}, p = {p:.3f}")

    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\n[i] {len(rows)} lignes : {args.csv}")


if __name__ == "__main__":
    main()
