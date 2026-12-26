#!/usr/bin/env python3
"""
evaluation/check_window_gaps.py
-------------------------------
Vérifie si la cible time-to-onset de RESTCON (evaluation/time_to_onset_diagnostic.py)
est comptée en frames ou en fenêtres.

Le diagnostic reconstruit la chronologie d'une vidéo à partir des fenêtres
stride-1 et calcule « ahead = onset_local - j » en indices de fenêtres. Or
make_windows.py saute les fenêtres contenant des NaN : quand une fenêtre est
sautée entre j et l'onset, l'écart en fenêtres est plus petit que l'écart réel
en frames.

Ce script reconstruit la frame de fin exacte de chaque fenêtre conservée
(make_windows parcourt les fins dans l'ordre et saute les fenêtres NaN), puis
compare, pour chaque fenêtre éligible, l'écart en fenêtres et l'écart en frames.

À placer dans evaluation/ du dépôt fall-risk-mamba. Lecture seule.
Usage :
    python evaluation/check_window_gaps.py --windows data/processed/omnifall/windows_T30 --T 30
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.make_windows import (DATASET_FOLDER, PROCESSED_ROOT,  # noqa: E402
                                        build_cauca_index, omnifall_to_stem)

STABLE = 0  # labels décalés en {0,1,2} comme dans le diagnostic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True, type=Path)
    ap.add_argument("--T", type=int, default=30)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_ahead", type=int, default=30)
    a = ap.parse_args()

    y_seq = np.load(a.windows / f"y_seq_{a.split}.npy") + 1
    vids = np.load(a.windows / f"video_ids_{a.split}.npy")
    names = json.load(open(a.windows / f"video_names_{a.split}.json"))
    cauca = build_cauca_index("CAUCA")

    n_vid_fall, n_vid_gap, n_vid_mismatch = 0, 0, 0
    tot_elig, tot_diff, diffs = 0, 0, []
    unresolved = 0
    for vid in np.unique(vids):
        dataset, path = names[vid].split("/", 1)
        stem = omnifall_to_stem(path, dataset, cauca)
        kf = PROCESSED_ROOT / DATASET_FOLDER.get(dataset, "?") / "keypoints_30fps" / f"{stem}_kpts.npy"
        if stem is None or not kf.exists():
            unresolved += 1
            continue
        kpts = np.load(kf)
        F = kpts.shape[0]
        nan_frame = np.isnan(kpts).reshape(F, -1).any(axis=1)
        # fin de fenêtre e conservée ssi aucune frame NaN dans [e-T+1, e]
        c = np.concatenate([[0], np.cumsum(nan_frame)])
        ends = [e for e in range(a.T - 1, F) if c[e + 1] - c[e + 1 - a.T] == 0]
        idx = np.where(vids == vid)[0]
        if len(ends) != len(idx):
            unresolved += 1
            continue
        ends = np.array(ends)
        last = y_seq[idx, -1]
        ns = np.where(last > STABLE)[0]
        if len(ns) == 0:
            continue
        n_vid_fall += 1
        onset_local = ns[0]
        onset_frame = ends[onset_local]
        skipped_before = (onset_frame - (a.T - 1) + 1) - (onset_local + 1)
        if skipped_before > 0:
            n_vid_gap += 1
        mism = False
        for j in range(onset_local):
            if last[j] != STABLE:
                continue
            ahead_win = onset_local - j
            if ahead_win > a.max_ahead:
                continue
            ahead_frames = onset_frame - ends[j]
            tot_elig += 1
            if ahead_frames != ahead_win:
                tot_diff += 1
                diffs.append(ahead_frames - ahead_win)
                mism = True
        n_vid_mismatch += mism

    print("=" * 66)
    print("  CIBLE TIME-TO-ONSET : ÉCART EN FENÊTRES vs ÉCART EN FRAMES")
    print("=" * 66)
    print(f"  vidéos non résolues (fichier introuvable / nombre de fenêtres incohérent) : {unresolved}")
    print(f"  vidéos avec chute                         : {n_vid_fall}")
    print(f"  … avec des fenêtres sautées avant l'onset  : {n_vid_gap}")
    print(f"  … avec au moins une cible mal comptée      : {n_vid_mismatch}")
    print(f"  fenêtres éligibles                         : {tot_elig}")
    print(f"  … dont cible différente en frames          : {tot_diff} "
          f"({100*tot_diff/max(tot_elig,1):.1f} %)")
    if diffs:
        d = np.array(diffs)
        print(f"  écart (frames − fenêtres) : médiane {np.median(d):.0f}, max {d.max():.0f}")
    print("=" * 66)
    print("  0 % : la cible RESTCON est exacte, rien à corriger.")
    print("  > 0 : la cible était partiellement faussée ; à corriger avant de")
    print("        comparer quoi que ce soit au R2 = -1,48 du papier.")


if __name__ == "__main__":
    main()
