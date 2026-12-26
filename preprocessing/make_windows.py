"""
preprocessing/make_windows.py
------------------------------
Multi-dataset sliding-window generator for the OmniFall-Staged benchmark.

Uses official OmniFall annotations + cross-subject (CS) splits from HuggingFace.
Maps OmniFall's 10-class taxonomy onto the continuous-risk semantics:

    OmniFall  1|fall    (act of falling)   -> transient  (0)
    OmniFall  2|fallen  (on the ground)    -> fall       (1)
    everything else (0,3,4,5,6,7,8,9)      -> stable     (-1)

Per-frame labels are built from the dense temporal segments (start/end in
seconds, converted to frames at 30 fps), then sliced into T=30 windows.

Datasets covered (7): caucafall, edf, gmdcsa24, le2i, mcfd, occu, up_fall.
CMDFall excluded (no access). UP-Fall restricted to Camera1 (single view).

Output (per split train/val/test):
    data/processed/omnifall/windows/
      X_{split}.npy          (N, 30, 13, 2)  float32
      y_{split}.npy          (N,)            int8   {-1,0,1}
      y_seq_{split}.npy      (N, 30)         int8   {-1,0,1}
      video_ids_{split}.npy  (N,)            int32
      video_names_{split}.json
      dataset_ids_{split}.npy (N,)           object/str  (for per-dataset eval)

Usage:
    python preprocessing/make_windows.py
    python preprocessing/make_windows.py --config of-sta-cs --max_nan 0.6
    python preprocessing/make_windows.py --split_only test   # debug one split
"""

import argparse
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

# ── Config ────────────────────────────────────────────────────────────────────

FPS = 30
T = 30          # default window length (frames @ 30 fps); override with --T
STRIDE = 1      # default sliding stride; override with --stride

PROCESSED_ROOT = Path("data/processed")
OUT_DIR = Path("data/processed/omnifall/windows")

# OmniFall dataset name -> local processed folder name
DATASET_FOLDER = {
    "caucafall": "CAUCA",
    "edf": "EDF",
    "GMDCSA24": "GMDCSA",
    "le2i": "Le2i",
    "mcfd": "MCFD",
    "occu": "OCCU",
    "up_fall": "UP-Fall",
    # cmdfall: excluded (no access)
}

# OmniFall class -> continuous-risk label
#   1 fall   -> 0 transient (is falling)
#   2 fallen -> 1 fall      (on ground)
#   else     -> -1 stable
def omnifall_class_to_risk(cls):
    if cls == 1:
        return 0   # transient
    if cls == 2:
        return 1   # fall
    return -1      # stable


# ── Path mapping: OmniFall path -> local keypoint filename stem ───────────────

def build_cauca_index(folder):
    """CAUCA: index local files by their suffix (e.g. 'HopS6')."""
    index = {}
    kdir = PROCESSED_ROOT / folder / "keypoints_30fps"
    for f in kdir.glob("*_kpts.npy"):
        stem = f.name.replace("_kpts.npy", "")
        suffix = stem.split("_")[-1]   # 'Subject_10_Hop_HopS10' -> 'HopS10'
        index[suffix] = stem
    return index


def omnifall_to_stem(path, dataset, cauca_index):
    """
    Convert an OmniFall (path, dataset) into the local keypoint filename stem
    (without the trailing '_kpts.npy').  Returns None if unmappable.
    """
    if dataset in ("edf", "occu", "GMDCSA24"):
        return path.replace("/", "_")

    if dataset == "mcfd":
        return "dataset_" + path.replace("/", "_")

    if dataset == "up_fall":
        # keep only Camera1 (single-view); Camera2 is not downloaded
        if "Camera1" not in path:
            return None
        return path.replace("/", "_")

    if dataset == "caucafall":
        suffix = path.split("/")[-1]          # 'HopS6'
        return cauca_index.get(suffix)        # local stem or None

    if dataset == "le2i":
        scene, video = path.split("/")        # 'Coffee_room_01', 'video_1'
        num = video.split("_")[1]             # '1'
        if scene == "Lecture_room":
            return f"Lecture_room_video ({num})"      # no '_Videos_' for this scene
        return f"{scene}_Videos_video ({num})"

    return None


# ── Label construction ────────────────────────────────────────────────────────

def build_frame_labels(segments, n_frames):
    """
    Build a per-frame label array {-1,0,1} from a list of OmniFall segments.

    segments: list of (start_sec, end_sec, omnifall_class)
    n_frames: number of frames in the local keypoint sequence

    Returns: (n_frames,) int8 array, default -1 (stable).
    """
    labels = np.full(n_frames, -1, dtype=np.int8)

    for start_sec, end_sec, cls in segments:
        risk = omnifall_class_to_risk(cls)
        if risk == -1:
            continue  # stable is already the default; don't overwrite fall/transient
        f0 = int(round(start_sec * FPS))
        f1 = int(round(end_sec * FPS))
        f0 = max(0, min(f0, n_frames))
        f1 = max(0, min(f1, n_frames))
        labels[f0:f1] = risk

    return labels


def build_risk_ramp(labels):
    """
    Build a CONTINUOUS soft risk target from per-frame labels, at the video level.

    Semantics (latent-risk curve for assistive robotics):
        stable    (-1) -> 0.0
        transient ( 0) -> linear ramp 0.0 -> 1.0 across the transient span
        fall      ( 1) -> 1.0  (person on the ground = maximal risk)

    The ramp is built over CONTIGUOUS transient spans at the full-video level,
    so the curve is smooth and continuous (not reset per window).

    labels: (F,) int array in {-1, 0, 1}
    returns: (F,) float32 in [0, 1]
    """
    F = len(labels)
    risk = np.zeros(F, dtype=np.float32)

    # fall -> 1.0
    risk[labels == 1] = 1.0

    # transient -> linear ramp across each contiguous transient span
    t = 0
    while t < F:
        if labels[t] == 0:
            # find the end of this contiguous transient span
            t0 = t
            while t < F and labels[t] == 0:
                t += 1
            t1 = t  # exclusive
            span = t1 - t0
            if span == 1:
                risk[t0] = 1.0  # single-frame transient -> treat as peak
            else:
                # ramp from 0 -> 1 across the span (inclusive of both ends)
                risk[t0:t1] = np.linspace(0.0, 1.0, span, dtype=np.float32)
        else:
            t += 1

    return risk


# ── Windowing ─────────────────────────────────────────────────────────────────

def make_windows(kpts, labels, risk_ramp, max_nan=0.6):
    """
    Slice (F,13,2) keypoints + (F,) labels + (F,) risk_ramp into T=30 windows.

    Skips windows containing NaN in the 30fps keypoints.

    Returns (X, y, y_seq, risk_seq) or (None,)*4 if no valid window.
    """
    F = kpts.shape[0]
    if F < T:
        return None, None, None, None

    X_list, y_list, yseq_list, risk_list = [], [], [], []
    for end in range(T - 1, F, STRIDE):
        start = end - T + 1
        window = kpts[start:end + 1]
        if np.isnan(window).any():
            continue
        label_seq = labels[start:end + 1]
        risk_win = risk_ramp[start:end + 1]
        if len(label_seq) != T:
            continue
        X_list.append(window)
        y_list.append(labels[end])          # last-frame label
        yseq_list.append(label_seq)
        risk_list.append(risk_win)

    if not X_list:
        return None, None, None, None

    return (np.stack(X_list).astype(np.float32),
            np.array(y_list, dtype=np.int8),
            np.stack(yseq_list).astype(np.int8),
            np.stack(risk_list).astype(np.float32))


# ── OmniFall loading ──────────────────────────────────────────────────────────

def load_omnifall(config):
    """Load OmniFall splits and group segments per (dataset, path)."""
    from datasets import load_dataset
    ds = load_dataset("simplexsigil2/omnifall", config)

    grouped = {}  # split -> {(dataset, path): [(start, end, label), ...]}
    for split in ds.keys():
        seg_map = defaultdict(list)
        for row in ds[split]:
            key = (row["dataset"], row["path"])
            seg_map[key].append((row["start"], row["end"], row["label"]))
        grouped[split] = seg_map
    return grouped


# ── Per-split processing ──────────────────────────────────────────────────────

def process_split(split_name, seg_map, cauca_index, max_nan, out_dir):
    all_X, all_y, all_yseq, all_risk, all_vid, all_dsid = [], [], [], [], [], []
    video_names = []
    vid_idx = 0

    stats = defaultdict(lambda: {"videos": 0, "skipped": 0, "windows": 0})

    print(f"\n{'='*64}")
    print(f"SPLIT: {split_name}  —  {len(seg_map)} (dataset, video) groups")
    print(f"{'='*64}")

    for (dataset, path), segments in sorted(seg_map.items()):
        if dataset not in DATASET_FOLDER:
            stats[dataset]["skipped"] += 1
            continue  # cmdfall or unknown

        folder = DATASET_FOLDER[dataset]
        stem = omnifall_to_stem(path, dataset, cauca_index)
        if stem is None:
            stats[dataset]["skipped"] += 1
            continue  # e.g. up_fall Camera2

        kpts_file = PROCESSED_ROOT / folder / "keypoints_30fps" / f"{stem}_kpts.npy"
        if not kpts_file.exists():
            stats[dataset]["skipped"] += 1
            continue

        kpts = np.load(kpts_file)            # (F,13,2), already normalized + 30fps
        n_frames = kpts.shape[0]

        # NaN-based video rejection (use 30fps file; raw already interpolated upstream)
        nan_frac = np.isnan(kpts[:, 0, 0]).mean()
        if nan_frac > max_nan:
            stats[dataset]["skipped"] += 1
            continue

        labels = build_frame_labels(segments, n_frames)
        risk_ramp = build_risk_ramp(labels)        # continuous soft target (video-level)
        X, y, yseq, risk_seq = make_windows(kpts, labels, risk_ramp, max_nan=max_nan)
        if X is None:
            stats[dataset]["skipped"] += 1
            continue

        all_X.append(X)
        all_y.append(y)
        all_yseq.append(yseq)
        all_risk.append(risk_seq)
        all_vid.append(np.full(X.shape[0], vid_idx, dtype=np.int32))
        all_dsid.append(np.array([dataset] * X.shape[0], dtype=object))
        video_names.append(f"{dataset}/{path}")
        vid_idx += 1

        stats[dataset]["videos"] += 1
        stats[dataset]["windows"] += X.shape[0]

    if not all_X:
        print("  No windows generated for this split!")
        return

    X = np.concatenate(all_X)
    y = np.concatenate(all_y)
    yseq = np.concatenate(all_yseq)
    risk_seq = np.concatenate(all_risk)
    vid = np.concatenate(all_vid)
    dsid = np.concatenate(all_dsid)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"X_{split_name}.npy", X)
    np.save(out_dir / f"y_{split_name}.npy", y)
    np.save(out_dir / f"y_seq_{split_name}.npy", yseq)
    np.save(out_dir / f"risk_seq_{split_name}.npy", risk_seq)
    np.save(out_dir / f"video_ids_{split_name}.npy", vid)
    np.save(out_dir / f"dataset_ids_{split_name}.npy", dsid)
    with open(out_dir / f"video_names_{split_name}.json", "w") as f:
        json.dump(video_names, f, indent=2)

    # Report
    n_s = int((y == -1).sum())
    n_t = int((y == 0).sum())
    n_f = int((y == 1).sum())
    print(f"\n  Saved X={X.shape}  y={y.shape}  risk_seq={risk_seq.shape}")
    print(f"  Window labels: stable={n_s}  transient={n_t}  fall={n_f}")
    print(f"  Risk target range: [{risk_seq.min():.2f}, {risk_seq.max():.2f}]  mean={risk_seq.mean():.3f}")
    print(f"  Videos kept: {vid_idx}")
    print(f"\n  Per-dataset:")
    for d in sorted(stats):
        s = stats[d]
        print(f"    {d:12s} videos={s['videos']:4d}  windows={s['windows']:7d}  skipped={s['skipped']:4d}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="of-sta-cs",
                    help="OmniFall config (of-sta-cs or of-sta-cv)")
    ap.add_argument("--max_nan", type=float, default=0.6,
                    help="Drop a video if >max_nan fraction of frames are NaN")
    ap.add_argument("--split_only", default=None,
                    help="Process only this split (train/validation/test)")
    ap.add_argument("--T", type=int, default=30,
                    help="Window length in frames (e.g. 30, 60, 120)")
    ap.add_argument("--stride", type=int, default=1,
                    help="Sliding window stride")
    ap.add_argument("--out_dir", default=None,
                    help="Output dir (default: data/processed/omnifall/windows_T{T})")
    args = ap.parse_args()

    # Override the module-level window parameters used by make_windows()
    global T, STRIDE
    T = args.T
    STRIDE = args.stride

    # Default output dir follows T so different T live side by side
    if args.out_dir is None:
        out_dir = Path(f"data/processed/omnifall/windows_T{T}")
    else:
        out_dir = Path(args.out_dir)

    print(f"Window length T={T}, stride={STRIDE}")
    print(f"Output dir: {out_dir}")

    print("Loading OmniFall annotations...")
    grouped = load_omnifall(args.config)
    print(f"  Splits: {list(grouped.keys())}")

    cauca_index = build_cauca_index("CAUCA")
    print(f"  CAUCA index: {len(cauca_index)} files")

    splits = [args.split_only] if args.split_only else list(grouped.keys())
    for split in splits:
        if split not in grouped:
            print(f"  WARNING: split '{split}' not found, skipping")
            continue
        process_split(split, grouped[split], cauca_index, args.max_nan, out_dir)

    print(f"\n{'='*64}")
    print(f"Done — windows in {out_dir}")
    print(f"{'='*64}")


if __name__ == "__main__":
    main()