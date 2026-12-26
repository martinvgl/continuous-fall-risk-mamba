"""
preprocessing/extract_keypoints.py
------------------------------------
Unified keypoint extraction for all OmniFall-Staged datasets.

Handles THREE input types:
    - Video files (.avi, .mp4) via cv2.VideoCapture
    - Image sequences (folders of PNG) via sorted imread
    - ZIP archives containing images (UP-Fall, EDF, OCCU)
      → reads PNGs directly from ZIP in memory, zero extra disk space

Output: data/processed/{dataset}/keypoints/{video_id}_kpts.npy
        Shape: (n_frames, 13, 2)

Usage:
    python preprocessing/extract_keypoints.py --dataset UP-Fall
    python preprocessing/extract_keypoints.py --dataset Le2i
    python preprocessing/extract_keypoints.py --dataset URFD
    python preprocessing/extract_keypoints.py --dataset UP-Fall --max_videos 3
"""

import argparse
import zipfile
import yaml
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

CONFIG_PATH = Path("configs/datasets.yaml")
YOLO_MODEL = "yolo26n-pose.pt"


# ── Frame readers ─────────────────────────────────────────────────────────────

def read_frames_video(video_path, crop="none"):
    """Read all frames from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if crop == "sbs_right":
            h, w = frame.shape[:2]
            if w > 1.5 * h:
                frame = frame[:, w // 2:]

        frames.append(frame)

    cap.release()
    return frames


def read_frames_images(image_dir, extensions):
    """Read all frames from a directory of images, sorted by name."""
    image_dir = Path(image_dir)
    files = []
    for ext in extensions:
        files.extend(image_dir.glob(f"*{ext}"))

    if not files:
        return []

    files = sorted(files, key=lambda f: f.name)
    frames = []
    for f in files:
        frame = cv2.imread(str(f))
        if frame is not None:
            frames.append(frame)

    return frames


def read_frames_zip(zip_path, extensions):
    """Read all frames from a ZIP archive in memory. Zero disk space."""
    frames = []

    with zipfile.ZipFile(str(zip_path), 'r') as zf:
        # Filter image files by extension
        image_names = [
            n for n in zf.namelist()
            if any(n.lower().endswith(ext) for ext in extensions)
        ]

        # Sort alphabetically (works for ISO timestamps and numbered files)
        image_names = sorted(image_names)

        for name in image_names:
            # Read image bytes from ZIP
            img_bytes = zf.read(name)
            # Decode to numpy array
            img_array = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if frame is not None:
                frames.append(frame)

    return frames


# ── Discovery ────────────────────────────────────────────────────────────────

def discover_all(raw_dir, input_type, extensions, zip_filter=None):
    """
    Recursively find all videos, image directories, or ZIP archives.

    For videos: finds all files matching extensions.
    For image_sequences: finds ZIP files AND/OR directories with images.
        ZIP files are preferred (no unzipping needed).
        zip_filter: if set, only include ZIPs containing this string (e.g. "Camera1")

    Returns list of {"path": Path, "video_id": str, "type": str}
    """
    raw_dir = Path(raw_dir)
    results = []

    if input_type == "video":
        all_files = []
        for ext in extensions:
            all_files.extend(raw_dir.rglob(f"*{ext}"))

        for f in sorted(all_files):
            rel = f.relative_to(raw_dir)
            video_id = str(rel.with_suffix("")).replace("/", "_").replace("\\", "_")
            results.append({"path": f, "video_id": video_id, "type": "video"})

    elif input_type == "image_sequence":
        # First: look for ZIP files (preferred, no disk space needed)
        zip_files = sorted(raw_dir.rglob("*.zip"))

        if zip_filter:
            zip_files = [z for z in zip_files if zip_filter in z.name]

        if zip_files:
            for z in zip_files:
                rel = z.relative_to(raw_dir)
                video_id = str(rel.with_suffix("")).replace("/", "_").replace("\\", "_")
                results.append({"path": z, "video_id": video_id, "type": "zip"})
        else:
            # Fallback: look for directories containing images
            dirs_with_images = set()
            for ext in extensions:
                for f in raw_dir.rglob(f"*{ext}"):
                    dirs_with_images.add(f.parent)

            # Keep only leaf directories
            leaf_dirs = set()
            for d in dirs_with_images:
                is_leaf = True
                for other in dirs_with_images:
                    if other != d and str(other).startswith(str(d) + "/"):
                        is_leaf = False
                        break
                if is_leaf:
                    leaf_dirs.add(d)

            for d in sorted(leaf_dirs):
                rel = d.relative_to(raw_dir)
                video_id = str(rel).replace("/", "_").replace("\\", "_")
                results.append({"path": d, "video_id": video_id, "type": "image_sequence"})

    return results


# ── YOLO extraction ──────────────────────────────────────────────────────────

def extract_keypoints(model, frames, keep_idxs):
    """Run YOLO on frames, return (n_frames, n_joints, 2)."""
    all_kpts = []

    for frame in frames:
        results = model(frame, verbose=False)[0]

        if results.keypoints is None or len(results.keypoints) == 0:
            all_kpts.append(np.full((17, 2), np.nan, dtype=np.float32))
        else:
            kpts = results.keypoints.xy[0].cpu().numpy().astype(np.float32)
            all_kpts.append(kpts)

    if not all_kpts:
        return None

    arr = np.stack(all_kpts, axis=0)   # (T, 17, 2)
    arr = arr[:, keep_idxs, :]          # (T, 13, 2)
    return arr


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset name (key in datasets.yaml)")
    parser.add_argument("--config", type=str, default=str(CONFIG_PATH))
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max_videos", type=int, default=None,
                        help="Limit number of videos (for testing)")
    args = parser.parse_args()

    # Load config
    with open(args.config, encoding="utf-8") as f:
        full_config = yaml.safe_load(f)

    if args.dataset not in full_config["datasets"]:
        available = list(full_config["datasets"].keys())
        print(f"ERROR: '{args.dataset}' not found. Available: {available}")
        return

    cfg = full_config["datasets"][args.dataset]
    keep_idxs = full_config["keep_indices"]
    crop = cfg.get("crop", "none")
    input_type = cfg["input_type"]
    extensions = cfg["extensions"]
    zip_filter = cfg.get("zip_filter", None)

    out_dir = Path(args.output_dir) if args.output_dir else \
              Path(f"data/processed/{args.dataset}/keypoints")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover
    print(f"\nDiscovering {input_type}s in {cfg['raw_dir']}...")
    videos = discover_all(cfg["raw_dir"], input_type, extensions, zip_filter)

    if not videos:
        print(f"  ERROR: nothing found in {cfg['raw_dir']}")
        print(f"  Looked for: {extensions}")
        return

    if args.max_videos:
        videos = videos[:args.max_videos]

    # Count types found
    n_zip = sum(1 for v in videos if v["type"] == "zip")
    n_vid = sum(1 for v in videos if v["type"] == "video")
    n_img = sum(1 for v in videos if v["type"] == "image_sequence")
    print(f"  Found {len(videos)} sources ({n_vid} video, {n_img} image_dir, {n_zip} zip)")

    # Load YOLO
    print(f"\nLoading {YOLO_MODEL}...")
    model = YOLO(YOLO_MODEL)

    # Extract
    print(f"\n{'='*60}")
    print(f"{args.dataset} — extracting keypoints")
    print(f"  Output: {out_dir}")
    print(f"  Crop:   {crop}")
    print(f"  FPS:    {cfg['native_fps']} (native)")
    print(f"{'='*60}\n")

    n_ok, n_fail = 0, 0

    for i, v in enumerate(videos):
        video_id = v["video_id"]
        video_type = v["type"]

        # Skip if already extracted
        safe_name = video_id.replace("/", "_").replace("\\", "_")
        out_path = out_dir / f"{safe_name}_kpts.npy"
        if out_path.exists():
            print(f"  [{i+1}/{len(videos)}] {video_id}... SKIP (exists)")
            n_ok += 1
            continue

        print(f"  [{i+1}/{len(videos)}] {video_id}...", end=" ", flush=True)

        # Read frames based on type
        if video_type == "video":
            frames = read_frames_video(v["path"], crop=crop)
        elif video_type == "image_sequence":
            frames = read_frames_images(v["path"], extensions)
        elif video_type == "zip":
            frames = read_frames_zip(v["path"], extensions)
        else:
            print(f"SKIP (unknown type)")
            n_fail += 1
            continue

        if not frames:
            print("WARNING: no frames")
            n_fail += 1
            continue

        # Extract keypoints
        kpts = extract_keypoints(model, frames, keep_idxs)

        if kpts is None:
            print("WARNING: extraction failed")
            n_fail += 1
            continue

        nan_frames = np.isnan(kpts[:, 0, 0]).sum()
        pct = nan_frames / kpts.shape[0] * 100

        np.save(out_path, kpts)
        print(f"{kpts.shape[0]} frames, {nan_frames} NaN ({pct:.1f}%)")
        n_ok += 1

    print(f"\n{'='*60}")
    print(f"Done — {args.dataset}")
    print(f"  Success: {n_ok}/{len(videos)}")
    print(f"  Failed:  {n_fail}/{len(videos)}")
    print(f"  Output:  {out_dir}")
    print(f"{'='*60}")
    print(f"\nNext: python preprocessing/clean_keypoints.py --dataset {args.dataset}")


if __name__ == "__main__":
    main()