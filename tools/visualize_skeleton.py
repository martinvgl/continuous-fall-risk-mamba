"""
visualize_skeleton.py
---------------------
Overlays skeleton keypoints on URFD RGB video frames.
Shows original, cleaned, and normalized keypoints side by side.

Usage : edit VIDEO_NUMBER and run.
"""

import cv2
import numpy as np
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

VIDEO_NUMBER = "01"  # change this to visualize a different sequence

VIDEO_PATH  = Path(f"data/raw/URFD/videos/fall-{VIDEO_NUMBER}-cam0.mp4")
KPTS_RAW    = Path(f"data/raw/URFD/keypoints/fall-{VIDEO_NUMBER}-cam0_kpts.npy")
KPTS_CLEAN  = Path(f"data/processed/URFD/keypoints_clean/fall-{VIDEO_NUMBER}-cam0_kpts.npy")
KPTS_NORM   = Path(f"data/processed/URFD/keypoints_norm/fall-{VIDEO_NUMBER}-cam0_kpts.npy")

# Internal 0-based indices for 13 keypoints
# 0:Nose 1:LShoulder 2:RShoulder 3:LElbow 4:RElbow
# 5:LWrist 6:RWrist 7:LHip 8:RHip 9:LKnee 10:RKnee 11:LAnkle 12:RAnkle

SKELETON_EDGES = [
    (1, 0), (2, 0),   # shoulders → nose
    (1, 3), (3, 5),   # left arm
    (2, 4), (4, 6),   # right arm
    (1, 2),           # shoulders
    (1, 7), (2, 8),   # shoulders → hips
    (7, 8),           # hips
    (7, 9), (9, 11),  # left leg
    (8, 10), (10, 12) # right leg
]

# ── Functions ─────────────────────────────────────────────────────────────────

def draw_skeleton(frame: np.ndarray, kpts: np.ndarray, color=(0, 255, 0)) -> np.ndarray:
    """
    Draw keypoints and skeleton edges on a frame.
    kpts : (13, 2) — one frame of keypoints
    """
    out = frame.copy()

    # Draw edges
    for (i, j) in SKELETON_EDGES:
        x1, y1 = kpts[i]
        x2, y2 = kpts[j]
        if not (np.isnan(x1) or np.isnan(y1) or np.isnan(x2) or np.isnan(y2)):
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

    # Draw joints
    for (x, y) in kpts:
        if not (np.isnan(x) or np.isnan(y)):
            cv2.circle(out, (int(x), int(y)), 4, color, -1)

    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load keypoints
    kpts_raw   = np.load(KPTS_RAW)   if KPTS_RAW.exists()   else None
    kpts_clean = np.load(KPTS_CLEAN) if KPTS_CLEAN.exists() else None

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"Cannot open video: {VIDEO_PATH}")
        return

    frame_idx = 0
    print("Press ESC to quit, SPACE to pause.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # URFD videos are RGB+depth side-by-side — keep right half
        h, w = frame.shape[:2]
        rgb = frame[:, w // 2:].copy()

        # Draw raw keypoints (green)
        if kpts_raw is not None and frame_idx < len(kpts_raw):
            rgb = draw_skeleton(rgb, kpts_raw[frame_idx], color=(0, 255, 0))

        # Draw clean keypoints (blue)
        if kpts_clean is not None and frame_idx < len(kpts_clean):
            rgb = draw_skeleton(rgb, kpts_clean[frame_idx], color=(255, 100, 0))

        # Frame info
        cv2.putText(rgb, f"Frame {frame_idx + 1}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(rgb, "Green=raw  Blue=clean", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow(f"Skeleton — fall-{VIDEO_NUMBER}", rgb)

        key = cv2.waitKey(30)
        if key == 27:    # ESC
            break
        if key == 32:    # SPACE — pause
            cv2.waitKey(0)

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Displayed {frame_idx} frames.")


if __name__ == "__main__":
    main()