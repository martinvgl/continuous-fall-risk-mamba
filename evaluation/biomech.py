"""
evaluation/biomech.py
---------------------
Compute biomechanical instability proxies from 2D skeleton keypoints, in
BODY-RELATIVE units (no pixel-to-meter conversion needed).

Rationale
---------
Hof's extrapolated center of mass and margin of stability require a metric scale
(g in m/s^2, leg length in meters). Our keypoints are in pixels. Instead of
recovering true meters, we express everything in units of a per-frame BODY SCALE
(the torso height). This is:
  - scale-invariant (robust to camera distance and person size),
  - dimensionally consistent (g, velocity, length all in body units),
  - sufficient for probing and for r(t)-MoS correlation, which test the SHAPE of
    the signal over time, not its absolute clinical value.

The absolute multiplicative constant of the MoS is irrelevant here: probing and
correlation test a RELATIONSHIP (does h(t) / r(t) track the MoS?), so only the
temporal variation of the MoS matters, not its unit.

Joint order (COCO-17 minus the 4 facial points), shape (n_frames, 13, 2):
    0  nose
    1  left_shoulder     2  right_shoulder
    3  left_elbow        4  right_elbow
    5  left_wrist        6  right_wrist
    7  left_hip          8  right_hip
    9  left_knee        10  right_knee
   11  left_ankle       12  right_ankle

Outputs, per frame:
    com          : center of mass (2,)         [body units, image coords]
    com_height   : vertical position of CoM     (higher = more upright)
    v_com        : CoM velocity (2,)            [body units / second]
    xcom         : extrapolated CoM (2,)
    mos          : margin of stability (signed) [body units]
    trunk_angle  : trunk inclination from vertical (radians)

Use compute_biomech_signals(kpts, fps) for one video.
"""

import numpy as np

# ── Joint indices (COCO-13) ──────────────────────────────────────────────────
NOSE = 0
LSHOULDER, RSHOULDER = 1, 2
LHIP, RHIP = 7, 8
LKNEE, RKNEE = 9, 10
LANKLE, RANKLE = 11, 12

GRAVITY = 9.81  # m/s^2 — used with body-unit lengths (see rationale)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _midpoint(kpts, i, j):
    """Midpoint of two joints, per frame. kpts: (T,13,2) -> (T,2)."""
    return 0.5 * (kpts[:, i, :] + kpts[:, j, :])


def _body_scale(kpts):
    """
    Body scale in pixels: torso height (shoulder-center to hip-center).

    IMPORTANT: we use a SINGLE, video-level scale (the median torso height over
    the frames where the person is most upright), NOT a per-frame scale. A
    per-frame scale explodes when the torso is seen foreshortened or collapsed
    (e.g. once the person is on the ground), producing absurd MoS values. A
    person's true body size is constant, so a fixed scale per video is both more
    correct and more robust.

    Returns a scalar (float).
    """
    shoulder_c = _midpoint(kpts, LSHOULDER, RSHOULDER)
    hip_c = _midpoint(kpts, LHIP, RHIP)
    torso = np.linalg.norm(shoulder_c - hip_c, axis=1)  # (T,)
    torso = torso[np.isfinite(torso) & (torso > 0)]
    if len(torso) == 0:
        return 1.0
    # Use a high percentile: the torso appears fullest when the person is upright
    # and facing the camera; foreshortened/collapsed frames give smaller values.
    scale = float(np.percentile(torso, 75))
    return scale if scale > 1e-6 else 1.0


def _com(kpts):
    """
    Center of mass proxy: mean of shoulders and hips (torso centroid).
    Simple, robust, and the same center used in normalize_keypoints.py.
    """
    return (kpts[:, LSHOULDER] + kpts[:, RSHOULDER] +
            kpts[:, LHIP] + kpts[:, RHIP]) / 4.0  # (T,2)


def _leg_length(kpts, scale):
    """
    Effective pendulum length l = ankle-to-hip distance, in body units.
    Uses a single video-level value (median over frames) for stability, since
    leg length is constant for a person. `scale` is a scalar.
    """
    hip_c = _midpoint(kpts, LHIP, RHIP)
    ankle_c = _midpoint(kpts, LANKLE, RANKLE)
    l_pix = np.linalg.norm(hip_c - ankle_c, axis=1)  # (T,)
    l_pix = l_pix[np.isfinite(l_pix) & (l_pix > 0)]
    if len(l_pix) == 0:
        return 1.0
    l_body = float(np.median(l_pix)) / scale
    return l_body if l_body > 1e-6 else 1.0


# ── Main computation ─────────────────────────────────────────────────────────

def compute_video_scale(kpts_video):
    """
    Compute a stable body scale and leg length from the FULL video sequence.
    Call this once per video, then pass the results to compute_biomech_signals
    for each sub-window, so the normalization is not recomputed (and destabilized)
    on short windows that may contain a collapsed torso.

    Args:
        kpts_video : (F, 13, 2) full-video keypoints (or any long, mostly-upright
                     sequence).
    Returns:
        (body_scale_pixels, leg_length_body_units)
    """
    kpts_video = _interp_nans(np.asarray(kpts_video, dtype=float))
    scale = _body_scale(kpts_video)
    leg = _leg_length(kpts_video, scale)
    return scale, leg


def compute_biomech_signals(kpts, fps=30, body_scale=None, leg_length=None):
    """
    Compute per-frame biomechanical proxies for one video.

    Args:
        kpts : (T, 13, 2) array of 2D keypoints (clean, pixel coords).
               Image convention: y increases DOWNWARD, so we flip the vertical
               sign where "height/upright" is meant.
        fps  : frames per second (for velocity).
        body_scale : optional pre-computed body scale (pixels). If given, it is
               used instead of recomputing from `kpts`. CRUCIAL when calling this
               on short sub-windows (e.g. per-window in correlation/probing):
               computing the scale from ~30 frames that may include a collapsed
               torso (person on the ground) makes it explode. Pass a stable
               VIDEO-LEVEL scale to avoid that. See compute_video_scale().
        leg_length : optional pre-computed leg length in body units (scalar),
               same rationale as body_scale.

    Returns:
        dict of per-frame 1D arrays (length T), plus 'com'/'xcom' (T,2).
        NaN frames are handled: proxies are interpolated over short gaps.
    """
    kpts = np.asarray(kpts, dtype=float)
    T = kpts.shape[0]

    # Interpolate NaNs (missing detections) per joint/coordinate over time
    kpts = _interp_nans(kpts)

    scale = _body_scale(kpts) if body_scale is None else float(body_scale)
    com_pix = _com(kpts)                         # (T,2) pixels

    # Express CoM in body units, relative to the feet (base of support anchor).
    # Base of support center = midpoint of the two ankles.
    bos_center = _midpoint(kpts, LANKLE, RANKLE)  # (T,2) pixels
    com_rel = (com_pix - bos_center) / scale      # (T,2) body units

    # Vertical: image y grows downward. "Height" = how far the CoM is ABOVE the
    # feet, so height = -(com_rel_y) if y is downward. We keep a dedicated field.
    com_height = -com_rel[:, 1]                   # higher = more upright

    # CoM velocity in body units / second
    v_com = np.zeros_like(com_rel)
    v_com[1:] = (com_rel[1:] - com_rel[:-1]) * fps
    v_com[0] = v_com[1] if T > 1 else 0.0

    # Pendulum natural frequency omega0 = sqrt(g / l), l in body units (scalar)
    l_body = _leg_length(kpts, scale) if leg_length is None else float(leg_length)
    omega0 = np.sqrt(GRAVITY / l_body)            # scalar

    # Extrapolated CoM = CoM + v_CoM / omega0   (Hof 2008), in body units
    xcom = com_rel + v_com / omega0               # (T,2)

    # ── Base of support (2D proxy) ──
    # In 2D we approximate the lateral BoS as the horizontal span between the
    # two feet. WARNING: for a frontal camera view (as in UP-Fall Camera1), the
    # antero-posterior extent of the support (the direction of a forward fall) is
    # perpendicular to the image plane and therefore INVISIBLE. The horizontal
    # MoS below is thus unreliable for frontal views and is kept only for
    # completeness; the vertical instability proxies are the reliable ones.
    lankle_x = kpts[:, LANKLE, 0]
    rankle_x = kpts[:, RANKLE, 0]
    foot_left_x = np.minimum(lankle_x, rankle_x)
    foot_right_x = np.maximum(lankle_x, rankle_x)
    edge_left = (foot_left_x - bos_center[:, 0]) / scale   # (T,)
    edge_right = (foot_right_x - bos_center[:, 0]) / scale  # (T,)

    # ── Horizontal MoS (unreliable in frontal 2D — see warning above) ──
    xcom_x = xcom[:, 0]
    inside = np.minimum(xcom_x - edge_left, edge_right - xcom_x)
    mos_horizontal = np.clip(inside, -3.0, 3.0)

    # ── Vertical instability margin (reliable in 2D) ──
    # A fall is primarily a downward collapse of the CoM. We define a vertical
    # margin as the height of the CoM above the feet (in body units): large when
    # standing, → 0 and below as the person goes to the ground. This is the
    # vertical analogue of a stability margin and is directly observable in 2D.
    # com_height is already -(com_rel_y); use it as the vertical margin.
    mos_vertical = com_height.copy()

    # Primary MoS used downstream: the vertical margin (reliable in frontal 2D).
    mos = mos_vertical

    # ── Trunk angle from vertical ──
    shoulder_c = _midpoint(kpts, LSHOULDER, RSHOULDER)
    hip_c = _midpoint(kpts, LHIP, RHIP)
    trunk_vec = shoulder_c - hip_c                # (T,2), points up the torso
    # angle from vertical: image y is downward, so vertical-up is (0,-1)
    dx = trunk_vec[:, 0]
    dy = trunk_vec[:, 1]
    trunk_angle = np.arctan2(np.abs(dx), np.abs(dy))  # 0 = perfectly upright

    # Vertical CoM velocity (fall = fast downward motion of CoM)
    v_com_vertical = -v_com[:, 1]                 # positive = moving up

    return {
        # ── Reliable proxies in frontal 2D (recommended probing targets) ──
        "com_height": com_height,          # (T,) CoM height above feet; falls as person drops
        "mos_vertical": mos_vertical,      # (T,) vertical stability margin (== com_height)
        "trunk_angle": trunk_angle,        # (T,) trunk inclination from vertical (rad)
        "v_com_vertical": v_com_vertical,  # (T,) vertical CoM velocity (peaks during fall)
        "mos": mos,                        # (T,) primary MoS = vertical margin (reliable)
        # ── Geometry / auxiliary ──
        "com": com_rel,                    # (T,2) body units, rel. to feet
        "v_com": v_com,                    # (T,2)
        "xcom": xcom,                      # (T,2)
        "omega0": float(omega0),           # scalar
        "leg_length_body": float(l_body),  # scalar
        # ── Unreliable in frontal 2D (kept for completeness only) ──
        "mos_horizontal": mos_horizontal,  # (T,) needs depth; unreliable frontal view
    }


# ── NaN interpolation ────────────────────────────────────────────────────────

def _interp_nans(kpts):
    """
    Linearly interpolate NaNs along time for each joint/coordinate.
    Frames fully NaN at the ends are filled with the nearest valid value.
    """
    kpts = kpts.copy()
    T, J, C = kpts.shape
    t = np.arange(T)
    for j in range(J):
        for c in range(C):
            col = kpts[:, j, c]
            good = ~np.isnan(col)
            if good.sum() == 0:
                kpts[:, j, c] = 0.0
            elif good.sum() < T:
                kpts[:, j, c] = np.interp(t, t[good], col[good])
    return kpts


# ── Self-test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Synthetic sanity check: a standing skeleton that tips forward should show
    # the MoS decreasing over time.
    T = 60
    rng = np.random.default_rng(0)
    kpts = np.zeros((T, 13, 2), dtype=float)

    # Build a simple upright skeleton in pixels, then tip it forward.
    # y grows downward. Put feet at y=400, hips ~250, shoulders ~120.
    for t in range(T):
        tip = t / T * 60.0  # forward shift of upper body over time (pixels)
        kpts[t, LSHOULDER] = [95 + tip, 120]
        kpts[t, RSHOULDER] = [105 + tip, 120]
        kpts[t, LHIP] = [96 + 0.5 * tip, 250]
        kpts[t, RHIP] = [104 + 0.5 * tip, 250]
        kpts[t, LKNEE] = [96, 325]
        kpts[t, RKNEE] = [104, 325]
        kpts[t, LANKLE] = [96, 400]
        kpts[t, RANKLE] = [104, 400]

    sig = compute_biomech_signals(kpts, fps=30)
    print("Self-test: forward-tipping skeleton")
    print(f"  mos_vertical (CoM height) start = {sig['mos_vertical'][5]:.3f}, "
          f"end = {sig['mos_vertical'][-5]:.3f}  (should decrease)")
    print(f"  trunk_angle start = {np.degrees(sig['trunk_angle'][5]):.1f} deg, "
          f"end = {np.degrees(sig['trunk_angle'][-5]):.1f} deg  (should increase)")
    print(f"  mos_horizontal (unreliable in frontal 2D) = "
          f"{sig['mos_horizontal'][5]:.3f} -> {sig['mos_horizontal'][-5]:.3f}")