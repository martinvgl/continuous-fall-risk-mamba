"""
evaluation/probing.py
---------------------
Linear probing of the temporal latent h(t) against biomechanical instability
targets, with the two mandatory controls. This is the central experiment of the
project (contribution B) and the answer to the lab-seminar criticism about "what
the network encodes".

Question
--------
Does the model's internal representation h(t) linearly encode a physical
instability measure (margin of stability, CoM height, trunk angle), beyond what
is trivially available from the raw keypoints?

Method
------
1. Freeze a trained model, run the test windows, and collect h(t): the temporal
   features returned as the SECOND output of the forward pass
   (risk, h = model(X)). We take the last-frame representation h[:, -1, :]
   (256-dim), aligned with the biomech target on the same frame.
2. Fit a LINEAR probe (ridge regression) h -> target, report test R^2.
   Linearity is essential: it measures whether the information is directly
   readable from the representation, not manufactured by a nonlinear probe.
3. Two mandatory controls, using the SAME probe and split:
     (a) raw keypoints  : probe on X[:, -1].reshape(N, -1)  (26-dim)
         -> what is trivially available from the input.
     (b) untrained model: same architecture, random weights, its h_random
         -> what is available from the architecture alone, without learning.
   The encoding is attributed to LEARNING only if the trained h clearly beats
   both controls.

Usage
-----
    python evaluation/probing.py \
        --checkpoint results/checkpoints/mamba_seed42_T30_best.pth \
        --model mamba \
        --windows data/processed/omnifall/windows_T30 \
        --target mos_vertical --fps 30

    # all targets at once
    python evaluation/probing.py --checkpoint ... --model mamba \
        --windows ... --target all
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import yaml

# project imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.dgnn import build_dgnn
from models.mamba_module import build_mamba_module
from models.fall_model import build_fall_detection_model
from models.baselines.lstm import build_dgnn_lstm_baseline
from models.baselines.transformer import build_dgnn_transformer_baseline

from biomech import compute_biomech_signals


# ── Model building (mirrors evaluate.py) ─────────────────────────────────────

def build_model(model_name, strategy=2, use_velocity=True):
    """Instantiate an (untrained) model of the given type."""
    with open("configs/dgnn_config.yaml", encoding="utf-8") as f:
        dgnn_config = yaml.safe_load(f)
    dgnn = build_dgnn(dgnn_config["model"])

    if model_name == "lstm":
        model = build_dgnn_lstm_baseline(
            dgnn_model=dgnn, hidden_dim=320, num_layers=3,
            num_classes=3, dropout=0.3, bidirectional=False,
            strategy=strategy, use_velocity=use_velocity)
    elif model_name == "transformer":
        model = build_dgnn_transformer_baseline(
            dgnn_model=dgnn, d_model=256, nhead=8,
            num_encoder_layers=3, dim_feedforward=1024,
            dropout=0.1, num_classes=3, strategy=strategy,
            use_velocity=use_velocity)
    elif model_name == "mamba":
        with open("configs/mamba_config.yaml", encoding="utf-8") as f:
            mamba_config = yaml.safe_load(f)
        mamba = build_mamba_module(mamba_config["model"])
        model = build_fall_detection_model(
            dgnn_model=dgnn, mamba_module=mamba,
            strategy=strategy, num_classes=3, dropout=0.1,
            use_velocity=use_velocity)
    else:
        raise ValueError(f"Unknown model {model_name}")
    return model


def load_trained(model_name, checkpoint_path, device, use_velocity=True):
    model = build_model(model_name, strategy=2, use_velocity=use_velocity)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


# ── Extract h(t) last-frame representation ───────────────────────────────────

@torch.no_grad()
def extract_hidden(model, X, device, batch_size=64):
    """
    Run the model over all windows and collect the last-frame temporal feature
    h[:, -1, :]. Works for all three models: forward returns (risk, h).
    Returns (N, d_model) numpy array.
    """
    N = X.shape[0]
    feats = []
    for i in range(0, N, batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).float().to(device)
        _, h = model(xb)                 # h: (B, T, d_model)
        feats.append(h[:, -1, :].cpu().numpy())
    return np.concatenate(feats, axis=0)  # (N, d_model)


# ── Biomech targets on last frame (fast, per video) ──────────────────────────

def compute_targets(X, vids, target, fps=30, future=0):
    """
    Per-window target value, grouped by video (fast).

    future = 0  : target on the window's LAST frame (present).
    future = N  : target N frames AHEAD of the window's last frame. This tests
                  whether h(t) encodes the FUTURE instability — something a random
                  projection of the current pose cannot do, since it requires
                  having learned the dynamics. Windows without N future frames in
                  the same video are set to NaN (excluded from the probe).
    """
    N = X.shape[0]
    out = np.full(N, np.nan)
    for vid in np.unique(vids):
        idx = np.where(vids == vid)[0]
        last_frames = X[idx, -1, :, :]           # consecutive video frames
        sig = compute_biomech_signals(last_frames, fps=fps)
        vals = sig[target]                        # (n_win,)
        if future > 0:
            shifted = np.full_like(vals, np.nan)
            shifted[:-future] = vals[future:]     # value N frames ahead
            out[idx] = shifted
        else:
            out[idx] = vals
    return out


# ── Linear probe (ridge) with train/test split, no sklearn dependency ────────

def ridge_r2(features, target, alpha=1.0, test_frac=0.3, seed=0):
    """
    Fit ridge regression features->target on a train split, report R^2 on test.
    Standardizes features. Pure numpy.
    """
    m = np.isfinite(target) & np.all(np.isfinite(features), axis=1)
    X = features[m]
    y = target[m]
    if len(y) < 20:
        return np.nan

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    n_test = int(len(y) * test_frac)
    test_idx, train_idx = perm[:n_test], perm[n_test:]

    Xtr, Xte = X[train_idx], X[test_idx]
    ytr, yte = y[train_idx], y[test_idx]

    # standardize using train stats
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    ytr_m = ytr.mean()
    ytr_c = ytr - ytr_m

    # ridge closed form: w = (X'X + aI)^-1 X'y
    d = Xtr.shape[1]
    A = Xtr.T @ Xtr + alpha * np.eye(d)
    w = np.linalg.solve(A, Xtr.T @ ytr_c)
    pred = Xte @ w + ytr_m

    ss_res = np.sum((yte - pred) ** 2)
    ss_tot = np.sum((yte - yte.mean()) ** 2) + 1e-12
    return float(1.0 - ss_res / ss_tot)


# ── Main probing routine ─────────────────────────────────────────────────────

def probe_targets(checkpoint, model_name, windows_dir, targets, fps=30,
                  device="cpu", use_velocity=True, future=0):
    """
    Extract h(t) ONCE (trained + untrained + raw keypoints), then probe every
    target on those same representations. Returns a list of result dicts.
    If future > 0, targets are shifted N frames ahead (predict future instability).
    """
    X = np.load(Path(windows_dir) / "X_test.npy")
    vids = np.load(Path(windows_dir) / "video_ids_test.npy")

    # Representations are shared across targets — extract them once.
    print("  extracting h(t) from trained model ...", flush=True)
    trained = load_trained(model_name, checkpoint, device, use_velocity)
    h_trained = extract_hidden(trained, X, device)
    del trained

    print("  extracting h(t) from untrained model ...", flush=True)
    untrained = build_model(model_name, strategy=2,
                            use_velocity=use_velocity).to(device).eval()
    h_random = extract_hidden(untrained, X, device)
    del untrained

    raw = X[:, -1, :, :].reshape(X.shape[0], -1)   # (N, 26)

    results = []
    for target in targets:
        tag = f"{target}(+{future})" if future > 0 else target
        print(f"  probing target '{tag}' ...", flush=True)
        y = compute_targets(X, vids, target, fps=fps, future=future)
        results.append({
            "target": tag,
            "r2_trained": ridge_r2(h_trained, y),
            "r2_raw_keypoints": ridge_r2(raw, y),
            "r2_untrained": ridge_r2(h_random, y),
        })
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model", required=True,
                    choices=["mamba", "lstm", "transformer"])
    ap.add_argument("--windows", required=True)
    ap.add_argument("--target", default="mos_vertical",
                    help="mos_vertical | com_height | trunk_angle | "
                         "v_com_vertical | all")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--future", type=int, default=0,
                    help="Predict the target N frames ahead (0 = present). "
                         "Tests whether h(t) encodes FUTURE instability.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--no_velocity", action="store_true")
    args = ap.parse_args()

    targets = (["mos_vertical", "com_height", "trunk_angle", "v_com_vertical"]
               if args.target == "all" else [args.target])

    print(f"\n{'='*76}")
    print(f"  LINEAR PROBING — {Path(args.checkpoint).stem}")
    horizon_txt = f"  |  predicting {args.future} frames AHEAD" if args.future > 0 else ""
    print(f"  model={args.model}  device={args.device}{horizon_txt}")
    print(f"{'='*76}")
    print(f"{'target':18}{'R2 trained':>14}{'R2 raw-kpts':>14}"
          f"{'R2 untrained':>14}   verdict")
    print("-" * 76)

    results = probe_targets(args.checkpoint, args.model, args.windows, targets,
                            fps=args.fps, device=args.device,
                            use_velocity=not args.no_velocity,
                            future=args.future)

    for res in results:
        rt = res["r2_trained"]
        rr = res["r2_raw_keypoints"]
        ru = res["r2_untrained"]
        margin = 0.05
        if rt > rr + margin and rt > ru + margin:
            verdict = "ENCODED (learned)"
        elif rt > max(rr, ru):
            verdict = "weak (small margin)"
        else:
            verdict = "NOT beyond controls"
        print(f"{res['target']:18}{rt:>14.3f}{rr:>14.3f}{ru:>14.3f}   {verdict}")

    print("=" * 76)
    print("  Interpretation:")
    print("  - R2 trained >> R2 raw-kpts  : the model adds information not")
    print("    trivially present in the input keypoints.")
    print("  - R2 trained >> R2 untrained : that information comes from LEARNING,")
    print("    not just from the architecture.")
    print("  Both must hold to claim the latent encodes the physical quantity.")
    print("=" * 76)


if __name__ == "__main__":
    main()