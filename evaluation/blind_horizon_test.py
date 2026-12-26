"""
evaluation/blind_horizon_test.py
--------------------------------
Post-hoc "blind horizon" test. NO retraining. Measures how well each trained
model anticipates the near-future risk when its observation is cut off k frames
early — i.e. how far ahead the learned observer can see from partial input.

Why truncation instead of input masking
---------------------------------------
"Being blind" is not mechanically the same for a causal state-space/recurrent
model and for an attention model. Zeroing or freezing the tail frames feeds the
Transformer CORRUPTED tokens (it still attends to them), while it makes Mamba/
LSTM coast on their propagated state. That asymmetry manufactures a spurious
pro-SSM result. To compare fairly, we instead TRUNCATE the window: every model
receives ONLY the observed frames [0 .. T-1-k] and nothing else, and we read its
risk at its own last (observed) frame T-1-k. All three architectures then see
exactly the same information — no corrupted input, no architecture-specific
masking. The question becomes: how close is the risk estimated at frame T-1-k to
the TRUE risk k frames later (at T-1)? That is anticipation from partial
observation — the learned-observer property, tested without bias.

Metric
------
For each window and blind horizon k:
    err_model(k)   = | r_model(observed up to T-1-k)  −  r_true(T-1) |
    err_persist(k) = | r_model(full input, T-1)  frozen? |   -- see below
Persistence baseline (correct form): the last KNOWN risk, held constant. The
last known risk is the model's clean estimate at the last observed frame,
r_clean_at(T-1-k). Persistence predicts r_true(T-1) by simply holding that
value. err_persist(k) = | r_clean_at(T-1-k) − r_true(T-1) |. No re-inference: we
read r_clean at index T-1-k from a SINGLE full-window forward pass that returns
the per-frame risk curve. A model "beats persistence" only if truncating and
re-reading its endpoint is closer to the future truth than just holding the last
known value — i.e. if it genuinely anticipates.

Onset alignment
---------------
The discriminative signal lives around the fall onset. We restrict to windows
whose TRUE risk rises within the horizon (r_true goes up between T-1-k and T-1),
so we actually test "does the model see the rise coming from partial input?"
rather than "does it hold a flat estimate?".

Coherence control
-----------------
At k=0 all models must equal their own clean estimate (err_vs_clean = 0) and the
three architectures must be directly comparable. We also report a trivial-window
check: on stable windows (true risk flat ~0) nothing should degrade with k; if it
does, the mechanism itself is biased.

Usage
-----
    python evaluation/blind_horizon_test.py \
        --windows data/processed/omnifall/windows_T30 \
        --checkpoints results/checkpoints \
        --models mamba lstm transformer \
        --seeds 42 123 7 --T T30 --ks 0 3 6 9 12
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.dgnn import build_dgnn
from models.mamba_module import build_mamba_module
from models.fall_model import build_fall_detection_model
from models.baselines.lstm import build_dgnn_lstm_baseline
from models.baselines.transformer import build_dgnn_transformer_baseline


# ── Model building / loading (mirrors evaluate.py) ───────────────────────────

def build_model(model_name, use_velocity=True):
    with open("configs/dgnn_config.yaml", encoding="utf-8") as f:
        dgnn_config = yaml.safe_load(f)
    dgnn = build_dgnn(dgnn_config["model"])
    if model_name == "lstm":
        return build_dgnn_lstm_baseline(
            dgnn_model=dgnn, hidden_dim=320, num_layers=3, num_classes=3,
            dropout=0.3, bidirectional=False, strategy=2, use_velocity=use_velocity)
    if model_name == "transformer":
        return build_dgnn_transformer_baseline(
            dgnn_model=dgnn, d_model=256, nhead=8, num_encoder_layers=3,
            dim_feedforward=1024, dropout=0.1, num_classes=3, strategy=2,
            use_velocity=use_velocity)
    if model_name == "mamba":
        with open("configs/mamba_config.yaml", encoding="utf-8") as f:
            mamba_config = yaml.safe_load(f)
        mamba = build_mamba_module(mamba_config["model"])
        return build_fall_detection_model(
            dgnn_model=dgnn, mamba_module=mamba, strategy=2, num_classes=3,
            dropout=0.1, use_velocity=use_velocity)
    raise ValueError(model_name)


def load_trained(model_name, ckpt_path, device):
    model = build_model(model_name)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


# ── Inference ────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_risk_curve(model, X, device, batch_size=256):
    """Return the full per-frame risk curve for every window: (N, T)."""
    N, T = X.shape[0], X.shape[1]
    out = np.empty((N, T), dtype=np.float32)
    for i in range(0, N, batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).float().to(device)
        risk, _ = model(xb)
        if risk.dim() == 3:
            risk = risk.squeeze(-1)
        out[i:i + batch_size] = risk.cpu().numpy()
    return out


@torch.no_grad()
def predict_risk_truncated(model, X, k, device, batch_size=256):
    """
    Truncate every window to its first T-k frames and return the risk at the
    LAST kept frame (index T-1-k): (N,). Every model sees only observed frames.
    """
    N, T = X.shape[0], X.shape[1]
    keep = T - k
    if keep < 1:
        return np.full(N, np.nan, dtype=np.float32)
    out = np.empty(N, dtype=np.float32)
    for i in range(0, N, batch_size):
        xb = torch.from_numpy(X[i:i + batch_size, :keep]).float().to(device)
        risk, _ = model(xb)
        if risk.dim() == 3:
            risk = risk.squeeze(-1)
        out[i:i + batch_size] = risk[:, -1].cpu().numpy()   # last observed frame
    return out


# ── Core evaluation ──────────────────────────────────────────────────────────

def evaluate_blind_horizon(model, X, risk_true, device, ks):
    """
    risk_true : (N, T) ground-truth soft risk. We anticipate r_true[:, -1].
    Returns dict k -> (err_model, err_persist, err_vs_clean).
    """
    r_clean = predict_risk_curve(model, X, device)   # (N, T) one full pass
    truth_last = risk_true[:, -1]                     # (N,)
    T = X.shape[1]
    results = {}
    for k in ks:
        if k == 0:
            r_trunc = r_clean[:, -1]
            err_model = float(np.mean(np.abs(r_trunc - truth_last)))
            err_persist = err_model
            err_vs_clean = 0.0
        else:
            r_trunc = predict_risk_truncated(model, X, k, device)  # risk at T-1-k
            err_model = float(np.mean(np.abs(r_trunc - truth_last)))
            # persistence: hold the clean estimate at the last observed frame
            r_persist = r_clean[:, T - 1 - k]
            err_persist = float(np.mean(np.abs(r_persist - truth_last)))
            err_vs_clean = float(np.mean(np.abs(r_trunc - r_clean[:, T - 1 - k])))
        results[k] = (err_model, err_persist, err_vs_clean)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--models", nargs="+", default=["mamba", "lstm", "transformer"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 7])
    ap.add_argument("--T", default="T30")
    ap.add_argument("--ks", nargs="+", type=int, default=[0, 3, 6, 9, 12])
    ap.add_argument("--onset_only", action="store_true", default=True,
                    help="Restrict to windows where true risk RISES within the horizon")
    ap.add_argument("--stable_check", action="store_true",
                    help="Run the trivial-window coherence control instead")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    wdir = Path(args.windows)
    X = np.load(wdir / "X_test.npy")
    risk_seq = np.load(wdir / "risk_seq_test.npy")     # (N, T) soft target
    T = X.shape[1]
    max_k = max(args.ks)

    # Window selection
    if args.stable_check:
        # trivial windows: true risk flat and near zero across the horizon
        rises = risk_seq[:, -1] - risk_seq[:, T - 1 - max_k]
        keep = (risk_seq[:, -1] < 0.05) & (np.abs(rises) < 0.02)
        sel_msg = "STABLE control windows (should NOT degrade with k)"
    elif args.onset_only:
        # windows where the true risk rises within the horizon (onset visible)
        rises = risk_seq[:, -1] - risk_seq[:, T - 1 - max_k]
        keep = rises > 0.1
        sel_msg = "ONSET windows (true risk rises within the horizon)"
    else:
        keep = np.ones(len(X), dtype=bool)
        sel_msg = "ALL windows"

    X = X[keep]
    risk_true = risk_seq[keep]
    print(f"Windows used: {keep.sum()} / {len(keep)}  — {sel_msg}")
    print(f"Blind horizons k (frames): {args.ks}   (T={T})\n")

    if keep.sum() < 20:
        print("Too few windows selected; relax the selection.")
        return

    agg = {m: {k: [] for k in args.ks} for m in args.models}
    persist_ref = {k: [] for k in args.ks}

    for model_name in args.models:
        for seed in args.seeds:
            ckpt = Path(args.checkpoints) / f"{model_name}_seed{seed}_{args.T}_best.pth"
            if not ckpt.exists():
                print(f"  skip {ckpt.name}: not found")
                continue
            model = load_trained(model_name, ckpt, args.device)
            res = evaluate_blind_horizon(model, X, risk_true, args.device, args.ks)
            for k in args.ks:
                agg[model_name][k].append(res[k][0])       # err_model
                if model_name == args.models[0]:
                    persist_ref[k].append(res[k][1])        # err_persist
            del model

    def mstd(xs):
        if not xs:
            return None, None
        m = sum(xs) / len(xs)
        s = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
        return m, s

    print("=" * 82)
    print("  BLIND-HORIZON TEST — |risk estimated from partial input − true future risk|")
    print("  (lower = anticipates better; observation cut off k frames early)")
    print("=" * 82)
    print("  k (ms)     " + "".join(f"{m:>17}" for m in args.models) + f"{'persistence':>17}")
    print("-" * 82)
    for k in args.ks:
        row = f"  {k:>2} ({k*1000//30:>3}ms) "
        for m in args.models:
            mean, std = mstd(agg[m][k])
            row += f"{mean:>8.3f}±{std:<6.3f}" if mean is not None else f"{'-':>17}"
        pm, ps = mstd(persist_ref[k])
        row += f"{pm:>8.3f}±{ps:<6.3f}" if pm is not None else f"{'-':>17}"
        print(row)
    print("=" * 82)
    print("  Reading:")
    print("  - k=0 column is the standard estimation error (sanity: all comparable).")
    print("  - If one model's error grows MORE SLOWLY with k, it anticipates the")
    print("    near future better from partial observation.")
    print("  - A model is only meaningful if it BEATS persistence at that k.")
    print("  - Run with --stable_check: on flat windows nothing should degrade;")
    print("    if it does, the truncation mechanism itself is biased.")
    print("=" * 82)


if __name__ == "__main__":
    main()
