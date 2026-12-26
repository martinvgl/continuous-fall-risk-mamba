"""
training/train.py
-----------------
Training script for continuous fall-risk scoring on the OmniFall-Staged benchmark.

Architecture: DGNN (spatial) + temporal module (LSTM / Transformer / Mamba).
Output:       continuous risk r(t) in [0,1], one value per frame.

Loss (soft-ramp MSE + smoothness):
    risk_target(t) = 1.0 if frame is {transient, fall}, else 0.0
    L = BCE(r(t), risk_target(t)) + lambda_smooth * mean((r[t+1]-r[t])^2)

The smoothness term turns the binary target into a progressive rise, giving an
anticipatory, control-friendly signal without imposing an arbitrary ramp.

Class imbalance (~84% stable / 5% transient / 11% fall) is handled with a
WeightedRandomSampler computed from the per-window last-frame label.

Usage:
    # single run
    python training/train.py --model mamba \\
        --data_dir data/processed/omnifall/windows

    # multi-seed
    for SEED in 42 123 7; do
        python training/train.py --model mamba \\
            --data_dir data/processed/omnifall/windows --seed $SEED
    done

    # ablation: no velocity features
    python training/train.py --model mamba \\
        --data_dir data/processed/omnifall/windows --no_velocity

Arguments:
    --model {lstm,transformer,mamba}
    --data_dir PATH        directory with X/y/y_seq_{train,validation}.npy
    --epochs INT           max epochs (default 50)
    --seed INT             random seed (default 42)
    --no_velocity          disable velocity features (ablation)
    --lambda_smooth FLOAT  smoothness weight (default 0.1)
    --checkpoint_dir PATH  (default results/checkpoints)
"""

import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from pathlib import Path
import numpy as np
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent))

from models.dgnn import build_dgnn
from models.baselines.lstm import build_dgnn_lstm_baseline
from models.baselines.transformer import build_dgnn_transformer_baseline
from models.mamba_module import build_mamba_module
from models.fall_model import build_fall_detection_model
from data.dataset import SkeletonWindowDataset


# ── Loss ──────────────────────────────────────────────────────────────────────

def risk_loss_mse(risk, risk_target, lambda_smooth=0.1):
    """
    MSE regression loss on the soft risk curve + temporal smoothness.

    The target is a continuous ramp in [0,1] (stable=0, rising through the
    transient, fall=1). MSE reproduces intermediate values faithfully, giving
    a smooth latent-risk curve (unlike BCE which pushes toward 0/1).

    Args:
        risk        : (batch, T, 1) or (batch, T) — predicted risk r(t) in [0,1]
        risk_target : (batch, T)                  — soft target in [0,1]
        lambda_smooth : weight of the smoothness penalty

    Returns:
        total_loss, dict(mse=..., smooth=...)
    """
    if risk.dim() == 3:
        risk = risk.squeeze(-1)            # (batch, T)

    mse = nn.functional.mse_loss(risk, risk_target)

    if risk.shape[1] > 1:
        smooth = ((risk[:, 1:] - risk[:, :-1]) ** 2).mean()
    else:
        smooth = torch.tensor(0.0, device=risk.device, dtype=risk.dtype)

    total = mse + lambda_smooth * smooth
    return total, {"mse": mse.item(), "smooth": smooth.item()}


# ── Sampler (class imbalance) ─────────────────────────────────────────────────

def build_weighted_sampler(y_last):
    """
    Build a WeightedRandomSampler from per-window last-frame labels.

    y_last: numpy array (N,) in {-1,0,1} (raw) — we weight inversely to
    class frequency so transient/fall windows are seen more often.
    """
    classes, counts = np.unique(y_last, return_counts=True)
    freq = {c: n for c, n in zip(classes, counts)}
    # inverse-frequency weight per class
    class_weight = {c: 1.0 / n for c, n in freq.items()}
    sample_weights = np.array([class_weight[c] for c in y_last], dtype=np.float64)
    sample_weights = torch.from_numpy(sample_weights)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    print("  Class counts:", {int(c): int(n) for c, n in freq.items()})
    return sampler


# ── Train / Validate ──────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device, lambda_smooth):
    model.train()
    total = 0.0
    pbar = tqdm(loader, desc="Training")
    for x, _y, risk_target in pbar:
        x = x.to(device)
        risk_target = risk_target.to(device).float()

        optimizer.zero_grad()
        risk, _ = model(x)                       # (batch, T, 1)
        loss, parts = risk_loss_mse(risk, risk_target, lambda_smooth)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total += loss.item()
        pbar.set_postfix({"loss": loss.item(),
                          "mse": parts["mse"],
                          "smooth": parts["smooth"]})
    return total / len(loader)


def validate(model, loader, device, lambda_smooth):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, _y, risk_target in tqdm(loader, desc="Validation"):
            x = x.to(device)
            risk_target = risk_target.to(device).float()
            risk, _ = model(x)
            loss, _ = risk_loss_mse(risk, risk_target, lambda_smooth)
            total += loss.item()
    return total / len(loader)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True,
                        choices=['lstm', 'transformer', 'mamba'])
    parser.add_argument('--data_dir', type=str,
                        default='data/processed/omnifall/windows')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no_velocity', action='store_true')
    parser.add_argument('--lambda_smooth', type=float, default=0.1)
    parser.add_argument('--num_workers', type=int, default=4,
                        help="DataLoader worker processes (0 = main process)")
    parser.add_argument('--checkpoint_dir', type=str, default='results/checkpoints')
    args = parser.parse_args()

    BATCH_SIZE = 256
    LR = 0.001
    WEIGHT_DECAY = 0.0001
    PATIENCE = 15
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    data_dir = Path(args.data_dir)
    use_velocity = not args.no_velocity

    print(f"\n{'='*60}")
    print("Training Configuration")
    print(f"{'='*60}")
    print(f"Model:        {args.model}")
    print(f"Velocity:     {'ON' if use_velocity else 'OFF (ablation)'}")
    print(f"Data Dir:     {data_dir}")
    print(f"Loss:         soft-ramp MSE + smoothness (lambda={args.lambda_smooth})")
    print(f"Epochs:       {args.epochs} (early stop patience={PATIENCE})")
    print(f"Batch:        {BATCH_SIZE}   LR: {LR}   Device: {DEVICE}")
    print(f"Seed:         {args.seed}")
    print(f"{'='*60}\n")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # ── Datasets ──
    print("Loading datasets...")
    train_ds = SkeletonWindowDataset(
        str(data_dir / "X_train.npy"),
        str(data_dir / "y_train.npy"),
        risk_path=str(data_dir / "risk_seq_train.npy"),
        y_seq_path=str(data_dir / "y_seq_train.npy"),
        augment=True,
    )
    val_ds = SkeletonWindowDataset(
        str(data_dir / "X_validation.npy"),
        str(data_dir / "y_validation.npy"),
        risk_path=str(data_dir / "risk_seq_validation.npy"),
        y_seq_path=str(data_dir / "y_seq_validation.npy"),
        augment=False,
    )
    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples:   {len(val_ds)}")

    # Weighted sampler from raw last-frame labels
    print("Building weighted sampler...")
    y_train_raw = np.load(data_dir / "y_train.npy")
    sampler = build_weighted_sampler(y_train_raw)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=args.num_workers,
                              pin_memory=True,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=True,
                            persistent_workers=args.num_workers > 0)

    # ── Model ──
    print("\nBuilding model...")
    with open("configs/dgnn_config.yaml", encoding='utf-8') as f:
        dgnn_config = yaml.safe_load(f)
    dgnn = build_dgnn(dgnn_config['model'])

    if args.model == 'lstm':
        model = build_dgnn_lstm_baseline(
            dgnn_model=dgnn, hidden_dim=320, num_layers=3,
            num_classes=3, dropout=0.3, bidirectional=False,
            strategy=2, use_velocity=use_velocity)
    elif args.model == 'transformer':
        model = build_dgnn_transformer_baseline(
            dgnn_model=dgnn, d_model=256, nhead=8,
            num_encoder_layers=3, dim_feedforward=1024,
            dropout=0.1, num_classes=3,
            strategy=2, use_velocity=use_velocity)
    elif args.model == 'mamba':
        with open("configs/mamba_config.yaml", encoding='utf-8') as f:
            mamba_config = yaml.safe_load(f)
        mamba = build_mamba_module(mamba_config['model'])
        model = build_fall_detection_model(
            dgnn_model=dgnn, mamba_module=mamba,
            strategy=2, num_classes=3, dropout=0.1,
            use_velocity=use_velocity)

    model = model.to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # Warmup (large batch stability) then cosine annealing.
    # Linear warmup over the first WARMUP_EPOCHS, then cosine down to eta_min.
    WARMUP_EPOCHS = 3
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - WARMUP_EPOCHS), eta_min=1e-5)
    warmup = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS)
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[WARMUP_EPOCHS])

    # ── Training loop ──
    best_val = float('inf')
    patience = 0
    print("\nStarting training...\n")

    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        tr = train_epoch(model, train_loader, optimizer, DEVICE, args.lambda_smooth)
        va = validate(model, val_loader, DEVICE, args.lambda_smooth)
        scheduler.step()

        print(f"Train Loss: {tr:.4f}")
        print(f"Val Loss:   {va:.4f}")

        if va < best_val:
            best_val = va
            patience = 0
            # Tag with the window length so different T don't overwrite each other.
            # Extracts e.g. "T60" from .../windows_T60, else "" for the legacy dir.
            dir_name = data_dir.name
            t_tag = ""
            if "_T" in dir_name:
                t_tag = "_" + dir_name.split("_")[-1]   # "_T60"
            name = f"{args.model}_seed{args.seed}{t_tag}"
            if args.no_velocity:
                name += "_novelocity"
            name += "_best.pth"
            path = checkpoint_dir / name
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': va,
                'data_dir': str(data_dir),
                'window_T': t_tag.lstrip("_") or "T30",
                'use_velocity': use_velocity,
                'seed': args.seed,
                'loss': 'softramp_mse_smooth',
                'lambda_smooth': args.lambda_smooth,
            }, path)
            print(f"Saved best model to {path}")
        else:
            patience += 1
            print(f"No improvement ({patience}/{PATIENCE})")

        if patience >= PATIENCE:
            print(f"\nEarly stopping after {epoch+1} epochs")
            break
        print()

    print("\nTraining complete!")
    print(f"Best validation loss: {best_val:.4f}")


if __name__ == "__main__":
    main()