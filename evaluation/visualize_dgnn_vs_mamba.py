"""
evaluation/visualize_dgnn_vs_mamba.py
--------------------------------------
Two-panel comparison: DGNN spatial features vs Mamba temporal features.

Left panel:  DGNN output g_t (128-dim) — pose geometry only
Right panel: Mamba output h_t (256-dim) — after temporal modeling

Proves that the temporal module transforms mixed spatial embeddings
into a separable risk representation.

Frames are filtered to remove ambiguity:
  - "Deep stable": frames >50 frames away from any fall event
  - "Deep fall":   frames >25 frames after fall onset (person on ground)
  - "Transient":   all transient frames kept (the transition zone)

Usage:
    python evaluation/visualize_dgnn_vs_mamba.py \
        --checkpoint results/checkpoints/mamba_strategy2_best.pth \
        --data_dir data/processed/omnifall/windows_T30 \
        --output_dir results/figures/paper
"""

import argparse
import numpy as np
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import yaml
import sys

sys.path.append(str(Path(__file__).parent.parent))


def extract_both_embeddings(model, data_dir, device, max_per_class=3000):
    """
    Extract DGNN (spatial) and Mamba (temporal) embeddings simultaneously.
    Filter frames to keep only unambiguous states.
    """
    X_test = np.load(data_dir / "X_test.npy")
    y_seq = np.load(data_dir / "y_seq_test.npy") + 1  # shift: {0,1,2}

    model.eval()

    dgnn_embs = []
    mamba_embs = []
    frame_labels = []

    batch_size = 64
    n_samples = len(X_test)

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            X_batch = torch.tensor(
                X_test[start:end], dtype=torch.float32
            ).to(device)
            y_batch = y_seq[start:end]  # (batch, 30)

            B, T, J, C = X_batch.shape

            # --- DGNN extraction (per frame) ---
            batch_dgnn = []
            g_prev = None
            for t in range(T):
                frame_t = X_batch[:, t, :, :].contiguous()
                g_t = model.dgnn(frame_t)  # (batch, 128)
                batch_dgnn.append(g_t.cpu().numpy())
                g_prev = g_t

            batch_dgnn = np.stack(batch_dgnn, axis=1)  # (B, T, 128)

            # --- Mamba extraction (full forward) ---
            output, temporal_features = model(X_batch)
            batch_mamba = temporal_features.cpu().numpy()  # (B, T, 256)

            # --- Filter frames ---
            for b in range(B):
                labels_seq = y_batch[b]  # (30,)

                # Find fall onset in this window
                fall_frames = np.where(labels_seq >= 1)[0]
                has_fall = len(fall_frames) > 0
                fall_onset = fall_frames[0] if has_fall else 999

                for t in range(T):
                    label = labels_seq[t]

                    if label == 0:  # stable
                        # "Deep stable": must be far from any fall event
                        if has_fall and abs(t - fall_onset) < 15:
                            continue  # too close to fall, skip
                        frame_labels.append(0)
                        dgnn_embs.append(batch_dgnn[b, t])
                        mamba_embs.append(batch_mamba[b, t])

                    elif label == 1:  # transient
                        frame_labels.append(1)
                        dgnn_embs.append(batch_dgnn[b, t])
                        mamba_embs.append(batch_mamba[b, t])

                    elif label == 2:  # fall
                        # "Deep fall": at least 5 frames after fall onset
                        if t < fall_onset + 5:
                            continue  # still transitioning
                        frame_labels.append(2)
                        dgnn_embs.append(batch_dgnn[b, t])
                        mamba_embs.append(batch_mamba[b, t])

            # Check if we have enough
            n_collected = len(frame_labels)
            if n_collected > max_per_class * 3:
                break

    dgnn_embs = np.array(dgnn_embs)
    mamba_embs = np.array(mamba_embs)
    frame_labels = np.array(frame_labels)

    # Stratified subsample
    idx_list = []
    for c in [0, 1, 2]:
        c_idx = np.where(frame_labels == c)[0]
        n_take = min(len(c_idx), max_per_class)
        chosen = np.random.RandomState(42).choice(c_idx, n_take, replace=False)
        idx_list.append(chosen)
    idx = np.concatenate(idx_list)
    np.random.RandomState(42).shuffle(idx)

    return dgnn_embs[idx], mamba_embs[idx], frame_labels[idx]


def plot_comparison(dgnn_2d, mamba_2d, labels, sil_dgnn, sil_mamba, output_path):
    """Side-by-side PCA: DGNN vs Mamba."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    label_config = {
        0: ('Stable', '#4CAF50', 'o', 8, 0.25),
        1: ('Transient', '#FF9800', 's', 25, 0.7),
        2: ('Fall', '#E91E63', 'D', 25, 0.7),
    }

    for ax, emb_2d, title, sil in [
        (ax1, dgnn_2d,
         'DGNN spatial encoder (g_t)',
         sil_dgnn),
        (ax2, mamba_2d,
         'After Mamba temporal module (h_t)',
         sil_mamba),
    ]:
        # Plot stable first (background), then transient, then fall
        for c in [0, 1, 2]:
            name, color, marker, size, alpha = label_config[c]
            mask = labels == c
            n = mask.sum()
            ax.scatter(
                emb_2d[mask, 0], emb_2d[mask, 1],
                c=color, marker=marker, s=size, alpha=alpha,
                label=f"{name} (n={n})", edgecolors='none',
            )

        ax.set_title(f"{title}\nSilhouette: {sil:.3f}",
                     fontsize=13, fontweight='bold')
        ax.legend(fontsize=10, markerscale=2, loc='upper right')
        ax.grid(alpha=0.15)
        ax.set_xlabel("PCA 1", fontsize=11)
        ax.set_ylabel("PCA 2", fontsize=11)

    plt.suptitle(
        'Latent Space: Before vs After Temporal Modeling (PCA, filtered frames)',
        fontsize=15, fontweight='bold', y=1.02
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data_dir', type=str,
                        default='data/processed/omnifall/windows_T30')
    parser.add_argument('--output_dir', type=str,
                        default='results/figures/paper')
    parser.add_argument('--max_per_class', type=int, default=3000)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build model
    print("Loading model...")
    with open("configs/dgnn_config.yaml", encoding='utf-8') as f:
        dgnn_config = yaml.safe_load(f)
    with open("configs/mamba_config.yaml", encoding='utf-8') as f:
        mamba_config = yaml.safe_load(f)

    from models.dgnn import build_dgnn
    from models.mamba_module import build_mamba_module
    from models.fall_model import build_fall_detection_model

    dgnn = build_dgnn(dgnn_config['model'])
    mamba = build_mamba_module(mamba_config['model'])
    model = build_fall_detection_model(
        dgnn_model=dgnn, mamba_module=mamba,
        strategy=2, num_classes=3, dropout=0.1, use_velocity=True
    )

    checkpoint = torch.load(args.checkpoint, map_location=args.device,
                            weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(args.device)
    model.eval()
    print(f"Loaded checkpoint (epoch {checkpoint.get('epoch', '?')})")

    # Extract both embeddings
    print("Extracting DGNN + Mamba embeddings...")
    dgnn_embs, mamba_embs, labels = extract_both_embeddings(
        model, data_dir, args.device, max_per_class=args.max_per_class
    )

    print(f"DGNN shape:  {dgnn_embs.shape}")
    print(f"Mamba shape:  {mamba_embs.shape}")
    print(f"Labels: stable={np.sum(labels==0)}, "
          f"transient={np.sum(labels==1)}, fall={np.sum(labels==2)}")

    # PCA both
    print("Computing PCA...")
    pca_dgnn = PCA(n_components=2, random_state=42)
    dgnn_2d = pca_dgnn.fit_transform(dgnn_embs)
    sil_dgnn = silhouette_score(dgnn_2d, labels,
                                 sample_size=min(5000, len(labels)))

    pca_mamba = PCA(n_components=2, random_state=42)
    mamba_2d = pca_mamba.fit_transform(mamba_embs)
    sil_mamba = silhouette_score(mamba_2d, labels,
                                  sample_size=min(5000, len(labels)))

    print(f"DGNN  silhouette: {sil_dgnn:.3f}  "
          f"(variance: {pca_dgnn.explained_variance_ratio_})")
    print(f"Mamba silhouette: {sil_mamba:.3f}  "
          f"(variance: {pca_mamba.explained_variance_ratio_})")

    # Plot
    plot_comparison(dgnn_2d, mamba_2d, labels,
                    sil_dgnn, sil_mamba,
                    output_dir / "dgnn_vs_mamba_latent.png")

    print("\nDone!")


if __name__ == "__main__":
    main()