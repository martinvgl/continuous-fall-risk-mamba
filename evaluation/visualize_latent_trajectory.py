"""
evaluation/visualize_latent_trajectory.py
------------------------------------------
Visualize per-video trajectories in latent space.

Each video is a trajectory: one point per frame, connected by lines,
colored by time (or label). Shows how the latent state evolves from
stable → transient → fall.

Two panels: DGNN (spatial only) vs Mamba (after temporal modeling).

Usage:
    python evaluation/visualize_latent_trajectory.py \
        --checkpoint results/checkpoints/mamba_strategy2_best.pth \
        --data_dir data/processed/omnifall/windows_T30 \
        --output_dir results/figures/paper
"""

import argparse
import numpy as np
import torch
from pathlib import Path
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
import yaml
import sys

sys.path.append(str(Path(__file__).parent.parent))


def extract_per_video_embeddings(model, data_dir, device):
    """
    Extract DGNN and Mamba embeddings, grouped by video.
    Returns dict {video_id: {dgnn: (N,128), mamba: (N,256), labels: (N,)}}
    """
    X_test = np.load(data_dir / "X_test.npy")
    y_seq = np.load(data_dir / "y_seq_test.npy") + 1
    video_ids = np.load(data_dir / "video_ids_test.npy")
    video_names = None
    names_path = data_dir / "video_names_test.npy"
    if names_path.exists():
        video_names = np.load(names_path, allow_pickle=True)

    model.eval()

    # Collect per-window embeddings
    all_dgnn = []
    all_mamba = []
    batch_size = 64

    with torch.no_grad():
        for start in range(0, len(X_test), batch_size):
            end = min(start + batch_size, len(X_test))
            X_batch = torch.tensor(
                X_test[start:end], dtype=torch.float32
            ).to(device)

            B, T, J, C = X_batch.shape

            # DGNN per frame
            batch_dgnn = []
            for t in range(T):
                frame_t = X_batch[:, t, :, :].contiguous()
                g_t = model.dgnn(frame_t)
                batch_dgnn.append(g_t.cpu().numpy())
            batch_dgnn = np.stack(batch_dgnn, axis=1)  # (B, T, 128)
            all_dgnn.append(batch_dgnn)

            # Mamba full forward
            _, temporal_features = model(X_batch)
            all_mamba.append(temporal_features.cpu().numpy())  # (B, T, 256)

    all_dgnn = np.concatenate(all_dgnn, axis=0)   # (N_windows, T, 128)
    all_mamba = np.concatenate(all_mamba, axis=0)  # (N_windows, T, 256)

    # Reconstruct per-video signals
    T = all_dgnn.shape[1]
    unique_vids = np.unique(video_ids)
    videos = {}

    for vid_id in unique_vids:
        mask = video_ids == vid_id
        vid_dgnn = all_dgnn[mask]    # (n_windows, T, 128)
        vid_mamba = all_mamba[mask]   # (n_windows, T, 256)
        vid_labels = y_seq[mask]     # (n_windows, T)

        n_windows = vid_dgnn.shape[0]
        n_frames = n_windows + T - 1  # with stride=1

        # Reconstruct by taking last frame of each window
        # (avoids averaging overlapping windows)
        dgnn_frames = np.zeros((n_frames, vid_dgnn.shape[2]))
        mamba_frames = np.zeros((n_frames, vid_mamba.shape[2]))
        label_frames = np.zeros(n_frames, dtype=int)
        counts = np.zeros(n_frames)

        for w in range(n_windows):
            for t in range(T):
                frame_idx = w + t
                if frame_idx < n_frames:
                    dgnn_frames[frame_idx] += vid_dgnn[w, t]
                    mamba_frames[frame_idx] += vid_mamba[w, t]
                    label_frames[frame_idx] = max(
                        label_frames[frame_idx], vid_labels[w, t])
                    counts[frame_idx] += 1

        # Average overlapping frames
        valid = counts > 0
        dgnn_frames[valid] /= counts[valid, None]
        mamba_frames[valid] /= counts[valid, None]

        name = video_names[vid_id] if video_names is not None else f"Video {vid_id}"

        videos[vid_id] = {
            'name': str(name),
            'dgnn': dgnn_frames,
            'mamba': mamba_frames,
            'labels': label_frames,
            'n_frames': int(valid.sum()),
        }

    return videos


def select_videos(videos, n_fall=1, n_adl=1, max_frames=350):
    """Select 1 clean fall with mid-video onset + 1 short ADL."""
    falls = []
    adls = []

    for vid_id, v in videos.items():
        labels = v['labels']
        has_fall = np.any(labels >= 1)
        n = v['n_frames']

        if n > max_frames or n < 80:
            continue

        if has_fall:
            onset = np.where(labels >= 1)[0]
            # Want onset roughly in middle third of video
            if len(onset) > 0 and onset[0] > n * 0.25 and onset[0] < n * 0.75:
                falls.append((vid_id, onset[0], n))
        else:
            if 80 < n < 250:
                adls.append((vid_id, n))

    # Pick fall with onset closest to middle
    falls.sort(key=lambda x: abs(x[1] - x[2] / 2))
    selected_falls = [f[0] for f in falls[:n_fall]]

    # Pick shortest ADL
    adls.sort(key=lambda x: x[1])
    selected_adls = [a[0] for a in adls[:n_adl]]

    return selected_falls, selected_adls


def plot_trajectories(videos, selected_falls, selected_adls, output_path):
    """
    Two panels: DGNN vs Mamba.
    1 fall trajectory colored by label (green→orange→pink).
    1 ADL trajectory in light green.
    """
    all_vids = selected_falls + selected_adls

    all_dgnn = np.concatenate([videos[v]['dgnn'] for v in all_vids], axis=0)
    all_mamba = np.concatenate([videos[v]['mamba'] for v in all_vids], axis=0)

    pca_dgnn = PCA(n_components=2, random_state=42)
    pca_mamba = PCA(n_components=2, random_state=42)
    pca_dgnn.fit(all_dgnn)
    pca_mamba.fit(all_mamba)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    label_colors = {0: '#4CAF50', 1: '#FF9800', 2: '#E91E63'}
    phase_width = {0: 2.0, 1: 3.5, 2: 4.5}

    def draw_fall(ax, emb_2d, labels):
        n = len(emb_2d)
        for f in range(n - 1):
            c = label_colors[labels[f]]
            w = phase_width[labels[f]]
            ax.plot(emb_2d[f:f+2, 0], emb_2d[f:f+2, 1],
                   color=c, linewidth=w, alpha=0.85,
                   solid_capstyle='round')

        arrow_interval = max(8, n // 10)
        for f in range(arrow_interval, n - 2, arrow_interval):
            dx = emb_2d[f+1, 0] - emb_2d[f, 0]
            dy = emb_2d[f+1, 1] - emb_2d[f, 1]
            if np.sqrt(dx**2 + dy**2) > 0.01:
                ax.annotate('',
                    xy=(emb_2d[f+1, 0], emb_2d[f+1, 1]),
                    xytext=(emb_2d[f, 0], emb_2d[f, 1]),
                    arrowprops=dict(arrowstyle='->',
                                   color=label_colors[labels[f]],
                                   lw=2, mutation_scale=15))

        ax.scatter(emb_2d[0, 0], emb_2d[0, 1],
                  marker='o', s=150, c='#4CAF50',
                  edgecolors='black', linewidth=2, zorder=15)
        ax.scatter(emb_2d[-1, 0], emb_2d[-1, 1],
                  marker='X', s=150, c='#E91E63',
                  edgecolors='black', linewidth=2, zorder=15)

        ax.annotate('Fall start',
                   xy=(emb_2d[0, 0], emb_2d[0, 1]),
                   fontsize=9, fontweight='bold', color='#2E7D32',
                   xytext=(12, -15), textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.3',
                            facecolor='white', edgecolor='#4CAF50',
                            alpha=0.9, linewidth=1.5), zorder=20)
        ax.annotate('Fall end',
                   xy=(emb_2d[-1, 0], emb_2d[-1, 1]),
                   fontsize=9, fontweight='bold', color='#C62828',
                   xytext=(12, 8), textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.3',
                            facecolor='white', edgecolor='#E91E63',
                            alpha=0.9, linewidth=1.5), zorder=20)

    def draw_adl(ax, emb_2d):
        n = len(emb_2d)
        for f in range(n - 1):
            ax.plot(emb_2d[f:f+2, 0], emb_2d[f:f+2, 1],
                   color='#81C784', linewidth=1.5, alpha=0.5,
                   solid_capstyle='round')
        ax.scatter(emb_2d[0, 0], emb_2d[0, 1],
                  marker='o', s=100, c='#81C784',
                  edgecolors='black', linewidth=1.5, zorder=14)
        ax.scatter(emb_2d[-1, 0], emb_2d[-1, 1],
                  marker='s', s=80, c='#81C784',
                  edgecolors='black', linewidth=1.5, zorder=14)
        ax.annotate('ADL start',
                   xy=(emb_2d[0, 0], emb_2d[0, 1]),
                   fontsize=9, fontweight='bold', color='#2E7D32',
                   xytext=(12, -15), textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.3',
                            facecolor='white', edgecolor='#81C784',
                            alpha=0.9, linewidth=1.5), zorder=20)
        ax.annotate('ADL end',
                   xy=(emb_2d[-1, 0], emb_2d[-1, 1]),
                   fontsize=9, fontweight='bold', color='#2E7D32',
                   xytext=(12, 8), textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.3',
                            facecolor='white', edgecolor='#81C784',
                            alpha=0.9, linewidth=1.5), zorder=20)

    for ax, pca, emb_key, title in [
        (ax1, pca_dgnn, 'dgnn', 'DGNN spatial encoder (g_t)'),
        (ax2, pca_mamba, 'mamba', 'After Mamba temporal module (h_t)'),
    ]:
        for vid_id in selected_adls:
            emb_2d = pca.transform(videos[vid_id][emb_key])
            draw_adl(ax, emb_2d)

        for vid_id in selected_falls:
            v = videos[vid_id]
            emb_2d = pca.transform(v[emb_key])
            draw_fall(ax, emb_2d, v['labels'])

        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel("PCA 1", fontsize=11)
        ax.set_ylabel("PCA 2", fontsize=11)
        ax.grid(alpha=0.15)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#4CAF50', linewidth=2, label='Stable'),
        Line2D([0], [0], color='#FF9800', linewidth=3.5, label='Transient'),
        Line2D([0], [0], color='#E91E63', linewidth=4.5, label='Fall'),
        Line2D([0], [0], color='#81C784', linewidth=1.5, alpha=0.5,
               label='ADL (no fall)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#4CAF50',
               markeredgecolor='black', markersize=10, label='Start'),
        Line2D([0], [0], marker='X', color='w', markerfacecolor='#E91E63',
               markeredgecolor='black', markersize=10, label='End'),
    ]
    ax2.legend(handles=legend_elements, fontsize=9, loc='upper right',
               framealpha=0.9)

    plt.suptitle(
        'Latent State Trajectory — Per-Video Evolution Through Instability',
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

    # Extract per-video embeddings
    print("Extracting per-video embeddings (this takes a few minutes)...")
    videos = extract_per_video_embeddings(model, data_dir, args.device)
    print(f"Extracted {len(videos)} videos")

    # Select videos
    selected_falls, selected_adls = select_videos(videos)
    print(f"\nSelected falls:")
    for vid_id in selected_falls:
        v = videos[vid_id]
        onset = np.where(v['labels'] >= 1)[0]
        print(f"  {v['name']} ({v['n_frames']} frames, onset@{onset[0] if len(onset)>0 else 'N/A'})")
    print(f"Selected ADL:")
    for vid_id in selected_adls:
        v = videos[vid_id]
        print(f"  {v['name']} ({v['n_frames']} frames)")

    # Plot
    plot_trajectories(videos, selected_falls, selected_adls,
                     output_dir / "latent_trajectory.png")

    print("\nDone!")


if __name__ == "__main__":
    main()