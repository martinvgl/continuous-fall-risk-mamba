"""
evaluation/evaluate.py
----------------------
Evaluation script for fall detection models.

Strategy 2 computes video-level metrics (comparable to Cho et al.):
    - Lead time: ms between alarm and fall onset on continuous video signal
    - Monotonicity: smoothness of risk rise approaching fall
    - Rise decisiveness: speed of 0.35→0.65 transition
    - False alarm: threshold crossing during stable phase
    Plus window-level: flickering, stable suppression, signal separation

Usage:
    python evaluation/evaluate.py --checkpoint results/checkpoints/mamba_strategy2_best.pth --model mamba --strategy 2

    # Ablation (no velocity)
    python evaluation/evaluate.py --checkpoint results/checkpoints/mamba_strategy2_novelocity_best.pth --model mamba --strategy 2 --no_velocity
"""
import argparse
import yaml
import json
import torch
from torch.utils.data import DataLoader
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
from data.dataset import URFDDataset

from evaluation.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    get_classification_report,
    compute_per_class_distribution,
    compute_all_strategy2_metrics,
    reconstruct_video_signals,
    compute_video_lead_time,
)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_model(model, dataloader, device, strategy=1):
    model.eval()
    all_y_true = []

    if strategy == 1:
        all_y_pred = []
        all_y_probs = []
        with torch.no_grad():
            for X, y, _ in tqdm(dataloader, desc="Evaluating"):
                X, y = X.to(device), y.to(device)
                logits, _ = model(X)
                logits = logits[:, -1, :]
                probs = torch.softmax(logits, dim=-1)
                pred = torch.argmax(probs, dim=-1)
                all_y_true.append(y.cpu().numpy())
                all_y_pred.append(pred.cpu().numpy())
                all_y_probs.append(probs.cpu().numpy())
        return (np.concatenate(all_y_true),
                np.concatenate(all_y_pred),
                np.concatenate(all_y_probs))

    elif strategy == 2:
        all_risk = []
        with torch.no_grad():
            for X, y, _ in tqdm(dataloader, desc="Evaluating"):
                X, y = X.to(device), y.to(device)
                risk, _ = model(X)
                risk = risk.squeeze(-1)
                all_y_true.append(y.cpu().numpy())
                all_risk.append(risk.cpu().numpy())
        return (np.concatenate(all_y_true),
                np.concatenate(all_risk, axis=0))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--model', type=str, required=True,
                        choices=['lstm', 'transformer', 'mamba'])
    parser.add_argument('--strategy', type=int, default=1, choices=[1, 2, 3])
    parser.add_argument('--data_dir', type=str,
                        default='data/processed/omnifall/windows')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_dir', type=str, default='results/metrics')
    parser.add_argument('--no_velocity', action='store_true',
                       help='Disable velocity features (must match training)')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    use_velocity = not args.no_velocity

    print(f"\n{'='*60}")
    print(f"Evaluation — {args.model.upper()} Strategy {args.strategy}")
    print(f"{'='*60}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Velocity:   {'ON' if use_velocity else 'OFF (ablation)'}")
    print(f"Data Dir:   {data_dir}")
    print(f"Device:     {args.device}")
    print(f"{'='*60}\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ──
    print("Loading test dataset...")
    test_dataset = URFDDataset(str(data_dir / "X_test.npy"),
                               str(data_dir / "y_test.npy"),
                               risk_path=str(data_dir / "risk_seq_test.npy"),
                               y_seq_path=str(data_dir / "y_seq_test.npy"))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=0)
    print(f"Test samples: {len(test_dataset)}")

    # Load auxiliary data for Strategy 2
    y_seq = None
    video_ids = None
    video_names = None
    dataset_ids = None

    y_seq_path = data_dir / "y_seq_test.npy"
    vid_ids_path = data_dir / "video_ids_test.npy"
    vid_names_path = data_dir / "video_names_test.json"
    ds_ids_path = data_dir / "dataset_ids_test.npy"

    if y_seq_path.exists():
        y_seq = np.load(y_seq_path) + 1  # raw {-1,0,1} → {0,1,2}
        print(f"Loaded y_seq_test: {y_seq.shape}")

    if vid_ids_path.exists():
        video_ids = np.load(vid_ids_path)
        print(f"Loaded video_ids_test: {video_ids.shape} — {len(np.unique(video_ids))} videos")

    if vid_names_path.exists():
        with open(vid_names_path) as f:
            video_names = json.load(f)
        print(f"Loaded video_names_test: {len(video_names)} names")

    if ds_ids_path.exists():
        dataset_ids = np.load(ds_ids_path, allow_pickle=True)
        print(f"Loaded dataset_ids_test: {len(np.unique(dataset_ids))} datasets")

    if y_seq is None or video_ids is None:
        print("\nWARNING: y_seq or video_ids not found.")
        print("Run updated make_windows.py to generate these files.")
        print("Video-level metrics will not be computed.\n")

    # ── Build model ──
    print("\nBuilding model...")
    with open("configs/dgnn_config.yaml", encoding='utf-8') as f:
        dgnn_config = yaml.safe_load(f)

    dgnn = build_dgnn(dgnn_config['model'])

    if args.model == 'lstm':
        model = build_dgnn_lstm_baseline(
            dgnn_model=dgnn, hidden_dim=320, num_layers=3,
            num_classes=3, dropout=0.3, bidirectional=False,
            strategy=args.strategy, use_velocity=use_velocity)
    elif args.model == 'transformer':
        model = build_dgnn_transformer_baseline(
            dgnn_model=dgnn, d_model=256, nhead=8,
            num_encoder_layers=3, dim_feedforward=1024,
            dropout=0.1, num_classes=3, strategy=args.strategy,
            use_velocity=use_velocity)
    elif args.model == 'mamba':
        with open("configs/mamba_config.yaml", encoding='utf-8') as f:
            mamba_config = yaml.safe_load(f)
        mamba = build_mamba_module(mamba_config['model'])
        model = build_fall_detection_model(
            dgnn_model=dgnn, mamba_module=mamba,
            strategy=args.strategy, num_classes=3, dropout=0.1,
            use_velocity=use_velocity)

    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(args.device)
    print(f"Loaded checkpoint (epoch {checkpoint['epoch']})")

    # ── Evaluate ──
    print("\nRunning inference...")
    class_names = ['stable', 'transient', 'fall']

    if args.strategy == 1:
        y_true, y_pred, y_probs = evaluate_model(
            model, test_loader, args.device, args.strategy)

        metrics = compute_classification_metrics(y_true, y_pred, class_names)
        cm = compute_confusion_matrix(y_true, y_pred, class_names)
        report = get_classification_report(y_true, y_pred, class_names)
        distribution = compute_per_class_distribution(y_true, class_names)

        print(f"\n{'='*60}")
        print("Strategy 1 — Classification")
        print(f"{'='*60}")
        print(f"Accuracy:      {metrics['accuracy']:.4f}")
        print(f"F1 (macro):    {metrics['f1_macro']:.4f}")
        for cn in class_names:
            print(f"  {cn:12s} — F1: {metrics[f'f1_{cn}']:.4f}  "
                  f"P: {metrics[f'precision_{cn}']:.4f}  "
                  f"R: {metrics[f'recall_{cn}']:.4f}")

        results = {
            'checkpoint': str(args.checkpoint),
            'model': args.model,
            'strategy': args.strategy,
            'test_samples': len(test_dataset),
            'class_distribution': distribution,
            'metrics': {k: float(v) for k, v in metrics.items()},
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
        }

        prefix = Path(args.checkpoint).stem.replace("_best", "")
        np.save(output_dir / f"{prefix}_y_true.npy", y_true)
        np.save(output_dir / f"{prefix}_y_pred.npy", y_pred)
        np.save(output_dir / f"{prefix}_y_probs.npy", y_probs)

    elif args.strategy == 2:
        y_true, risk = evaluate_model(
            model, test_loader, args.device, args.strategy)

        # Compute all metrics (confirmation threshold = 0.65)
        all_metrics = compute_all_strategy2_metrics(
            risk, y_true, y_seq=y_seq, video_ids=video_ids,
            threshold=0.65, hyst=(0.65, 0.35), fps=30)

        # Compute early warning lead time (instability threshold = 0.35)
        if video_ids is not None and y_seq is not None:
            videos = reconstruct_video_signals(risk, y_seq, video_ids)
            all_metrics['video_lead_time_early'] = compute_video_lead_time(
                videos, threshold=0.35, fps=30)

        distribution = compute_per_class_distribution(y_true, class_names)

        # ── Print video-level results (primary) ──
        print(f"\n{'='*60}")
        print(f"Strategy 2 — {args.model.upper()} — Control-Oriented Results")
        print(f"{'='*60}")

        if 'video_lead_time' in all_metrics:
            print(f"\n── VIDEO-LEVEL METRICS (comparable to Cho et al.) ──")

            # Early warning (0.35) — instability detection
            if 'video_lead_time_early' in all_metrics:
                lt_e = all_metrics['video_lead_time_early']
                print(f"\nEarly Warning Lead Time (threshold=0.35, instability onset):")
                print(f"  Mean:      {lt_e['mean_lead_time_ms']:.1f} ± {lt_e['std_lead_time_ms']:.1f} ms")
                print(f"  Median:    {lt_e['median_lead_time_ms']:.1f} ms")
                print(f"  Detected:  {lt_e['n_detected']}/{lt_e['n_total']} videos "
                      f"({lt_e['detection_rate']*100:.1f}%)")

                print(f"\n  Per-video breakdown (early warning → fall onset):")
                for pv in lt_e['per_video']:
                    vid_name = video_names[pv['video_id']] if video_names else f"Video {pv['video_id']}"
                    if pv['detected']:
                        sign = "+" if pv['lead_ms'] >= 0 else ""
                        print(f"    {vid_name}: alert@frame {pv['t_alarm']} → "
                              f"fall@frame {pv['t_fall']} = {sign}{pv['lead_ms']:.0f} ms")
                    else:
                        print(f"    {vid_name}: NOT DETECTED")

            # Confirmation (0.65)
            lt = all_metrics['video_lead_time']
            print(f"\nConfirmation Lead Time (threshold=0.65, fall confirmed):")
            print(f"  Mean:      {lt['mean_lead_time_ms']:.1f} ± {lt['std_lead_time_ms']:.1f} ms")
            print(f"  Median:    {lt['median_lead_time_ms']:.1f} ms")
            print(f"  Detected:  {lt['n_detected']}/{lt['n_total']} videos "
                  f"({lt['detection_rate']*100:.1f}%)")

            mo = all_metrics['video_monotonicity']
            print(f"\nMonotonicity (approach phase):")
            print(f"  Mean:      {mo['mean_monotonicity']:.3f} ± {mo['std_monotonicity']:.3f}")
            print(f"  Videos:    {mo['n_videos']}")

            rd = all_metrics['video_rise_decisiveness']
            print(f"\nRise Decisiveness (0.35 → 0.65):")
            print(f"  Mean:      {rd['mean_rise_ms']:.1f} ± {rd['std_rise_ms']:.1f} ms")
            print(f"  Median:    {rd['median_rise_ms']:.1f} ms")
            print(f"  Videos:    {rd['n_videos']}")

            vfa = all_metrics['video_false_alarm']
            print(f"\nFalse Alarm (stable phase):")
            print(f"  Rate:      {vfa['false_alarm_rate']*100:.1f}%")
            print(f"  Alarms:    {vfa['n_false_alarms']}/{vfa['n_videos_with_stable']}")

        # ── Window-level results (secondary) ──
        print(f"\n── WINDOW-LEVEL METRICS ──")

        fl = all_metrics['flickering']
        print(f"\nFlickering (hysteresis):")
        print(f"  Mean:      {fl['mean_switches']:.2f} ± {fl['std_switches']:.2f}")
        print(f"  Max:       {fl['max_switches']}")

        ss = all_metrics.get('stable_suppression', {})
        if ss:
            print(f"\nStable Suppression:")
            print(f"  Peak risk: {ss['mean_peak_risk']:.4f} ± {ss['std_peak_risk']:.4f}")
            print(f"  Avg risk:  {ss['mean_avg_risk']:.4f}")

        sep = all_metrics.get('signal_separation', {})
        if sep and 'stable_mean_max' in sep:
            print(f"\nSignal Separation:")
            print(f"  Margin:    {sep['margin']:.4f}")

        print(f"\n{'='*60}")

        # ── PER-DATASET METRICS ──
        per_dataset = {}
        if dataset_ids is not None and video_ids is not None and y_seq is not None:
            print(f"\n── PER-DATASET METRICS ──")
            # dataset_id per window → map each video_id to its dataset
            vid_to_ds = {}
            for vid, ds in zip(video_ids, dataset_ids):
                vid_to_ds[int(vid)] = str(ds)

            for ds_name in sorted(set(str(d) for d in dataset_ids)):
                # windows belonging to this dataset
                mask = np.array([str(d) == ds_name for d in dataset_ids])
                if mask.sum() == 0:
                    continue
                risk_ds = risk[mask]
                y_ds = y_true[mask]
                yseq_ds = y_seq[mask]
                vids_ds = video_ids[mask]

                ds_metrics = compute_all_strategy2_metrics(
                    risk_ds, y_ds, y_seq=yseq_ds, video_ids=vids_ds,
                    threshold=0.65, hyst=(0.65, 0.35), fps=30)

                vlt = ds_metrics.get('video_lead_time', {})
                vfa = ds_metrics.get('video_false_alarm', {})
                det = vlt.get('detection_rate', 0.0) * 100
                fa = vfa.get('false_alarm_rate', 0.0) * 100
                n_vid = vlt.get('n_total', 0)
                print(f"  {ds_name:12s}  videos={n_vid:4d}  "
                      f"detection={det:5.1f}%  FA={fa:5.1f}%")

                per_dataset[ds_name] = {
                    'n_videos': n_vid,
                    'detection_rate': vlt.get('detection_rate', 0.0),
                    'false_alarm_rate': vfa.get('false_alarm_rate', 0.0),
                }
            print(f"{'='*60}")

        results = {
            'checkpoint': str(args.checkpoint),
            'model': args.model,
            'strategy': args.strategy,
            'test_samples': len(test_dataset),
            'class_distribution': distribution,
            'per_dataset': per_dataset,
            **all_metrics,
        }

        prefix = Path(args.checkpoint).stem.replace("_best", "")
        np.save(output_dir / f"{prefix}_y_true.npy", y_true)
        np.save(output_dir / f"{prefix}_risk.npy", risk)

    # ── Save JSON ──
    prefix = Path(args.checkpoint).stem.replace("_best", "")
    output_file = output_dir / f"{prefix}_results.json"

    def _convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=_convert)

    print(f"\nResults saved to {output_file}")
    print("Evaluation complete!")


if __name__ == "__main__":
    main()