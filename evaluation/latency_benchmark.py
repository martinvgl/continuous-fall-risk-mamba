"""
evaluation/latency_benchmark.py
------------------------------
Measure single-window inference latency for the three temporal backbones, at
every temporal horizon, in the regime a real-time controller would face:
batch size 1, one window at a time.

Why this matters
----------------
The paper argues for continuous fall-risk estimation as an input to assistive
control, and cites the linear-time complexity of state-space models as a reason
to consider them. That argument is currently theoretical: no timing is reported
anywhere. This script turns it into a measurement.

The horizon sweep is the informative part. Attention is quadratic in sequence
length while a state-space recurrence is linear, so any difference should widen
as T grows. At T=30 the models may be indistinguishable; at T=120 they should
not be.

Methodological care (a sloppy benchmark is worse than none)
-----------------------------------------------------------
  - The machine must be idle. A concurrent training run saturates the GPU and
    the numbers become meaningless. Check with nvidia-smi first.
  - Warmup passes let CUDA compile its kernels and the card reach its clock;
    the first calls are several times slower than steady state.
  - torch.cuda.synchronize() around each timed call, otherwise we time the
    asynchronous launch rather than the execution.
  - Median over many repetitions, not mean: the distribution has a long right
    tail from scheduler noise.
  - Batch size 1, because a controller processes one frame at a time and cannot
    amortize over a batch.

Scope
-----
This measures the temporal model only (DGNN encoder + backbone + head). Pose
extraction is not included and, in a deployed system, likely dominates the total
budget. The paper should say so rather than imply this is end-to-end latency.

Usage
-----
    python evaluation/latency_benchmark.py
    python evaluation/latency_benchmark.py --repeats 200 --csv results/latency.csv
    python evaluation/latency_benchmark.py --horizons T30 T120
"""

import argparse
import statistics
import sys
import time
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

FPS = 30
FRAME_BUDGET_MS = 1000.0 / FPS   # 33.3 ms: time between two frames at 30 fps

MODELS = ["mamba", "lstm", "transformer"]
LABELS = {"mamba": "Mamba (SSM)", "lstm": "LSTM", "transformer": "Transformer"}
HORIZONS = ["T30", "T60", "T90", "T120"]


# ── Model construction (mirrors evaluate.py) ─────────────────────────────────

def build_model(model_name, use_velocity=True):
    with open("configs/dgnn_config.yaml", encoding="utf-8") as f:
        dgnn_config = yaml.safe_load(f)
    dgnn = build_dgnn(dgnn_config["model"])
    if model_name == "lstm":
        return build_dgnn_lstm_baseline(
            dgnn_model=dgnn, hidden_dim=320, num_layers=3, num_classes=3,
            dropout=0.3, bidirectional=False, strategy=2,
            use_velocity=use_velocity)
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


def load_weights_if_available(model, model_name, t_tag, ckpt_dir, seed, device):
    """
    Load a trained checkpoint when one exists. Weights do not change timing, but
    running the deployed configuration removes any doubt about what was measured.
    """
    p = Path(ckpt_dir) / f"{model_name}_seed{seed}_{t_tag}_best.pth"
    if not p.exists():
        return False
    ckpt = torch.load(p, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    return True


# ── Timing ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def time_forward(model, T, device, repeats=100, warmup=30):
    """
    Median wall-clock time of one forward pass on a single window, in ms.
    Returns (median, p95, min).
    """
    x = torch.randn(1, T, 13, 2, device=device)

    for _ in range(warmup):
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)

    samples.sort()
    return (statistics.median(samples),
            samples[int(0.95 * len(samples)) - 1],
            samples[0])


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--horizons", nargs="+", default=HORIZONS)
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42,
                    help="checkpoint seed to load, if available")
    ap.add_argument("--checkpoints", default="results/checkpoints")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    print("=" * 78)
    print("  INFERENCE LATENCY — single window, batch size 1")
    print("=" * 78)
    if args.device.startswith("cuda"):
        name = torch.cuda.get_device_name(0)
        print(f"  Device      : {name}")
        free, total = torch.cuda.mem_get_info()
        used_gb = (total - free) / 1e9
        print(f"  GPU memory  : {used_gb:.1f} GB in use of {total/1e9:.1f} GB")
        if used_gb > 2.0:
            print("  ⚠ Significant memory already in use — another process may be")
            print("    running. Timings will be unreliable. Check nvidia-smi.")
    else:
        print(f"  Device      : CPU")
        print("  ⚠ mamba-ssm requires CUDA kernels; on CPU the Mamba module")
        print("    falls back to an LSTM and the comparison is meaningless.")
    print(f"  Repeats     : {args.repeats} (median reported), warmup {args.warmup}")
    print(f"  Frame budget: {FRAME_BUDGET_MS:.1f} ms at {FPS} fps")
    print("=" * 78)

    rows = []
    print(f"\n{'Model':<14}{'T':<7}{'Params':>10}{'Median':>10}{'p95':>9}"
          f"{'Windows/s':>12}{'':>4}Real time?")
    print("-" * 78)

    for model_name in args.models:
        for t_tag in args.horizons:
            T = int(t_tag[1:])
            try:
                model = build_model(model_name).to(args.device).eval()
            except Exception as e:
                print(f"  skip {model_name} {t_tag}: {e}")
                continue
            loaded = load_weights_if_available(model, model_name, t_tag,
                                               args.checkpoints, args.seed,
                                               args.device)
            n_par = count_params(model)
            med, p95, best = time_forward(model, T, args.device,
                                          repeats=args.repeats,
                                          warmup=args.warmup)
            throughput = 1000.0 / med
            ok = "yes" if med < FRAME_BUDGET_MS else "NO"
            flag = "" if loaded else " *"
            print(f"{LABELS[model_name]:<14}{t_tag:<7}{n_par/1e6:>9.2f}M"
                  f"{med:>9.2f}ms{p95:>8.2f}ms{throughput:>11.0f}"
                  f"{flag:>4}  {ok}")
            rows.append([model_name, t_tag, n_par, round(med, 3),
                         round(p95, 3), round(best, 3), round(throughput, 1),
                         loaded])
            del model
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

    print("=" * 78)
    print("  * = no checkpoint found, randomly initialised (timing is unaffected)")
    print("  Real time? = median latency below the inter-frame interval, so the")
    print("  model can process every frame of a 30 fps stream.")
    print("")
    print("  Scope: temporal model only (DGNN + backbone + head). Pose extraction")
    print("  is excluded and will dominate the end-to-end budget in deployment.")
    print("")
    print("  What to look for: attention is quadratic in T, a state-space")
    print("  recurrence linear. If the gap between Transformer and Mamba widens")
    print("  from T30 to T120, that is the complexity difference becoming visible.")
    print("=" * 78)

    if args.csv and rows:
        import csv
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "T", "params", "median_ms", "p95_ms",
                        "min_ms", "windows_per_s", "checkpoint_loaded"])
            w.writerows(rows)
        print(f"CSV written to {args.csv}")


if __name__ == "__main__":
    main()
