#!/usr/bin/env python
"""Run HDFS Hyp-OCDiGCN-c experiments."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
MPL_CONFIG_DIR = PROJECT_ROOT / ".matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch

from hyp_ocdigcn.experiments import ExperimentConfig, run_experiments


def parse_num_graphs(value: str):
    if value.lower() == "all":
        return "all"
    return int(value)


def resolve_device(value: str) -> str:
    if value != "auto":
        return value
    if not torch.cuda.is_available():
        return "cpu"
    try:
        probe = torch.empty((1,), device="cuda")
        probe = probe + 1
        torch.cuda.synchronize()
        del probe
        return "cuda"
    except Exception as exc:
        print(f"warning: CUDA probe failed, falling back to CPU: {exc}", flush=True)
        return "cpu"


def main() -> None:
    default_source = PROJECT_ROOT.parent / "Logs2Graph-main" / "Data"
    parser = argparse.ArgumentParser(description="Run HDFS Hyp-OCDiGCN-c experiments.")
    parser.add_argument("--source-data", type=Path, default=default_source)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "hdfs_full")
    parser.add_argument("--num-graphs", type=parse_num_graphs, default=100000)
    parser.add_argument("--anomaly-ratio", type=float, default=0.03)
    parser.add_argument("--sample-strategy", choices=["auto", "random", "head"], default="auto")
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--data-seed", type=int, default=421)
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--encoder-lr", type=float, default=1e-3)
    parser.add_argument("--curvature-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--c-min", type=float, default=0.05)
    parser.add_argument("--c-max", type=float, default=5.0)
    parser.add_argument("--c-init", type=float, default=1.0)
    parser.add_argument("--curvature-gamma", type=float, default=1e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--ablation", choices=["quick", "main", "full"], default="full")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--max-log-lines", type=int, default=None)
    parser.add_argument("--stop-after-seen-gap", type=int, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)

    sample_strategy = args.sample_strategy
    stop_after_seen_gap = args.stop_after_seen_gap
    if sample_strategy == "auto":
        is_small = args.num_graphs != "all" and int(args.num_graphs) <= 500
        sample_strategy = "head" if args.ablation == "quick" and is_small else "random"
    if stop_after_seen_gap is None and args.ablation == "quick" and sample_strategy == "head":
        stop_after_seen_gap = 250_000

    config = ExperimentConfig(
        source_data=args.source_data.resolve(),
        output_dir=args.output_dir.resolve(),
        num_graphs=args.num_graphs,
        anomaly_ratio=args.anomaly_ratio,
        sample_strategy=sample_strategy,
        seed=args.seed,
        data_seed=args.data_seed,
        model_seed=args.model_seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        encoder_lr=args.encoder_lr,
        curvature_lr=args.curvature_lr,
        weight_decay=args.weight_decay,
        c_min=args.c_min,
        c_max=args.c_max,
        c_init=args.c_init,
        curvature_gamma=args.curvature_gamma,
        device=device,
        ablation=args.ablation,
        force_rebuild=args.force_rebuild,
        max_log_lines=args.max_log_lines,
        stop_after_seen_gap=stop_after_seen_gap,
    )
    run_experiments(config)


if __name__ == "__main__":
    main()
