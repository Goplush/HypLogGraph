#!/usr/bin/env python
"""Run HDFS v3 TraceBench main Hyp-OCDiGCN-c comparison experiments."""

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

from hyp_ocdigcn.experiments_hdfsv3 import HDFSv3ExperimentConfig, run_hdfsv3_main_experiments


def parse_num_graphs(value: str):
    if value.lower() == "all":
        return "all"
    return int(value)


def default_source_data() -> Path:
    downloaded = Path(r"D:\data\Downloads\HDFS_v3_TraceBench")
    if downloaded.exists():
        return downloaded
    return PROJECT_ROOT.parent / "HDFS_v3_TraceBench"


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
    parser = argparse.ArgumentParser(description="Run HDFS v3 TraceBench main Hyp-OCDiGCN-c experiments.")
    parser.add_argument("--source-data", type=Path, default=default_source_data())
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "hdfsv3_main")
    parser.add_argument("--num-graphs", type=parse_num_graphs, default=10000)
    parser.add_argument("--anomaly-ratio", type=float, default=0.10)
    parser.add_argument("--sample-strategy", choices=["random", "head"], default="random")
    parser.add_argument("--hash-dim", type=int, default=128)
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
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()

    config = HDFSv3ExperimentConfig(
        source_data=args.source_data.resolve(),
        output_dir=args.output_dir.resolve(),
        num_graphs=args.num_graphs,
        anomaly_ratio=args.anomaly_ratio,
        sample_strategy=args.sample_strategy,
        hash_dim=args.hash_dim,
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
        device=resolve_device(args.device),
        force_rebuild=args.force_rebuild,
    )
    run_hdfsv3_main_experiments(config)


if __name__ == "__main__":
    main()
