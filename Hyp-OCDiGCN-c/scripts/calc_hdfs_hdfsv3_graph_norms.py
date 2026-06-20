#!/usr/bin/env python
"""Compute class-wise trained graph-embedding L2 norms for HDFS and HDFS v3."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import sys
from typing import Dict, List, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import pandas as pd
import torch

from hyp_ocdigcn.data_hdfs import get_or_build_hdfs_graphs, make_loaders, split_graphs
from hyp_ocdigcn.data_hdfsv3 import get_or_build_hdfsv3_graphs
from hyp_ocdigcn.hyperbolic import expmap0
from hyp_ocdigcn.metrics import evaluate_scores
from hyp_ocdigcn.models import GraphData, GraphDataLoader
from hyp_ocdigcn.trainer import SVDDTrainer, TrainerConfig


def parse_num_graphs(value: str):
    if value.lower() == "all":
        return "all"
    return int(value)


def _std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(var)


def _main_runs(hidden_dim: int) -> List[Dict[str, object]]:
    return [
        {"run_id": "main_euclidean", "head": "euclidean", "hidden_dim": hidden_dim, "c_init": 1.0},
        {"run_id": "main_poincare_fixed_c1", "head": "hyp_fixed", "hidden_dim": hidden_dim, "c_init": 1.0},
        {"run_id": "main_poincare_learnable_c1", "head": "hyp_learnable", "hidden_dim": hidden_dim, "c_init": 1.0},
    ]


def _n_features(graphs: Sequence[GraphData]) -> int:
    return int(graphs[0].x.size(1))


def _train_best_svdd(
    config: TrainerConfig,
    train_loader: GraphDataLoader,
    val_loader: GraphDataLoader,
    test_loader: GraphDataLoader,
) -> tuple[SVDDTrainer, int]:
    trainer = SVDDTrainer(config)
    trainer.init_center(train_loader)
    best_state = trainer.state_dict()
    best_val_ap = float("-inf")
    best_epoch = 0

    for epoch in range(1, config.epochs + 1):
        trainer.train_epoch(train_loader)
        _, val_labels, val_scores = trainer.score_loader(val_loader)
        threshold = evaluate_scores(val_labels, val_scores)["threshold"]
        val_metrics = evaluate_scores(val_labels, val_scores, threshold=threshold)
        # Keep test scoring in the loop to match the training path used by main experiments.
        _, test_labels, test_scores = trainer.score_loader(test_loader)
        evaluate_scores(test_labels, test_scores, threshold=threshold)

        val_ap = float(val_metrics["ap"])
        if val_ap == val_ap and val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy(trainer.state_dict())

    trainer.load_state_dict(best_state)
    return trainer, best_epoch


def _embedding_norm_values(
    trainer: SVDDTrainer,
    graphs: Sequence[GraphData],
    batch_size: int,
    seed: int,
) -> Dict[int, Dict[str, List[float]]]:
    loader = GraphDataLoader(graphs, batch_size=batch_size, shuffle=False, seed=seed)
    values: Dict[int, Dict[str, List[float]]] = {
        0: {"embedding_l2": [], "poincare_embedding_l2": []},
        1: {"embedding_l2": [], "poincare_embedding_l2": []},
    }
    trainer.model.eval()
    c = trainer.current_c()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(trainer.device)
            embeddings = trainer.model(batch)
            embedding_l2 = torch.linalg.norm(embeddings, dim=1).detach().cpu().tolist()
            if c is not None:
                poincare_l2 = torch.linalg.norm(expmap0(embeddings, c), dim=1).detach().cpu().tolist()
            else:
                poincare_l2 = [float("nan")] * len(embedding_l2)
            labels = [int(v) for v in batch.y.detach().cpu().tolist()]
            for label, e_norm, p_norm in zip(labels, embedding_l2, poincare_l2):
                values[label]["embedding_l2"].append(float(e_norm))
                values[label]["poincare_embedding_l2"].append(float(p_norm))
    return values


def _embedding_norm_rows(
    dataset: str,
    run: Dict[str, object],
    trainer: SVDDTrainer,
    best_epoch: int,
    graphs: Sequence[GraphData],
    train: Sequence[GraphData],
    val: Sequence[GraphData],
    test: Sequence[GraphData],
    batch_size: int,
    seed: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    values = _embedding_norm_values(trainer, graphs, batch_size, seed)
    final_c = trainer.current_c()
    final_c_value = float(final_c.detach().cpu()) if final_c is not None else ""

    for label, label_name in [(0, "normal"), (1, "anomaly")]:
        part = [graph for graph in graphs if int(graph.label) == label]
        embedding_l2 = values[label]["embedding_l2"]
        poincare_l2 = [value for value in values[label]["poincare_embedding_l2"] if value == value]
        node_counts = [int(graph.x.size(0)) for graph in part]
        edge_counts = [int(graph.edge_index.size(1)) for graph in part]

        rows.append(
            {
                "dataset": dataset,
                "run_id": run["run_id"],
                "head": run["head"],
                "label": label,
                "label_name": label_name,
                "num_graphs": len(part),
                "embedding_l2_mean": sum(embedding_l2) / len(embedding_l2) if embedding_l2 else float("nan"),
                "embedding_l2_std": _std(embedding_l2),
                "embedding_l2_min": min(embedding_l2) if embedding_l2 else float("nan"),
                "embedding_l2_max": max(embedding_l2) if embedding_l2 else float("nan"),
                "poincare_embedding_l2_mean": sum(poincare_l2) / len(poincare_l2) if poincare_l2 else float("nan"),
                "poincare_embedding_l2_std": _std(poincare_l2),
                "best_epoch": best_epoch,
                "final_c": final_c_value,
                "train_size": len(train),
                "val_size": len(val),
                "test_size": len(test),
                "node_count_mean": sum(node_counts) / len(node_counts) if node_counts else float("nan"),
                "edge_count_mean": sum(edge_counts) / len(edge_counts) if edge_counts else float("nan"),
            }
        )
    return rows


def add_ratio_rows(rows: List[Dict[str, object]]) -> None:
    by_run: Dict[tuple[str, str], Dict[int, Dict[str, object]]] = {}
    for row in rows:
        if row["label"] == "ratio":
            continue
        key = (str(row["dataset"]), str(row["run_id"]))
        by_run.setdefault(key, {})[int(row["label"])] = row

    for (dataset, run_id), parts in by_run.items():
        if 0 not in parts or 1 not in parts:
            continue
        normal = parts[0]
        anomaly = parts[1]
        normal_embedding_l2 = float(normal["embedding_l2_mean"])
        anomaly_embedding_l2 = float(anomaly["embedding_l2_mean"])
        normal_poincare_l2 = float(normal["poincare_embedding_l2_mean"])
        anomaly_poincare_l2 = float(anomaly["poincare_embedding_l2_mean"])
        rows.append(
            {
                "dataset": dataset,
                "run_id": run_id,
                "head": normal["head"],
                "label": "ratio",
                "label_name": "anomaly_over_normal",
                "num_graphs": "",
                "embedding_l2_mean": anomaly_embedding_l2 / normal_embedding_l2 if normal_embedding_l2 else float("nan"),
                "embedding_l2_std": "",
                "embedding_l2_min": "",
                "embedding_l2_max": "",
                "poincare_embedding_l2_mean": anomaly_poincare_l2 / normal_poincare_l2 if normal_poincare_l2 else float("nan"),
                "poincare_embedding_l2_std": "",
                "best_epoch": normal["best_epoch"],
                "final_c": normal["final_c"],
                "train_size": normal["train_size"],
                "val_size": normal["val_size"],
                "test_size": normal["test_size"],
                "node_count_mean": "",
                "edge_count_mean": "",
            }
        )


def _run_dataset_embedding_norms(
    dataset: str,
    graphs: Sequence[GraphData],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    train, val, test = split_graphs(graphs, seed=args.data_seed, contamination=0.0)
    for run_index, run in enumerate(_main_runs(args.hidden_dim), start=1):
        print(f"{dataset}: training {run['run_id']} for embedding norms", flush=True)
        train_loader, val_loader, test_loader = make_loaders(train, val, test, args.batch_size, args.data_seed)
        trainer_config = TrainerConfig(
            head=str(run["head"]),
            n_features=_n_features(graphs),
            hidden_dim=int(run["hidden_dim"]),
            layers=args.layers,
            encoder_lr=args.encoder_lr,
            curvature_lr=args.curvature_lr,
            weight_decay=args.weight_decay,
            c_init=float(run["c_init"]),
            c_min=args.c_min,
            c_max=args.c_max,
            curvature_gamma=args.curvature_gamma,
            epochs=args.epochs,
            model_seed=args.model_seed + run_index,
            device=args.device,
        )
        trainer, best_epoch = _train_best_svdd(trainer_config, train_loader, val_loader, test_loader)
        rows.extend(
            _embedding_norm_rows(
                dataset=dataset,
                run=run,
                trainer=trainer,
                best_epoch=best_epoch,
                graphs=graphs,
                train=train,
                val=val,
                test=test,
                batch_size=args.batch_size,
                seed=args.data_seed,
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute trained HDFS/HDFS v3 graph-embedding L2 norm summaries.")
    parser.add_argument("--hdfs-source-data", type=Path, default=PROJECT_ROOT.parent / "Logs2Graph-main" / "Data")
    parser.add_argument("--hdfsv3-source-data", type=Path, default=Path(r"D:\data\Downloads\HDFS_v3_TraceBench"))
    parser.add_argument("--output-csv", type=Path, default=PROJECT_ROOT.parent / "results" / "hdfs_hdfsv3_embedding_norms.csv")

    parser.add_argument("--hdfs-num-graphs", type=parse_num_graphs, default=10000)
    parser.add_argument("--hdfs-anomaly-ratio", type=float, default=0.03)
    parser.add_argument("--hdfs-sample-strategy", choices=["random", "head"], default="random")
    parser.add_argument("--hdfs-max-log-lines", type=int, default=None)
    parser.add_argument("--hdfs-stop-after-seen-gap", type=int, default=None)

    parser.add_argument("--hdfsv3-num-graphs", type=parse_num_graphs, default=10000)
    parser.add_argument("--hdfsv3-anomaly-ratio", type=float, default=0.10)
    parser.add_argument("--hdfsv3-sample-strategy", choices=["random", "head"], default="random")
    parser.add_argument("--hdfsv3-hash-dim", type=int, default=128)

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
    parser.add_argument("--curvature-gamma", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()

    output_csv = args.output_csv.resolve()
    cache_dir = output_csv.parent / "embedding_norm_cache"
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    print("loading/building HDFS graphs...", flush=True)
    hdfs_graphs = get_or_build_hdfs_graphs(
        source_data=args.hdfs_source_data.resolve(),
        cache_dir=cache_dir / "hdfs",
        num_graphs=args.hdfs_num_graphs,
        anomaly_ratio=args.hdfs_anomaly_ratio,
        seed=args.seed,
        sample_strategy=args.hdfs_sample_strategy,
        force_rebuild=args.force_rebuild,
        max_log_lines=args.hdfs_max_log_lines,
        stop_after_seen_gap=args.hdfs_stop_after_seen_gap,
    )
    print(f"HDFS graphs: {len(hdfs_graphs):,}", flush=True)

    print("loading/building HDFS v3 graphs...", flush=True)
    hdfsv3_graphs = get_or_build_hdfsv3_graphs(
        source_data=args.hdfsv3_source_data.resolve(),
        cache_dir=cache_dir / "hdfsv3",
        num_graphs=args.hdfsv3_num_graphs,
        anomaly_ratio=args.hdfsv3_anomaly_ratio,
        seed=args.seed,
        sample_strategy=args.hdfsv3_sample_strategy,
        hash_dim=args.hdfsv3_hash_dim,
        force_rebuild=args.force_rebuild,
    )
    print(f"HDFS v3 graphs: {len(hdfsv3_graphs):,}", flush=True)

    rows = _run_dataset_embedding_norms("HDFS", hdfs_graphs, args)
    rows.extend(_run_dataset_embedding_norms("HDFSv3", hdfsv3_graphs, args))
    add_ratio_rows(rows)

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"wrote trained embedding norm summary to {output_csv}", flush=True)


if __name__ == "__main__":
    main()
