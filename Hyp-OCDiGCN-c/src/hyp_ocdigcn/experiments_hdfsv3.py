"""Main HDFS v3 TraceBench experiments with the Hyp-OCDiGCN-c trainer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from .data_hdfsv3 import get_or_build_hdfsv3_graphs, label_distribution, make_loaders, split_graphs
from .experiments import EPOCH_FIELDS, RUN_FIELDS, SUMMARY_FIELDS, _ablation_summary, _score_rows, _write_rows
from .models import GraphData
from .plots import write_all_figures
from .trainer import TrainerConfig, fit_svdd


SPLIT_AUDIT_FIELDS = [
    "run_id",
    "train_size",
    "train_normal",
    "train_anomaly",
    "val_size",
    "val_normal",
    "val_anomaly",
    "test_size",
    "test_normal",
    "test_anomaly",
    "train_val_overlap",
    "train_test_overlap",
    "val_test_overlap",
]

MAIN_FIGURE_PREFIXES = (
    "ablation_",
    "train_loss_cinit",
    "train_loss_dim",
    "train_loss_contam",
    "val_ap_cinit",
    "val_ap_dim",
    "val_ap_contam",
    "val_roc_auc_cinit",
    "val_roc_auc_dim",
    "val_roc_auc_contam",
)


@dataclass
class HDFSv3ExperimentConfig:
    source_data: Path
    output_dir: Path
    num_graphs: str | int = 10000
    anomaly_ratio: float = 0.10
    sample_strategy: str = "random"
    hash_dim: int = 128
    seed: int = 421
    data_seed: int = 421
    model_seed: int = 0
    epochs: int = 150
    batch_size: int = 64
    hidden_dim: int = 128
    layers: int = 2
    encoder_lr: float = 1e-3
    curvature_lr: float = 1e-4
    weight_decay: float = 1e-4
    c_min: float = 0.05
    c_max: float = 5.0
    c_init: float = 1.0
    curvature_gamma: float = 1e-4
    device: str = "cpu"
    force_rebuild: bool = False


def _main_grid(config: HDFSv3ExperimentConfig) -> List[Dict[str, object]]:
    return [
        {"run_id": "main_euclidean", "group": "main", "head": "euclidean", "hidden_dim": config.hidden_dim, "c_init": "", "contamination": 0.0},
        {"run_id": "main_poincare_fixed_c1", "group": "main", "head": "hyp_fixed", "hidden_dim": config.hidden_dim, "c_init": 1.0, "contamination": 0.0},
        {"run_id": "main_poincare_learnable_c1", "group": "main", "head": "hyp_learnable", "hidden_dim": config.hidden_dim, "c_init": 1.0, "contamination": 0.0},
    ]


def _n_features(graphs: Sequence[GraphData]) -> int:
    return int(graphs[0].x.size(1))


def _count_labels(graphs: Sequence[GraphData], label: int) -> int:
    return sum(1 for graph in graphs if graph.label == label)


def _split_audit_row(run_id: str, train: Sequence[GraphData], val: Sequence[GraphData], test: Sequence[GraphData]) -> Dict[str, object]:
    train_ids = {graph.graph_id for graph in train}
    val_ids = {graph.graph_id for graph in val}
    test_ids = {graph.graph_id for graph in test}
    return {
        "run_id": run_id,
        "train_size": len(train),
        "train_normal": _count_labels(train, 0),
        "train_anomaly": _count_labels(train, 1),
        "val_size": len(val),
        "val_normal": _count_labels(val, 0),
        "val_anomaly": _count_labels(val, 1),
        "test_size": len(test),
        "test_normal": _count_labels(test, 0),
        "test_anomaly": _count_labels(test, 1),
        "train_val_overlap": len(train_ids & val_ids),
        "train_test_overlap": len(train_ids & test_ids),
        "val_test_overlap": len(val_ids & test_ids),
    }


def _remove_ablation_placeholders(figures_dir: Path) -> None:
    for path in figures_dir.iterdir():
        if any(path.stem.startswith(prefix) for prefix in MAIN_FIGURE_PREFIXES):
            path.unlink()


def run_hdfsv3_main_experiments(config: HDFSv3ExperimentConfig) -> None:
    torch.manual_seed(config.model_seed)
    output_dir = config.output_dir
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    cache_dir = output_dir / "cache"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    graphs = get_or_build_hdfsv3_graphs(
        source_data=config.source_data,
        cache_dir=cache_dir,
        num_graphs=config.num_graphs,
        anomaly_ratio=config.anomaly_ratio,
        seed=config.seed,
        sample_strategy=config.sample_strategy,
        hash_dim=config.hash_dim,
        force_rebuild=config.force_rebuild,
    )
    print(f"generated/loaded {len(graphs)} HDFS v3 graphs; label distribution {label_distribution(graphs)}", flush=True)

    run_rows: List[Dict[str, object]] = []
    epoch_rows: List[Dict[str, object]] = []
    split_audit_rows: List[Dict[str, object]] = []
    score_tables: Dict[Tuple[str, str], Tuple[List[int], List[float]]] = {}
    experiments = _main_grid(config)

    for run_index, run in enumerate(experiments, start=1):
        run_id = str(run["run_id"])
        print(f"[{run_index}/{len(experiments)}] running HDFS v3 {run_id}", flush=True)
        train, val, test = split_graphs(graphs, seed=config.data_seed, contamination=0.0)
        split_audit_rows.append(_split_audit_row(run_id, train, val, test))
        train_loader, val_loader, test_loader = make_loaders(train, val, test, config.batch_size, config.data_seed)

        c_init = float(run["c_init"]) if run["c_init"] != "" else config.c_init
        trainer_config = TrainerConfig(
            head=str(run["head"]),
            n_features=_n_features(graphs),
            hidden_dim=int(run["hidden_dim"]),
            layers=config.layers,
            encoder_lr=config.encoder_lr,
            curvature_lr=config.curvature_lr,
            weight_decay=config.weight_decay,
            c_init=c_init,
            c_min=config.c_min,
            c_max=config.c_max,
            curvature_gamma=config.curvature_gamma,
            epochs=config.epochs,
            model_seed=config.model_seed + run_index,
            device=config.device,
        )
        result = fit_svdd(trainer_config, train_loader, val_loader, test_loader)
        val_metrics = result["val_metrics"]
        test_metrics = result["test_metrics"]
        row = {
            **run,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "layers": config.layers,
            "encoder_lr": config.encoder_lr,
            "curvature_lr": config.curvature_lr,
            "weight_decay": config.weight_decay,
            "curvature_gamma": config.curvature_gamma,
            "best_epoch": result["best_epoch"],
            "final_c": result["final_c"],
            "threshold": result["threshold"],
            "train_size": len(train),
            "val_size": len(val),
            "test_size": len(test),
            "val_roc_auc": val_metrics["roc_auc"],
            "val_ap": val_metrics["ap"],
            "val_f1": val_metrics["f1"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_ap": test_metrics["ap"],
            "test_f1": test_metrics["f1"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
        }
        run_rows.append(row)

        for epoch_row in result["epochs"]:
            epoch_rows.append({"run_id": run_id, **run, **epoch_row})

        val_ids, val_labels, val_scores = result["val_scores"]
        test_ids, test_labels, test_scores = result["test_scores"]
        score_tables[(run_id, "val")] = (val_labels, val_scores)
        score_tables[(run_id, "test")] = (test_labels, test_scores)
        _write_rows(
            tables_dir / f"scores_{run_id}_val.csv",
            _score_rows(val_ids, val_labels, val_scores, float(result["threshold"])),
            ["graph_id", "label", "score", "prediction", "threshold"],
        )
        _write_rows(
            tables_dir / f"scores_{run_id}_test.csv",
            _score_rows(test_ids, test_labels, test_scores, float(result["threshold"])),
            ["graph_id", "label", "score", "prediction", "threshold"],
        )
        _write_rows(tables_dir / "runs.csv", run_rows, RUN_FIELDS)
        _write_rows(tables_dir / "epochs.csv", epoch_rows, EPOCH_FIELDS)
        _write_rows(tables_dir / "split_audit.csv", split_audit_rows, SPLIT_AUDIT_FIELDS)

    _write_rows(tables_dir / "ablation_summary.csv", _ablation_summary(run_rows), SUMMARY_FIELDS)
    write_all_figures(figures_dir, run_rows, epoch_rows, score_tables)
    _remove_ablation_placeholders(figures_dir)
    print(f"done. HDFS v3 main results written to {output_dir}", flush=True)
