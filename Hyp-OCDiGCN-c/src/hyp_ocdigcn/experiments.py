"""Experiment orchestration for HDFS ablations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd
import torch

from .data_hdfs import get_or_build_hdfs_graphs, label_distribution, make_loaders, split_graphs
from .models import GraphData
from .plots import write_all_figures
from .trainer import TrainerConfig, fit_svdd


@dataclass
class ExperimentConfig:
    source_data: Path
    output_dir: Path
    num_graphs: str | int = 100000
    anomaly_ratio: float = 0.03
    sample_strategy: str = "random"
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
    ablation: str = "full"
    include_main: bool = True
    force_rebuild: bool = False
    max_log_lines: int | None = None
    stop_after_seen_gap: int | None = None


def _experiment_grid(config: ExperimentConfig) -> List[Dict[str, object]]:
    main = [
        {"run_id": "main_euclidean", "group": "main", "head": "euclidean", "hidden_dim": config.hidden_dim, "c_init": "", "contamination": 0.0},
        {"run_id": "main_poincare_fixed_c1", "group": "main", "head": "hyp_fixed", "hidden_dim": config.hidden_dim, "c_init": 1.0, "contamination": 0.0},
        {"run_id": "main_poincare_learnable_c1", "group": "main", "head": "hyp_learnable", "hidden_dim": config.hidden_dim, "c_init": 1.0, "contamination": 0.0},
    ]
    if config.ablation in {"quick", "main"}:
        return main if config.include_main else []

    rows = list(main) if config.include_main else []
    for c_init in [0.1, 0.5, 1.0, 2.0, 5.0]:
        rows.append(
            {
                "run_id": f"cinit_fixed_{_format_value(c_init)}",
                "group": "c_init",
                "head": "hyp_fixed",
                "hidden_dim": config.hidden_dim,
                "c_init": c_init,
                "contamination": 0.0,
            }
        )
        rows.append(
            {
                "run_id": f"cinit_learnable_{_format_value(c_init)}",
                "group": "c_init",
                "head": "hyp_learnable",
                "hidden_dim": config.hidden_dim,
                "c_init": c_init,
                "contamination": 0.0,
            }
        )
    for dim in [32, 64, 128, 256]:
        rows.append(
            {"run_id": f"dim_{dim}", "group": "dim", "head": "hyp_fixed", "hidden_dim": dim, "c_init": 1.0, "contamination": 0.0}
        )
    for contamination in [0.0, 0.01, 0.03, 0.05, 0.10]:
        rows.append(
            {
                "run_id": f"contam_{str(contamination).replace('.', 'p')}",
                "group": "contamination",
                "head": "hyp_fixed",
                "hidden_dim": config.hidden_dim,
                "c_init": 1.0,
                "contamination": contamination,
            }
        )
    return rows


def _format_value(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def _write_rows(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=list(fieldnames))
    else:
        for field in fieldnames:
            if field not in df:
                df[field] = ""
        df = df.loc[:, list(fieldnames)]
    df.to_csv(path, index=False, encoding="utf-8")


def _score_rows(graph_ids: List[str], labels: List[int], scores: List[float], threshold: float) -> List[Dict[str, object]]:
    rows = []
    for graph_id, label, score in zip(graph_ids, labels, scores):
        rows.append(
            {
                "graph_id": graph_id,
                "label": int(label),
                "score": float(score),
                "prediction": 1 if score >= threshold else 0,
                "threshold": threshold,
            }
        )
    return rows


def _ablation_summary(runs: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[str, List[Dict[str, object]]] = {}
    for row in runs:
        groups.setdefault(str(row["group"]), []).append(row)
    summary = []
    for group, rows in groups.items():
        best = max(rows, key=lambda r: float(r.get("test_ap", 0.0) or 0.0))
        summary.append(
            {
                "group": group,
                "best_run_id": best["run_id"],
                "best_test_ap": best["test_ap"],
                "best_test_roc_auc": best["test_roc_auc"],
                "num_runs": len(rows),
            }
        )
    return summary


def _n_features(graphs: Sequence[GraphData]) -> int:
    return int(graphs[0].x.size(1))


def run_experiments(config: ExperimentConfig) -> None:
    torch.manual_seed(config.model_seed)
    output_dir = config.output_dir
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    cache_dir = output_dir / "cache"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    graphs = get_or_build_hdfs_graphs(
        source_data=config.source_data,
        cache_dir=cache_dir,
        num_graphs=config.num_graphs,
        anomaly_ratio=config.anomaly_ratio,
        seed=config.seed,
        sample_strategy=config.sample_strategy,
        force_rebuild=config.force_rebuild,
        max_log_lines=config.max_log_lines,
        stop_after_seen_gap=config.stop_after_seen_gap,
    )
    print(f"generated/loaded {len(graphs)} graphs; label distribution {label_distribution(graphs)}", flush=True)

    run_rows: List[Dict[str, object]] = []
    epoch_rows: List[Dict[str, object]] = []
    score_tables: Dict[Tuple[str, str], Tuple[List[int], List[float]]] = {}
    experiments = _experiment_grid(config)
    if not experiments:
        raise ValueError("No experiments selected. Enable include_main or use --ablation full.")

    for run_index, run in enumerate(experiments, start=1):
        run_id = str(run["run_id"])
        print(f"[{run_index}/{len(experiments)}] running {run_id}", flush=True)
        train, val, test = split_graphs(graphs, seed=config.data_seed, contamination=float(run["contamination"]))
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

    _write_rows(tables_dir / "ablation_summary.csv", _ablation_summary(run_rows), SUMMARY_FIELDS)
    write_all_figures(figures_dir, run_rows, epoch_rows, score_tables, include_main_figures=config.include_main)
    print(f"done. results written to {output_dir}", flush=True)


RUN_FIELDS = [
    "run_id",
    "group",
    "head",
    "hidden_dim",
    "c_init",
    "contamination",
    "epochs",
    "batch_size",
    "layers",
    "encoder_lr",
    "curvature_lr",
    "weight_decay",
    "curvature_gamma",
    "best_epoch",
    "final_c",
    "threshold",
    "train_size",
    "val_size",
    "test_size",
    "val_roc_auc",
    "val_ap",
    "val_f1",
    "val_precision",
    "val_recall",
    "test_roc_auc",
    "test_ap",
    "test_f1",
    "test_precision",
    "test_recall",
]

EPOCH_FIELDS = [
    "run_id",
    "group",
    "head",
    "hidden_dim",
    "c_init",
    "contamination",
    "epoch",
    "train_loss",
    "curvature",
    "val_roc_auc",
    "val_ap",
    "val_f1",
    "test_roc_auc",
    "test_ap",
    "test_f1",
    "threshold",
]

SUMMARY_FIELDS = ["group", "best_run_id", "best_test_ap", "best_test_roc_auc", "num_runs"]
