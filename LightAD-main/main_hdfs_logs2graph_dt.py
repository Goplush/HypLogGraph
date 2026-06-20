"""Decision Tree baseline on Logs2Graph HDFS data.

This script adapts LightAD's HDFS Decision Tree setting to the structured HDFS
files bundled with Logs2Graph. It reads the first N rows of
`HDFS.log_structured.csv`, aggregates EventTemplate counts by block id, uses the
LightAD-style random 80/20 train/test split, and writes metrics in the same
table layout used by Hyp-OCDiGCN-c.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str((Path(__file__).resolve().parent / ".matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


BLOCK_RE = re.compile(r"blk_[-]?\d+")
STYLE_COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563"]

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
    "train_time",
    "infer_time",
    "feature_dim",
    "source_rows",
    "split_id",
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
    "val_precision",
    "val_recall",
    "test_roc_auc",
    "test_ap",
    "test_f1",
    "test_precision",
    "test_recall",
    "threshold",
]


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


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    if path.suffix.lower() == ".svg":
        fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def _write_plot_csv(path: Path, rows: Sequence[Dict[str, object]], columns: Sequence[str]) -> None:
    csv_path = path.with_suffix(".csv")
    if rows:
        df = pd.DataFrame(rows)
        for column in columns:
            if column not in df:
                df[column] = ""
        df = df.loc[:, list(columns)]
    else:
        df = pd.DataFrame([{"status": "no_data"}])
    df.to_csv(csv_path, index=False, encoding="utf-8")


def _empty_figure(path: Path, title: str) -> None:
    _write_plot_csv(path, [], ["status"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.set_title(title)
    ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()
    _save_figure(fig, path)


def _line_chart(
    path: Path,
    series: Dict[str, Sequence[Tuple[float, float]]],
    title: str,
    x_label: str,
    y_label: str,
    x_bounds: Tuple[float, float] | None = None,
    y_bounds: Tuple[float, float] | None = None,
) -> None:
    valid = {
        name: [(float(x_value), float(y_value)) for x_value, y_value in points if pd.notna(x_value) and pd.notna(y_value)]
        for name, points in series.items()
    }
    valid = {name: points for name, points in valid.items() if points}
    if not valid:
        _empty_figure(path, title)
        return

    csv_rows = []
    for name, points in valid.items():
        for x_value, y_value in points:
            csv_rows.append({"series": name, "x": x_value, "y": y_value, "x_label": x_label, "y_label": y_label})
    _write_plot_csv(path, csv_rows, ["series", "x", "y", "x_label", "y_label"])

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for idx, (name, points) in enumerate(valid.items()):
        xs, ys = zip(*points)
        ax.plot(xs, ys, linewidth=1.9, color=STYLE_COLORS[idx % len(STYLE_COLORS)], label=name)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if x_bounds is not None:
        ax.set_xlim(*x_bounds)
    if y_bounds is not None:
        ax.set_ylim(*y_bounds)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend(frameon=False, fontsize=8)
    _save_figure(fig, path)


def _bar_chart(path: Path, rows: Sequence[Dict[str, object]], title: str, metrics: Sequence[str]) -> None:
    df = pd.DataFrame(rows)
    if df.empty:
        _empty_figure(path, title)
        return

    for metric in metrics:
        df[metric] = pd.to_numeric(df.get(metric), errors="coerce")
    df = df.dropna(subset=list(metrics), how="all")
    if df.empty:
        _empty_figure(path, title)
        return

    csv_columns = ["run_id", "split_id", *metrics]
    _write_plot_csv(path, df.to_dict("records"), csv_columns)

    labels = df["split_id"].astype(str).tolist() if "split_id" in df else df["run_id"].astype(str).tolist()
    x_positions = np.arange(len(df))
    width = 0.78 / max(len(metrics), 1)

    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    for idx, metric in enumerate(metrics):
        offsets = x_positions + (idx - (len(metrics) - 1) / 2) * width
        ax.bar(offsets, df[metric].astype(float), width=width, label=metric, color=STYLE_COLORS[idx % len(STYLE_COLORS)])
    ax.set_title(title)
    ax.set_xlabel("split")
    ax.set_ylabel("score")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend(frameon=False)
    _save_figure(fig, path)


def _validation_pr_epoch_points(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    df = pd.DataFrame(rows)
    if df.empty:
        _empty_figure(path, "LightAD DT Validation Precision-Recall by Epoch")
        return

    for field in ["epoch", "max_depth", "val_precision", "val_recall", "val_ap", "val_roc_auc", "val_f1", "threshold"]:
        df[field] = pd.to_numeric(df.get(field), errors="coerce")
    df = df.dropna(subset=["epoch", "val_precision", "val_recall"])
    if df.empty:
        _empty_figure(path, "LightAD DT Validation Precision-Recall by Epoch")
        return

    csv_columns = [
        "run_id",
        "split_id",
        "epoch",
        "max_depth",
        "val_recall",
        "val_precision",
        "val_ap",
        "val_roc_auc",
        "val_f1",
        "threshold",
    ]
    _write_plot_csv(path, df.to_dict("records"), csv_columns)

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    scatter = ax.scatter(
        df["val_recall"],
        df["val_precision"],
        c=df["epoch"],
        cmap="viridis",
        s=48,
        edgecolors="white",
        linewidths=0.7,
        alpha=0.9,
    )
    for _, row in df.iterrows():
        ax.annotate(
            str(int(row["epoch"])),
            (float(row["val_recall"]), float(row["val_precision"])),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            alpha=0.75,
        )
    ax.set_title("LightAD DT Validation Precision-Recall by Epoch")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    fig.colorbar(scatter, ax=ax, label="epoch")
    _save_figure(fig, path)


def _curves_from_scores(
    score_tables: Sequence[Dict[str, object]],
    curve_name: str,
) -> Dict[str, List[Tuple[float, float]]]:
    series: Dict[str, List[Tuple[float, float]]] = {}
    for table in score_tables:
        run_id = str(table["run_id"])
        labels = np.asarray(table["labels"], dtype=np.int64)
        scores = np.asarray(table["scores"], dtype=np.float64)
        if curve_name == "roc":
            if len(set(labels.tolist())) < 2:
                continue
            xs, ys, _ = roc_curve(labels, scores)
        elif curve_name == "pr":
            if int(np.sum(labels)) == 0:
                continue
            ys, xs, _ = precision_recall_curve(labels, scores)
        else:
            raise ValueError(f"unknown curve type: {curve_name}")
        series[run_id] = list(zip(xs.astype(float).tolist(), ys.astype(float).tolist()))
    return series


def _score_distribution(path: Path, score_tables: Sequence[Dict[str, object]]) -> None:
    bins = np.linspace(0.0, 1.0, 21)
    csv_rows = []
    plot_rows = []
    for table in score_tables:
        run_id = str(table["run_id"])
        labels = np.asarray(table["labels"], dtype=np.int64)
        scores = np.asarray(table["scores"], dtype=np.float64)
        for label_value, label_name in [(0, "normal"), (1, "anomaly")]:
            subset = scores[labels == label_value]
            counts, edges = np.histogram(subset, bins=bins)
            for count, left, right in zip(counts.tolist(), edges[:-1].tolist(), edges[1:].tolist()):
                csv_rows.append(
                    {
                        "run_id": run_id,
                        "label": label_name,
                        "bin_left": float(left),
                        "bin_right": float(right),
                        "count": int(count),
                    }
                )
                plot_rows.append((run_id, label_name, float((left + right) / 2.0), int(count)))

    if not csv_rows:
        _empty_figure(path, "LightAD DT Score Distribution")
        return

    _write_plot_csv(path, csv_rows, ["run_id", "label", "bin_left", "bin_right", "count"])
    df = pd.DataFrame(plot_rows, columns=["run_id", "label", "bin_mid", "count"])
    grouped = df.groupby(["label", "bin_mid"], as_index=False)["count"].mean()

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for idx, label_name in enumerate(["normal", "anomaly"]):
        part = grouped[grouped["label"] == label_name].sort_values("bin_mid")
        if part.empty:
            continue
        ax.plot(
            part["bin_mid"],
            part["count"],
            marker="o",
            markersize=3.2,
            linewidth=1.9,
            color=STYLE_COLORS[idx % len(STYLE_COLORS)],
            label=label_name,
        )
    ax.set_title("LightAD DT Score Distribution")
    ax.set_xlabel("anomaly score")
    ax.set_ylabel("mean count per split")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend(frameon=False)
    _save_figure(fig, path)


def write_lightad_figures(
    figures_dir: Path,
    run_rows: Sequence[Dict[str, object]],
    all_run_rows: Sequence[Dict[str, object]],
    score_tables: Sequence[Dict[str, object]],
    val_epoch_rows: Sequence[Dict[str, object]],
    val_epoch_score_tables: Sequence[Dict[str, object]],
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    _line_chart(
        figures_dir / "roc_lightad_dt_test.svg",
        _curves_from_scores(score_tables, "roc"),
        "LightAD DT Test ROC",
        "FPR",
        "TPR",
        (0.0, 1.0),
        (0.0, 1.0),
    )
    _line_chart(
        figures_dir / "pr_lightad_dt_test.svg",
        _curves_from_scores(score_tables, "pr"),
        "LightAD DT Test PR",
        "Recall",
        "Precision",
        (0.0, 1.0),
        (0.0, 1.0),
    )
    _bar_chart(
        figures_dir / "metrics_lightad_dt.svg",
        all_run_rows,
        "LightAD DT Test Metrics",
        ["test_roc_auc", "test_ap", "test_f1"],
    )
    _bar_chart(
        figures_dir / "precision_recall_lightad_dt.svg",
        all_run_rows,
        "LightAD DT Precision and Recall",
        ["test_precision", "test_recall"],
    )
    _score_distribution(figures_dir / "score_distribution_lightad_dt.svg", score_tables)
    _validation_pr_epoch_points(figures_dir / "val_epoch_precision_recall_lightad_dt.svg", val_epoch_rows)
    _line_chart(
        figures_dir / "roc_lightad_dt_val_epochs.svg",
        _curves_from_scores(val_epoch_score_tables, "roc"),
        "LightAD DT Validation ROC by Epoch",
        "FPR",
        "TPR",
        (0.0, 1.0),
        (0.0, 1.0),
    )
    epoch_roc_series = defaultdict(list)
    for row in val_epoch_rows:
        epoch = pd.to_numeric(pd.Series([row.get("epoch")]), errors="coerce").iloc[0]
        roc_auc = pd.to_numeric(pd.Series([row.get("val_roc_auc")]), errors="coerce").iloc[0]
        if pd.notna(epoch) and pd.notna(roc_auc):
            epoch_roc_series[str(row.get("run_id"))].append((float(epoch), float(roc_auc)))
    _line_chart(
        figures_dir / "val_roc_auc_by_epoch_lightad_dt.svg",
        dict(epoch_roc_series),
        "LightAD DT Validation ROC-AUC by Epoch",
        "epoch",
        "validation ROC-AUC",
        y_bounds=(0.0, 1.0),
    )

def load_labels(label_path: Path) -> Dict[str, int]:
    labels: Dict[str, int] = {}
    with label_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            block_id = row["BlockId"].strip()
            labels[block_id] = 1 if row["Label"].strip().lower() == "anomaly" else 0
    return labels


def build_features_from_logs2graph_hdfs(
    source_data: Path,
    max_lines: int,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], int]:
    hdfs_dir = source_data / "HDFS"
    structured_path = hdfs_dir / "HDFS.log_structured.csv"
    label_path = hdfs_dir / "anomaly_label.csv"
    if not structured_path.exists():
        raise FileNotFoundError(f"Missing structured HDFS csv: {structured_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"Missing HDFS labels: {label_path}")

    label_by_block = load_labels(label_path)
    event_to_idx: Dict[str, int] = {}
    block_counts: Dict[str, Counter[int]] = defaultdict(Counter)
    scanned = 0

    with structured_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for scanned, row in enumerate(reader, start=1):
            if scanned > max_lines:
                scanned -= 1
                break
            match = BLOCK_RE.search(row.get("ParameterList", ""))
            if not match:
                continue
            block_id = match.group(0)
            if block_id not in label_by_block:
                continue
            event = row.get("EventTemplate", "")
            if not event:
                continue
            if event not in event_to_idx:
                event_to_idx[event] = len(event_to_idx)
            block_counts[block_id][event_to_idx[event]] += 1

            if scanned % 1_000_000 == 0:
                print(
                    f"scanned {scanned:,} HDFS rows; collected {len(block_counts):,} blocks; "
                    f"event types={len(event_to_idx):,}",
                    flush=True,
                )

    graph_ids = sorted(block_counts.keys())
    x = np.zeros((len(graph_ids), len(event_to_idx)), dtype=np.float32)
    y = np.zeros((len(graph_ids),), dtype=np.int64)
    for row_idx, block_id in enumerate(graph_ids):
        y[row_idx] = label_by_block[block_id]
        for col_idx, count in block_counts[block_id].items():
            x[row_idx, col_idx] = count

    vocab = [event for event, _ in sorted(event_to_idx.items(), key=lambda item: item[1])]
    return x, y, graph_ids, vocab, scanned


def save_feature_cache(path: Path, x: np.ndarray, y: np.ndarray, graph_ids: List[str], vocab: List[str], source_rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x=x,
        y=y,
        graph_ids=np.array(graph_ids, dtype=object),
        vocab=np.array(vocab, dtype=object),
        source_rows=np.array([source_rows], dtype=np.int64),
    )
    path.with_suffix(".vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")


def load_feature_cache(path: Path) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], int]:
    data = np.load(path, allow_pickle=True)
    return (
        data["x"].astype(np.float32),
        data["y"].astype(np.int64),
        [str(v) for v in data["graph_ids"].tolist()],
        [str(v) for v in data["vocab"].tolist()],
        int(data["source_rows"][0]),
    )


def get_features(source_data: Path, output_dir: Path, max_lines: int, force_rebuild: bool) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], int]:
    cache_path = output_dir / "cache" / f"lightad_hdfs_first_{max_lines}.npz"
    if cache_path.exists() and not force_rebuild:
        print(f"loading cached LightAD features from {cache_path}", flush=True)
        return load_feature_cache(cache_path)
    print(f"building LightAD DT features from first {max_lines:,} Logs2Graph HDFS rows", flush=True)
    x, y, graph_ids, vocab, source_rows = build_features_from_logs2graph_hdfs(source_data, max_lines)
    save_feature_cache(cache_path, x, y, graph_ids, vocab, source_rows)
    return x, y, graph_ids, vocab, source_rows


def positive_scores(model: DecisionTreeClassifier, x_test: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(x_test)
    classes = list(model.classes_)
    if 1 in classes:
        return proba[:, classes.index(1)]
    return np.zeros((x_test.shape[0],), dtype=np.float32)


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        pos_label=1,
        average="binary",
        zero_division=0,
    )
    roc_auc = roc_auc_score(y_true, y_score) if len(set(y_true.tolist())) > 1 else float("nan")
    ap = average_precision_score(y_true, y_score) if int(np.sum(y_true)) > 0 else float("nan")
    return {
        "roc_auc": float(roc_auc),
        "ap": float(ap),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
    }


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, Dict[str, float]]:
    candidates = np.unique(y_score.astype(np.float64))
    if candidates.size == 0:
        threshold = 0.5
        predictions = np.zeros_like(y_true, dtype=np.int64)
        return threshold, binary_metrics(y_true, predictions, y_score)

    best_threshold = float(candidates[0])
    best_metrics: Dict[str, float] | None = None
    best_f1 = -1.0
    for threshold in candidates.tolist():
        predictions = (y_score >= threshold).astype(np.int64)
        metrics = binary_metrics(y_true, predictions, y_score)
        f1 = metrics["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
            best_metrics = metrics

    assert best_metrics is not None
    return best_threshold, best_metrics


def score_rows(graph_ids: Sequence[str], labels: np.ndarray, scores: np.ndarray, threshold: float) -> List[Dict[str, object]]:
    rows = []
    for graph_id, label, score in zip(graph_ids, labels.tolist(), scores.tolist()):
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


def aggregate_mean_row(rows: Sequence[Dict[str, object]], run_id: str) -> Dict[str, object]:
    numeric_fields = [
        "best_epoch",
        "threshold",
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
        "train_time",
        "infer_time",
        "train_size",
        "val_size",
        "test_size",
        "feature_dim",
        "source_rows",
    ]
    out = {
        "run_id": run_id,
        "group": "lightad_dt",
        "head": "decision_tree",
        "split_id": "mean",
    }
    for field in numeric_fields:
        values = pd.to_numeric(pd.Series([row.get(field) for row in rows]), errors="coerce")
        out[field] = float(values.mean()) if not values.dropna().empty else ""
    return out


def split_audit_row(
    run_id: str,
    split_id: int,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    ids_train: Sequence[str],
    ids_val: Sequence[str],
    ids_test: Sequence[str],
) -> Dict[str, object]:
    train_ids = set(ids_train)
    val_ids = set(ids_val)
    test_ids = set(ids_test)
    return {
        "run_id": run_id,
        "split_id": split_id,
        "train_size": len(y_train),
        "train_normal": int((y_train == 0).sum()),
        "train_anomaly": int((y_train == 1).sum()),
        "val_size": len(y_val),
        "val_normal": int((y_val == 0).sum()),
        "val_anomaly": int((y_val == 1).sum()),
        "test_size": len(y_test),
        "test_normal": int((y_test == 0).sum()),
        "test_anomaly": int((y_test == 1).sum()),
        "train_val_overlap": len(train_ids & val_ids),
        "train_test_overlap": len(train_ids & test_ids),
        "val_test_overlap": len(val_ids & test_ids),
    }


def run_lightad_dt(args: argparse.Namespace) -> None:
    source_data = args.source_data.resolve()
    output_dir = args.output_dir.resolve()
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("--train-ratio must be in (0, 1)")
    if not 0.0 < args.val_ratio < args.train_ratio:
        raise ValueError("--val-ratio must be in (0, train_ratio)")
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")

    x, y, graph_ids, vocab, source_rows = get_features(source_data, output_dir, args.max_lines, args.force_rebuild)
    print(
        f"feature matrix: {x.shape[0]:,} blocks x {x.shape[1]:,} event-count features; "
        f"anomalies={int(y.sum()):,}; normals={int((y == 0).sum()):,}",
        flush=True,
    )

    run_rows: List[Dict[str, object]] = []
    epoch_rows: List[Dict[str, object]] = []
    plot_score_tables: List[Dict[str, object]] = []
    val_epoch_rows: List[Dict[str, object]] = []
    val_epoch_score_tables: List[Dict[str, object]] = []
    split_audit_rows: List[Dict[str, object]] = []
    score_fieldnames = ["graph_id", "label", "score", "prediction", "threshold"]

    for split_id in range(args.times):
        run_id = f"lightad_dt_hdfs10m_split{split_id}"
        x_train_pool, x_test, y_train_pool, y_test, ids_train_pool, ids_test = train_test_split(
            x,
            y,
            graph_ids,
            test_size=1.0 - args.train_ratio,
            random_state=args.seed + split_id,
            shuffle=True,
        )

        val_fraction = args.val_ratio / args.train_ratio
        x_train, x_val, y_train, y_val, ids_train, ids_val = train_test_split(
            x_train_pool,
            y_train_pool,
            ids_train_pool,
            test_size=val_fraction,
            random_state=args.seed + split_id + 10_000,
            shuffle=True,
        )
        split_audit_rows.append(split_audit_row(run_id, split_id, y_train, y_val, y_test, ids_train, ids_val, ids_test))

        best_record: Dict[str, object] | None = None
        best_selection_score = -float("inf")
        total_train_time = 0.0
        total_infer_time = 0.0

        for epoch in range(1, args.epochs + 1):
            model = DecisionTreeClassifier(max_depth=epoch, random_state=args.seed + split_id)
            start = time.time()
            model.fit(x_train, y_train)
            total_train_time += time.time() - start

            start = time.time()
            val_scores = positive_scores(model, x_val)
            threshold, val_metrics = best_f1_threshold(y_val, val_scores)
            val_predictions = (val_scores >= threshold).astype(np.int64)
            val_metrics = binary_metrics(y_val, val_predictions, val_scores)

            test_scores_epoch = positive_scores(model, x_test)
            test_predictions_epoch = (test_scores_epoch >= threshold).astype(np.int64)
            test_metrics_epoch = binary_metrics(y_test, test_predictions_epoch, test_scores_epoch)
            total_infer_time += time.time() - start

            val_epoch_rows.append(
                {
                    "run_id": run_id,
                    "split_id": split_id,
                    "epoch": epoch,
                    "max_depth": epoch,
                    "val_recall": val_metrics["recall"],
                    "val_precision": val_metrics["precision"],
                    "val_ap": val_metrics["ap"],
                    "val_roc_auc": val_metrics["roc_auc"],
                    "val_f1": val_metrics["f1"],
                    "threshold": threshold,
                }
            )
            val_epoch_score_tables.append(
                {
                    "run_id": f"{run_id}_epoch{epoch}",
                    "labels": y_val.copy(),
                    "scores": val_scores.copy(),
                }
            )
            epoch_rows.append(
                {
                    "run_id": run_id,
                    "group": "lightad_dt",
                    "head": "decision_tree",
                    "hidden_dim": "",
                    "c_init": "",
                    "contamination": "",
                    "epoch": epoch,
                    "train_loss": "",
                    "curvature": "",
                    "val_roc_auc": val_metrics["roc_auc"],
                    "val_ap": val_metrics["ap"],
                    "val_f1": val_metrics["f1"],
                    "val_precision": val_metrics["precision"],
                    "val_recall": val_metrics["recall"],
                    "test_roc_auc": test_metrics_epoch["roc_auc"],
                    "test_ap": test_metrics_epoch["ap"],
                    "test_f1": test_metrics_epoch["f1"],
                    "test_precision": test_metrics_epoch["precision"],
                    "test_recall": test_metrics_epoch["recall"],
                    "threshold": threshold,
                }
            )

            selection_score = val_metrics["ap"] if pd.notna(val_metrics["ap"]) else -float("inf")
            if best_record is None or selection_score > best_selection_score:
                best_selection_score = float(selection_score)
                best_record = {
                    "epoch": epoch,
                    "model": model,
                    "threshold": threshold,
                    "val_scores": val_scores,
                    "val_metrics": val_metrics,
                    "test_scores": test_scores_epoch,
                    "test_metrics": test_metrics_epoch,
                }

        if best_record is None:
            raise RuntimeError(f"no valid DT epoch was trained for {run_id}")

        threshold = float(best_record["threshold"])
        val_scores_best = np.asarray(best_record["val_scores"], dtype=np.float64)
        test_scores_best = np.asarray(best_record["test_scores"], dtype=np.float64)
        val_metrics_best = best_record["val_metrics"]
        test_metrics_best = best_record["test_metrics"]
        plot_score_tables.append({"run_id": run_id, "labels": y_test.copy(), "scores": test_scores_best.copy()})

        row = {
            "run_id": run_id,
            "group": "lightad_dt",
            "head": "decision_tree",
            "hidden_dim": "",
            "c_init": "",
            "contamination": "",
            "epochs": args.epochs,
            "batch_size": "",
            "layers": "",
            "encoder_lr": "",
            "curvature_lr": "",
            "weight_decay": "",
            "curvature_gamma": "",
            "best_epoch": int(best_record["epoch"]),
            "final_c": "",
            "threshold": threshold,
            "train_size": len(y_train),
            "val_size": len(y_val),
            "test_size": len(y_test),
            "val_roc_auc": val_metrics_best["roc_auc"],
            "val_ap": val_metrics_best["ap"],
            "val_f1": val_metrics_best["f1"],
            "val_precision": val_metrics_best["precision"],
            "val_recall": val_metrics_best["recall"],
            "test_roc_auc": test_metrics_best["roc_auc"],
            "test_ap": test_metrics_best["ap"],
            "test_f1": test_metrics_best["f1"],
            "test_precision": test_metrics_best["precision"],
            "test_recall": test_metrics_best["recall"],
            "train_time": total_train_time,
            "infer_time": total_infer_time,
            "feature_dim": x.shape[1],
            "source_rows": source_rows,
            "split_id": split_id,
        }
        run_rows.append(row)

        _write_rows(
            tables_dir / f"scores_{run_id}_val.csv",
            score_rows(ids_val, y_val, val_scores_best, threshold),
            score_fieldnames,
        )
        _write_rows(
            tables_dir / f"scores_{run_id}_test.csv",
            score_rows(ids_test, y_test, test_scores_best, threshold),
            score_fieldnames,
        )
        print(
            f"[{split_id + 1}/{args.times}] {run_id}: "
            f"best_epoch={int(best_record['epoch'])}, val_ap={val_metrics_best['ap']:.6f}, "
            f"test_ap={test_metrics_best['ap']:.6f}, test_roc_auc={test_metrics_best['roc_auc']:.6f}, "
            f"test_f1={test_metrics_best['f1']:.6f}",
            flush=True,
        )

    mean_row = aggregate_mean_row(run_rows, "lightad_dt_hdfs10m_mean")
    all_run_rows = [mean_row, *run_rows]
    _write_rows(tables_dir / "runs.csv", all_run_rows, RUN_FIELDS)
    _write_rows(tables_dir / "epochs.csv", epoch_rows, EPOCH_FIELDS)
    _write_rows(
        tables_dir / "split_audit.csv",
        split_audit_rows,
        [
            "run_id",
            "split_id",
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
        ],
    )
    write_lightad_figures(
        output_dir / "figures",
        run_rows,
        all_run_rows,
        plot_score_tables,
        val_epoch_rows,
        val_epoch_score_tables,
    )
    _write_rows(
        tables_dir / "ablation_summary.csv",
        [
            {
                "group": "lightad_dt",
                "best_run_id": "lightad_dt_hdfs10m_mean",
                "best_test_ap": mean_row["test_ap"],
                "best_test_roc_auc": mean_row["test_roc_auc"],
                "num_runs": len(run_rows),
                "mean_test_f1": mean_row["test_f1"],
                "mean_test_precision": mean_row["test_precision"],
                "mean_test_recall": mean_row["test_recall"],
            }
        ],
        [
            "group",
            "best_run_id",
            "best_test_ap",
            "best_test_roc_auc",
            "num_runs",
            "mean_test_f1",
            "mean_test_precision",
            "mean_test_recall",
        ],
    )
    pd.DataFrame({"feature_index": range(len(vocab)), "event_template": vocab}).to_csv(
        tables_dir / "feature_vocab.csv",
        index=False,
        encoding="utf-8",
    )
    print(f"done. LightAD DT comparison results written to {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LightAD Decision Tree on Logs2Graph HDFS.")
    parser.add_argument("--source-data", type=Path, default=Path("../Logs2Graph-main/Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("../results/lightad_dt_hdfs10m"))
    parser.add_argument("--max-lines", type=int, default=10_000_000)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--times", type=int, default=5)
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--force-rebuild", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_lightad_dt(parse_args())
