"""Matplotlib plotting utilities for experiment outputs."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .metrics import pr_curve, roc_curve


STYLE_COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563"]

EPOCH_FIGURE_GROUPS = [
    ("main_euclidean", "main_euclidean", "main_euclidean"),
    ("main_poincare_fixed_c1", "main_poincare_fixed_c1", "main_poincare_fixed_c1"),
    ("main_poincare_learnable_c1", "main_poincare_learnable_c1", "main_poincare_learnable_c1"),
    ("cinit", "c_init", "cinit_fixed_* / cinit_learnable_*"),
    ("dim", "dim", "dim_*"),
    ("contam", "contamination", "contam_*"),
]


def _save(fig: plt.Figure, path: Path) -> None:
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


def _remove_figure_pair(path: Path) -> None:
    for suffix in {path.suffix, ".png", ".csv"}:
        target = path.with_suffix(suffix)
        if target.exists():
            target.unlink()


def _empty_figure(path: Path, title: str) -> None:
    _write_plot_csv(path, [], ["status"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.set_title(title)
    ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()
    _save(fig, path)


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
        name: [(float(x), float(y)) for x, y in points if pd.notna(x) and pd.notna(y)]
        for name, points in series.items()
    }
    valid = {name: points for name, points in valid.items() if points}
    if not valid:
        _empty_figure(path, title)
        return

    csv_rows = []
    for name, points in valid.items():
        for x_value, y_value in sorted(points, key=lambda item: item[0]):
            csv_rows.append({"series": name, "x": x_value, "y": y_value, "x_label": x_label, "y_label": y_label})
    _write_plot_csv(path, csv_rows, ["series", "x", "y", "x_label", "y_label"])

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for idx, (name, points) in enumerate(valid.items()):
        points = sorted(points, key=lambda item: item[0])
        xs, ys = zip(*points)
        ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.9, color=STYLE_COLORS[idx % len(STYLE_COLORS)], label=name)

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if x_bounds is not None:
        ax.set_xlim(*x_bounds)
    if y_bounds is not None:
        ax.set_ylim(*y_bounds)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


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

    csv_columns = ["run_id", "group", "head", "hidden_dim", "c_init", "contamination", *metrics]
    csv_columns = [column for column in csv_columns if column in df.columns]
    _write_plot_csv(path, df.to_dict("records"), csv_columns)

    labels = df["run_id"].astype(str).tolist()
    x = range(len(df))
    width = 0.78 / max(len(metrics), 1)

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    for i, metric in enumerate(metrics):
        offsets = [v + (i - (len(metrics) - 1) / 2) * width for v in x]
        ax.bar(offsets, df[metric], width=width, label=metric, color=STYLE_COLORS[i % len(STYLE_COLORS)])

    ax.set_title(title)
    ax.set_ylabel("score")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend(frameon=False)
    _save(fig, path)


def _points_from_rows(rows: Sequence[Dict[str, object]], group: str, x_field: str, y_field: str) -> List[Tuple[float, float]]:
    df = pd.DataFrame([row for row in rows if row.get("group") == group])
    if df.empty or x_field not in df or y_field not in df:
        return []
    df[x_field] = pd.to_numeric(df[x_field], errors="coerce")
    df[y_field] = pd.to_numeric(df[y_field], errors="coerce")
    df = df.dropna(subset=[x_field, y_field]).sort_values(x_field)
    return list(zip(df[x_field].astype(float), df[y_field].astype(float)))


def _points_by_head_from_rows(
    rows: Sequence[Dict[str, object]],
    group: str,
    x_field: str,
    y_field: str,
) -> Dict[str, List[Tuple[float, float]]]:
    df = pd.DataFrame([row for row in rows if row.get("group") == group])
    if df.empty or x_field not in df or y_field not in df or "head" not in df:
        return {}
    df[x_field] = pd.to_numeric(df[x_field], errors="coerce")
    df[y_field] = pd.to_numeric(df[y_field], errors="coerce")
    df = df.dropna(subset=[x_field, y_field]).sort_values(["head", x_field])
    series = defaultdict(list)
    display_names = {
        "hyp_fixed": "fixed curvature",
        "hyp_learnable": "learnable curvature",
    }
    for _, row in df.iterrows():
        head = str(row["head"])
        series[display_names.get(head, head)].append((float(row[x_field]), float(row[y_field])))
    return dict(series)


def _epoch_series_for_group(epochs_df: pd.DataFrame, metric: str, group_key: str) -> Dict[str, List[Tuple[float, float]]]:
    if epochs_df.empty or metric not in epochs_df:
        return {}

    df = epochs_df.copy()
    df["epoch"] = pd.to_numeric(df.get("epoch"), errors="coerce")
    df[metric] = pd.to_numeric(df.get(metric), errors="coerce")
    df = df.dropna(subset=["epoch", metric])

    if group_key.startswith("main_"):
        df = df[df["run_id"].astype(str) == group_key]
    else:
        df = df[df["group"].astype(str) == group_key]

    series = defaultdict(list)
    for _, row in df.iterrows():
        series[str(row["run_id"])].append((float(row["epoch"]), float(row[metric])))
    return dict(series)


def _write_grouped_epoch_figures(figures_dir: Path, epochs_df: pd.DataFrame, include_main_figures: bool = True) -> None:
    metric_specs = [
        ("train_loss", "Training Loss", "train loss"),
        ("val_ap", "Validation AP", "validation AP"),
        ("val_roc_auc", "Validation ROC-AUC", "validation ROC-AUC"),
    ]

    for metric, _, _ in metric_specs:
        _remove_figure_pair(figures_dir / f"{metric}.svg")

    for metric, title, ylabel in metric_specs:
        for filename_key, group_key, display_name in EPOCH_FIGURE_GROUPS:
            if not include_main_figures and group_key.startswith("main_"):
                continue
            series = _epoch_series_for_group(epochs_df, metric, group_key)
            _line_chart(
                figures_dir / f"{metric}_{filename_key}.svg",
                series,
                f"{title} - {display_name}",
                "epoch",
                ylabel,
            )


def write_all_figures(
    figures_dir: Path,
    runs: Sequence[Dict[str, object]],
    epochs: Sequence[Dict[str, object]],
    score_tables: Dict[Tuple[str, str], Tuple[List[int], List[float]]],
    include_main_figures: bool = True,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    runs_df = pd.DataFrame(runs)
    epochs_df = pd.DataFrame(epochs)
    main_runs = runs_df[runs_df["group"] == "main"].to_dict("records") if not runs_df.empty else []

    if include_main_figures:
        _bar_chart(figures_dir / "main_auc_ap.svg", main_runs, "Main HDFS Results", ["test_roc_auc", "test_ap"])
    _write_grouped_epoch_figures(figures_dir, epochs_df, include_main_figures=include_main_figures)

    c_series = defaultdict(list)
    if not epochs_df.empty and "curvature" in epochs_df:
        epochs_df["curvature"] = pd.to_numeric(epochs_df["curvature"], errors="coerce")
        for _, row in epochs_df.dropna(subset=["epoch", "curvature"]).iterrows():
            c_series[str(row["run_id"])].append((float(row["epoch"]), float(row["curvature"])))
    _line_chart(figures_dir / "curvature.svg", dict(c_series), "Learnable Curvature", "epoch", "c")

    if include_main_figures:
        roc_series = {}
        pr_series = {}
        for row in main_runs:
            run_id = str(row["run_id"])
            key = (run_id, "test")
            if key in score_tables:
                labels, scores = score_tables[key]
                roc_series[run_id] = roc_curve(labels, scores)
                pr_series[run_id] = pr_curve(labels, scores)
        _line_chart(figures_dir / "roc_main.svg", roc_series, "Main Test ROC", "FPR", "TPR", (0.0, 1.0), (0.0, 1.0))
        _line_chart(figures_dir / "pr_main.svg", pr_series, "Main Test PR", "Recall", "Precision", (0.0, 1.0), (0.0, 1.0))

    for group, filename, x_field, title in [
        ("dim", "ablation_hidden_dim.svg", "hidden_dim", "Embedding Dimension Ablation"),
        ("contamination", "ablation_contamination.svg", "contamination", "Training Contamination Ablation"),
    ]:
        points = _points_from_rows(runs, group, x_field, "test_ap")
        _line_chart(figures_dir / filename, {"test_ap": points}, title, x_field, "test AP")

    c_init_series = _points_by_head_from_rows(runs, "c_init", "c_init", "test_ap")
    _line_chart(
        figures_dir / "ablation_c_init.svg",
        c_init_series,
        "Curvature Initialization Ablation",
        "c_init",
        "test AP",
    )
