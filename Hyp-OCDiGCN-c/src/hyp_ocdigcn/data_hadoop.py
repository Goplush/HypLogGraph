"""Hadoop graph loading from Logs2Graph raw graph files."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .data_hdfs import label_distribution, make_loaders, save_graphs, split_graphs
from .models import GraphData


def _torch_load(path: Path):
    with path.open("rb") as handle:
        try:
            return torch.load(handle, map_location="cpu", weights_only=False)
        except TypeError:
            handle.seek(0)
            return torch.load(handle, map_location="cpu")


def require_hadoop_files(source_data: Path) -> Dict[str, Path]:
    hadoop = source_data / "Hadoop"
    raw = hadoop / "Graph" / "Raw"
    paths = {
        "labels": hadoop / "anomaly_label.csv",
        "graph_indicator": raw / "Hadoop_graph_indicator.txt",
        "graph_labels": raw / "Hadoop_graph_labels.txt",
        "node_attributes": raw / "Hadoop_node_attributes.txt",
        "edges": raw / "Hadoop_A.txt",
        "edge_attributes": raw / "Hadoop_edge_attributes.txt",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing Hadoop graph files: " + ", ".join(missing))
    return paths


def load_hadoop_label_rows(label_path: Path) -> List[Tuple[str, int]]:
    rows: List[Tuple[str, int]] = []
    with label_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            block_id = row.get("BlockId", "").strip()
            label_text = row.get("Label", "").strip().lower()
            if block_id:
                rows.append((block_id, 1 if label_text == "anomaly" else 0))
    if not rows:
        raise ValueError(f"No Hadoop labels found in {label_path}")
    return rows


def _graph_ids_for_raw_order(label_rows: Sequence[Tuple[str, int]], graph_labels: Sequence[int]) -> List[str]:
    anomalies = [row for row in label_rows if row[1] == 1]
    normals = [row for row in label_rows if row[1] == 0]
    logs2graph_order = anomalies + normals
    if len(logs2graph_order) == len(graph_labels) and all(label == int(graph_labels[idx]) for idx, (_, label) in enumerate(logs2graph_order)):
        return [block_id for block_id, _ in logs2graph_order]
    return [f"hadoop_graph_{idx}" for idx in range(len(graph_labels))]


def _loadtxt_1d(path: Path, dtype) -> np.ndarray:
    data = np.loadtxt(path, dtype=dtype, delimiter=",")
    return np.asarray(data).reshape(-1)


def _load_edges(path: Path) -> np.ndarray:
    data = np.loadtxt(path, dtype=np.int64, delimiter=",")
    data = np.asarray(data)
    if data.ndim == 1:
        data = data.reshape(1, 2)
    return data.T - 1


def build_graphs_from_raw(source_data: Path) -> List[GraphData]:
    paths = require_hadoop_files(source_data)
    graph_indicator = _loadtxt_1d(paths["graph_indicator"], np.int64) - 1
    graph_labels = _loadtxt_1d(paths["graph_labels"], np.int64)
    x_all = np.loadtxt(paths["node_attributes"], dtype=np.float32, delimiter=",")
    if x_all.ndim == 1:
        x_all = x_all.reshape(1, -1)
    edge_index_all = _load_edges(paths["edges"])
    edge_weight_all = _loadtxt_1d(paths["edge_attributes"], np.float32)

    n_graphs = int(graph_labels.shape[0])
    if graph_indicator.shape[0] != x_all.shape[0]:
        raise ValueError("Hadoop graph_indicator and node_attributes have different node counts")
    if edge_index_all.shape[1] != edge_weight_all.shape[0]:
        raise ValueError("Hadoop edge index and edge attribute counts do not match")

    node_counts = np.bincount(graph_indicator, minlength=n_graphs)
    node_offsets = np.concatenate([[0], np.cumsum(node_counts)])
    src = edge_index_all[0]
    edge_graph = graph_indicator[src]
    order = np.argsort(edge_graph, kind="stable")
    edge_graph = edge_graph[order]
    edge_index_all = edge_index_all[:, order]
    edge_weight_all = edge_weight_all[order]
    edge_counts = np.bincount(edge_graph, minlength=n_graphs)
    edge_offsets = np.concatenate([[0], np.cumsum(edge_counts)])
    graph_ids = _graph_ids_for_raw_order(load_hadoop_label_rows(paths["labels"]), graph_labels.tolist())

    graphs: List[GraphData] = []
    for graph_idx in range(n_graphs):
        node_start = int(node_offsets[graph_idx])
        node_end = int(node_offsets[graph_idx + 1])
        if node_end <= node_start:
            continue

        edge_start = int(edge_offsets[graph_idx])
        edge_end = int(edge_offsets[graph_idx + 1])
        local_edges = edge_index_all[:, edge_start:edge_end] - node_start
        valid = (
            (local_edges[0] >= 0)
            & (local_edges[0] < node_end - node_start)
            & (local_edges[1] >= 0)
            & (local_edges[1] < node_end - node_start)
        )
        local_edges = local_edges[:, valid]
        local_weights = edge_weight_all[edge_start:edge_end][valid]

        graphs.append(
            GraphData(
                graph_id=graph_ids[graph_idx],
                label=int(graph_labels[graph_idx]),
                x=torch.from_numpy(x_all[node_start:node_end].copy()),
                edge_index=torch.from_numpy(local_edges.astype(np.int64, copy=True)),
                edge_weight=torch.from_numpy(local_weights.astype(np.float32, copy=True)),
            )
        )

    if not graphs:
        raise RuntimeError("No Hadoop graphs were loaded from Logs2Graph raw files.")
    return graphs


def select_graphs(
    graphs: Sequence[GraphData],
    num_graphs: str | int,
    anomaly_ratio: float,
    seed: int,
    strategy: str,
) -> List[GraphData]:
    if str(num_graphs).lower() == "all":
        return list(graphs)

    count = int(num_graphs)
    if count <= 0:
        raise ValueError("num_graphs must be positive or 'all'")
    anomalies = [graph for graph in graphs if graph.label == 1]
    normals = [graph for graph in graphs if graph.label == 0]
    n_anom = min(len(anomalies), max(1, int(round(count * anomaly_ratio))))
    n_norm = min(len(normals), count - n_anom)

    if strategy == "head":
        selected = anomalies[:n_anom] + normals[:n_norm]
    elif strategy == "random":
        rng = random.Random(seed)
        selected = rng.sample(anomalies, n_anom) + rng.sample(normals, n_norm)
        rng.shuffle(selected)
    else:
        raise ValueError("strategy must be 'random' or 'head'")
    return selected


def load_graphs(path: Path) -> List[GraphData]:
    payload = _torch_load(path)
    return [
        GraphData(
            graph_id=item["graph_id"],
            label=int(item["label"]),
            x=item["x"],
            edge_index=item["edge_index"],
            edge_weight=item["edge_weight"],
        )
        for item in payload
    ]


def get_or_build_hadoop_graphs(
    source_data: Path,
    cache_dir: Path,
    num_graphs: str | int = "all",
    anomaly_ratio: float = 0.5,
    seed: int = 421,
    sample_strategy: str = "random",
    force_rebuild: bool = False,
) -> List[GraphData]:
    cache_name = f"hadoop_graphs_n{num_graphs}_a{anomaly_ratio}_s{seed}_{sample_strategy}.pt"
    cache_path = cache_dir / cache_name
    if cache_path.exists() and not force_rebuild:
        return load_graphs(cache_path)

    graphs = build_graphs_from_raw(source_data)
    graphs = select_graphs(graphs, num_graphs, anomaly_ratio, seed, sample_strategy)
    save_graphs(graphs, cache_path)
    return graphs


__all__ = [
    "get_or_build_hadoop_graphs",
    "label_distribution",
    "make_loaders",
    "split_graphs",
]
