"""HDFS graph generation and deterministic train/val/test splitting."""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch

from .models import GraphData, GraphDataLoader


BLOCK_RE = re.compile(r"blk_[-]?\d+")


def _torch_load(path: Path):
    with path.open("rb") as handle:
        try:
            return torch.load(handle, map_location="cpu", weights_only=False)
        except TypeError:
            handle.seek(0)
            return torch.load(handle, map_location="cpu")


def require_hdfs_files(source_data: Path) -> Dict[str, Path]:
    hdfs = source_data / "HDFS"
    paths = {
        "structured": hdfs / "HDFS.log_structured.csv",
        "labels": hdfs / "anomaly_label.csv",
        "embeddings": source_data / "Gloves" / "Results" / "EmbeddingDict_HDFS.json",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing HDFS source files: " + ", ".join(missing))
    return paths


def load_hdfs_labels(labels_path: Path) -> List[Tuple[str, int]]:
    rows: List[Tuple[str, int]] = []
    with labels_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            label_text = row.get("Label", "").strip()
            block_id = row.get("BlockId", "").strip()
            if not block_id:
                continue
            label = 1 if label_text.lower() == "anomaly" else 0
            rows.append((block_id, label))
    if not rows:
        raise ValueError(f"No HDFS labels found in {labels_path}")
    return rows


def select_blocks(
    labels: Sequence[Tuple[str, int]],
    num_graphs: str | int,
    anomaly_ratio: float,
    seed: int,
    strategy: str = "random",
) -> List[Tuple[str, int]]:
    if str(num_graphs).lower() == "all":
        return list(labels)

    count = int(num_graphs)
    if count <= 0:
        raise ValueError("num_graphs must be positive or 'all'")
    anomalies = [row for row in labels if row[1] == 1]
    normals = [row for row in labels if row[1] == 0]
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


def load_embeddings(embedding_path: Path) -> Tuple[Dict[str, List[float]], int]:
    with embedding_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    embeddings: Dict[str, List[float]] = {}
    dim = None
    for template, values in raw.items():
        if isinstance(values, dict):
            vector = [float(values[str(i)]) for i in range(len(values))]
        else:
            vector = [float(v) for v in values]
        embeddings[template] = vector
        dim = len(vector) if dim is None else dim
    if dim is None:
        raise ValueError(f"No embeddings found in {embedding_path}")
    return embeddings, dim


def collect_hdfs_events(
    structured_path: Path,
    selected_blocks: Sequence[str],
    max_log_lines: int | None = None,
    stop_after_seen_gap: int | None = None,
) -> Dict[str, List[str]]:
    selected = set(selected_blocks)
    events = {block_id: [] for block_id in selected}
    seen_any = set()
    lines_since_selected = 0
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

    with structured_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for line_no, row in enumerate(reader, start=1):
            if max_log_lines is not None and line_no > max_log_lines:
                break
            params = row.get("ParameterList", "")
            match = BLOCK_RE.search(params)
            if not match:
                lines_since_selected += 1
            else:
                block_id = match.group(0)
                if block_id in selected:
                    template = row.get("EventTemplate", "")
                    if template:
                        events[block_id].append(sys.intern(template))
                    seen_any.add(block_id)
                    lines_since_selected = 0
                else:
                    lines_since_selected += 1

            if line_no % 1_000_000 == 0:
                print(
                    f"scanned {line_no:,} HDFS rows; found events for {len(seen_any):,}/{len(selected):,} blocks",
                    flush=True,
                )

            if (
                stop_after_seen_gap is not None
                and len(seen_any) == len(selected)
                and lines_since_selected >= stop_after_seen_gap
            ):
                break

    missing = [block_id for block_id, seq in events.items() if not seq]
    if missing:
        print(f"warning: {len(missing)} selected blocks had no events and will be skipped", flush=True)
    return events


def _normalize_edges(num_nodes: int, edge_counts: Counter[Tuple[int, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    for node in range(num_nodes):
        edge_counts[(node, node)] += 1.0

    edges = sorted(edge_counts.items())
    src = torch.tensor([edge[0][0] for edge in edges], dtype=torch.long)
    dst = torch.tensor([edge[0][1] for edge in edges], dtype=torch.long)
    weight = torch.tensor([float(edge[1]) for edge in edges], dtype=torch.float32)
    out_deg = torch.zeros(num_nodes, dtype=torch.float32)
    in_deg = torch.zeros(num_nodes, dtype=torch.float32)
    out_deg.index_add_(0, src, weight)
    in_deg.index_add_(0, dst, weight)
    norm = weight / torch.sqrt(out_deg[src].clamp_min(1e-12) * in_deg[dst].clamp_min(1e-12))
    return torch.stack([src, dst], dim=0), norm


def build_graph(
    block_id: str,
    label: int,
    templates: Sequence[str],
    embeddings: Dict[str, List[float]],
    embedding_dim: int,
) -> GraphData | None:
    if not templates:
        return None
    node_names = list(dict.fromkeys(templates))
    node_to_idx = {name: idx for idx, name in enumerate(node_names)}
    vectors = [embeddings.get(name, [0.0] * embedding_dim) for name in node_names]
    x = torch.tensor(vectors, dtype=torch.float32)

    edge_counts: Counter[Tuple[int, int]] = Counter()
    for left, right in zip(templates[:-1], templates[1:]):
        edge_counts[(node_to_idx[left], node_to_idx[right])] += 1.0
    edge_index, edge_weight = _normalize_edges(len(node_names), edge_counts)
    return GraphData(
        graph_id=block_id,
        label=int(label),
        x=x,
        edge_index=edge_index,
        edge_weight=edge_weight,
    )


def save_graphs(graphs: Sequence[GraphData], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "graph_id": graph.graph_id,
            "label": graph.label,
            "x": graph.x,
            "edge_index": graph.edge_index,
            "edge_weight": graph.edge_weight,
        }
        for graph in graphs
    ]
    try:
        with path.open("wb") as handle:
            torch.save(payload, handle)
    except PermissionError as exc:
        print(f"warning: could not write graph cache {path}: {exc}", flush=True)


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


def get_or_build_hdfs_graphs(
    source_data: Path,
    cache_dir: Path,
    num_graphs: str | int = 10000,
    anomaly_ratio: float = 0.03,
    seed: int = 421,
    sample_strategy: str = "random",
    force_rebuild: bool = False,
    max_log_lines: int | None = None,
    stop_after_seen_gap: int | None = None,
) -> List[GraphData]:
    cache_name = f"hdfs_graphs_n{num_graphs}_a{anomaly_ratio}_s{seed}_{sample_strategy}.pt"
    cache_path = cache_dir / cache_name
    if cache_path.exists() and not force_rebuild:
        return load_graphs(cache_path)

    paths = require_hdfs_files(source_data)
    labels = load_hdfs_labels(paths["labels"])
    selected = select_blocks(labels, num_graphs, anomaly_ratio, seed, strategy=sample_strategy)
    selected_ids = [block_id for block_id, _ in selected]
    label_by_id = dict(selected)
    embeddings, embedding_dim = load_embeddings(paths["embeddings"])
    events = collect_hdfs_events(
        paths["structured"],
        selected_ids,
        max_log_lines=max_log_lines,
        stop_after_seen_gap=stop_after_seen_gap,
    )
    graphs = []
    for block_id in selected_ids:
        graph = build_graph(block_id, label_by_id[block_id], events.get(block_id, []), embeddings, embedding_dim)
        if graph is not None:
            graphs.append(graph)
    if not graphs:
        raise RuntimeError("No HDFS graphs were generated.")
    save_graphs(graphs, cache_path)
    return graphs


def split_graphs(
    graphs: Sequence[GraphData],
    seed: int,
    contamination: float = 0.0,
) -> Tuple[List[GraphData], List[GraphData], List[GraphData]]:
    if contamination < 0 or contamination >= 1:
        raise ValueError("contamination must be in [0, 1)")
    rng = random.Random(seed)
    normals = [g for g in graphs if g.label == 0]
    anomalies = [g for g in graphs if g.label == 1]
    rng.shuffle(normals)
    rng.shuffle(anomalies)

    n_train_normal = int(len(normals) * 0.70)
    n_val_normal = int(len(normals) * 0.15)
    train = list(normals[:n_train_normal])
    val = list(normals[n_train_normal:n_train_normal + n_val_normal])
    test = list(normals[n_train_normal + n_val_normal:])

    n_train_anom = int(len(train) * contamination / max(1.0 - contamination, 1e-12))
    n_train_anom = min(n_train_anom, max(0, len(anomalies) - 2))
    train.extend(anomalies[:n_train_anom])
    remaining_anom = anomalies[n_train_anom:]
    half = len(remaining_anom) // 2
    val.extend(remaining_anom[:half])
    test.extend(remaining_anom[half:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    if not train or not val or not test:
        raise ValueError("Split produced an empty train/val/test set.")
    return train, val, test


def make_loaders(
    train: Sequence[GraphData],
    val: Sequence[GraphData],
    test: Sequence[GraphData],
    batch_size: int,
    seed: int,
) -> Tuple[GraphDataLoader, GraphDataLoader, GraphDataLoader]:
    return (
        GraphDataLoader(train, batch_size=batch_size, shuffle=True, seed=seed),
        GraphDataLoader(val, batch_size=batch_size, shuffle=False, seed=seed),
        GraphDataLoader(test, batch_size=batch_size, shuffle=False, seed=seed),
    )


def label_distribution(graphs: Iterable[GraphData]) -> Dict[int, int]:
    counts = Counter(g.label for g in graphs)
    return {0: counts.get(0, 0), 1: counts.get(1, 0)}
