"""HDFS v3 TraceBench graph construction."""

from __future__ import annotations

import csv
import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch

from .data_hdfs import label_distribution, make_loaders, save_graphs, split_graphs
from .models import GraphData


DIGIT_PATTERN = re.compile(r"[0-9][^a-z^/]*")
ROOT_TID = "__ROOT__"


@dataclass(frozen=True)
class TraceCandidate:
    graph_id: str
    task_id: str
    folder: Path
    label: int


def _torch_load(path: Path):
    with path.open("rb") as handle:
        try:
            return torch.load(handle, map_location="cpu", weights_only=False)
        except TypeError:
            handle.seek(0)
            return torch.load(handle, map_location="cpu")


def require_hdfsv3_files(source_data: Path) -> Dict[str, Path]:
    paths = {
        "tracebench": source_data / "tracebench",
        "preprocessed": source_data / "preprocessed",
        "failure_trace": source_data / "preprocessed" / "failure_trace.csv",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing HDFS v3 TraceBench files: " + ", ".join(missing))
    return paths


def _stable_hash(value: str) -> int:
    return int(hashlib.md5(value.encode("utf-8")).hexdigest()[:12], 16)


def _normalize_event(op_name: str, description: str) -> str:
    description = DIGIT_PATTERN.sub("", description.lower())
    return f"{op_name}+{description}"


def load_failure_task_ids(failure_trace_path: Path) -> set[str]:
    task_ids: set[str] = set()
    with failure_trace_path.open("r", encoding="utf-8", newline="") as handle:
        next(handle, None)
        for line in handle:
            task_id = line.split(",", 1)[0].strip()
            if task_id:
                task_ids.add(task_id)
    if not task_ids:
        raise ValueError(f"No failure task ids found in {failure_trace_path}")
    return task_ids


def iter_trace_folders(tracebench_dir: Path) -> Iterable[Path]:
    for folder in sorted(tracebench_dir.iterdir(), key=lambda path: path.name):
        if not folder.is_dir():
            continue
        if (folder / "trace.csv").exists() and (folder / "event.csv").exists() and (folder / "edge.csv").exists():
            yield folder


def index_trace_candidates(source_data: Path) -> Tuple[List[TraceCandidate], List[TraceCandidate]]:
    paths = require_hdfsv3_files(source_data)
    failure_task_ids = load_failure_task_ids(paths["failure_trace"])
    normals: List[TraceCandidate] = []
    anomalies: List[TraceCandidate] = []

    for folder in iter_trace_folders(paths["tracebench"]):
        is_normal_folder = folder.name.startswith("NM_")
        is_fault_folder = folder.name.startswith(("AN_", "COM_"))
        if not (is_normal_folder or is_fault_folder):
            continue

        with (folder / "trace.csv").open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                task_id = row.get("TaskID", "").strip()
                if not task_id:
                    continue
                if is_normal_folder:
                    normals.append(TraceCandidate(f"{folder.name}::{task_id}", task_id, folder, 0))
                elif task_id in failure_task_ids:
                    anomalies.append(TraceCandidate(f"{folder.name}::{task_id}", task_id, folder, 1))

    if not normals or not anomalies:
        raise ValueError(
            f"HDFS v3 candidate indexing produced normals={len(normals)}, anomalies={len(anomalies)}"
        )
    return normals, anomalies


def select_candidates(
    normals: Sequence[TraceCandidate],
    anomalies: Sequence[TraceCandidate],
    num_graphs: str | int,
    anomaly_ratio: float,
    seed: int,
    strategy: str,
) -> List[TraceCandidate]:
    if str(num_graphs).lower() == "all":
        selected = list(normals) + list(anomalies)
        random.Random(seed).shuffle(selected)
        return selected

    count = int(num_graphs)
    if count <= 0:
        raise ValueError("num_graphs must be positive or 'all'")
    n_anom = min(len(anomalies), max(1, int(round(count * anomaly_ratio))))
    n_norm = min(len(normals), count - n_anom)

    if strategy == "head":
        selected = list(anomalies[:n_anom]) + list(normals[:n_norm])
    elif strategy == "random":
        rng = random.Random(seed)
        selected = rng.sample(list(anomalies), n_anom) + rng.sample(list(normals), n_norm)
        rng.shuffle(selected)
    else:
        raise ValueError("strategy must be 'random' or 'head'")
    return selected


def _base_feature(template: str, agent: str, host_name: str, hash_dim: int) -> torch.Tensor:
    x = torch.zeros(hash_dim + 4, dtype=torch.float32)
    x[_stable_hash("tpl:" + template) % hash_dim] += 1.0
    x[_stable_hash("agent:" + agent) % hash_dim] += 0.5
    if host_name:
        x[_stable_hash("host:" + host_name) % hash_dim] += 0.25
    return x


def _duration_value(start: str, end: str) -> float:
    try:
        return max(0.0, float(end) - float(start))
    except ValueError:
        return 0.0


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


def build_graphs_for_candidates(
    candidates: Sequence[TraceCandidate],
    hash_dim: int = 128,
) -> List[GraphData]:
    by_folder: Dict[Path, List[TraceCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_folder[candidate.folder].append(candidate)

    graphs: List[GraphData] = []
    candidate_by_id = {candidate.graph_id: candidate for candidate in candidates}

    for folder_index, (folder, folder_candidates) in enumerate(sorted(by_folder.items(), key=lambda item: item[0].name), start=1):
        task_to_graph_id = {candidate.task_id: candidate.graph_id for candidate in folder_candidates}
        selected_tasks = set(task_to_graph_id)
        node_features: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
        node_counts: Dict[str, Counter[str]] = defaultdict(Counter)
        node_duration_sum: Dict[str, Counter[str]] = defaultdict(Counter)
        node_duration_max: Dict[str, Counter[str]] = defaultdict(Counter)

        with (folder / "event.csv").open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                task_id = row.get("TaskID", "").strip()
                if task_id not in selected_tasks:
                    continue
                tid = row.get("TID", "").strip()
                if not tid:
                    continue
                template = _normalize_event(row.get("OpName", ""), row.get("Description", ""))
                duration = _duration_value(row.get("StartTime", ""), row.get("EndTime", ""))
                feature = _base_feature(template, row.get("Agent", ""), row.get("HostName", ""), hash_dim)
                if tid not in node_features[task_id]:
                    node_features[task_id][tid] = torch.zeros(hash_dim + 4, dtype=torch.float32)
                node_features[task_id][tid] += feature
                node_counts[task_id][tid] += 1
                node_duration_sum[task_id][tid] += duration
                node_duration_max[task_id][tid] = max(node_duration_max[task_id][tid], duration)

        edge_counts_by_task: Dict[str, Counter[Tuple[str, str]]] = defaultdict(Counter)
        with (folder / "edge.csv").open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                task_id = row.get("TaskID", "").strip()
                if task_id not in selected_tasks:
                    continue
                father = row.get("FatherTID", "").strip() or ROOT_TID
                child = row.get("ChildTID", "").strip()
                if not child:
                    continue
                if father not in node_features[task_id]:
                    father = ROOT_TID
                edge_counts_by_task[task_id][(father, child)] += 1.0

        for task_id, graph_id in task_to_graph_id.items():
            if not node_features[task_id]:
                continue
            if ROOT_TID in {src for src, _ in edge_counts_by_task[task_id]} and ROOT_TID not in node_features[task_id]:
                root = torch.zeros(hash_dim + 4, dtype=torch.float32)
                root[hash_dim + 3] = 1.0
                node_features[task_id][ROOT_TID] = root

            tids = list(node_features[task_id].keys())
            tid_to_idx = {tid: idx for idx, tid in enumerate(tids)}
            x_rows = []
            for tid in tids:
                feature = node_features[task_id][tid].clone()
                if tid != ROOT_TID:
                    count = float(node_counts[task_id][tid])
                    mean_duration = node_duration_sum[task_id][tid] / max(count, 1.0)
                    max_duration = node_duration_max[task_id][tid]
                    feature[hash_dim + 0] = math.log1p(count)
                    feature[hash_dim + 1] = math.log1p(mean_duration) / 20.0
                    feature[hash_dim + 2] = math.log1p(max_duration) / 20.0
                x_rows.append(feature)
            x = torch.stack(x_rows, dim=0)

            edge_counts: Counter[Tuple[int, int]] = Counter()
            for (src_tid, dst_tid), weight in edge_counts_by_task[task_id].items():
                if dst_tid not in tid_to_idx:
                    continue
                src_idx = tid_to_idx.get(src_tid, tid_to_idx.get(ROOT_TID))
                if src_idx is None:
                    continue
                edge_counts[(src_idx, tid_to_idx[dst_tid])] += float(weight)
            edge_index, edge_weight = _normalize_edges(x.size(0), edge_counts)
            candidate = candidate_by_id[graph_id]
            graphs.append(
                GraphData(
                    graph_id=graph_id,
                    label=candidate.label,
                    x=x,
                    edge_index=edge_index,
                    edge_weight=edge_weight,
                )
            )

        print(
            f"[{folder_index}/{len(by_folder)}] built HDFS v3 graphs from {folder.name}; total={len(graphs):,}",
            flush=True,
        )

    if not graphs:
        raise RuntimeError("No HDFS v3 TraceBench graphs were generated.")
    return graphs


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


def get_or_build_hdfsv3_graphs(
    source_data: Path,
    cache_dir: Path,
    num_graphs: str | int = 10000,
    anomaly_ratio: float = 0.10,
    seed: int = 421,
    sample_strategy: str = "random",
    hash_dim: int = 128,
    force_rebuild: bool = False,
) -> List[GraphData]:
    cache_name = f"hdfsv3_graphs_n{num_graphs}_a{anomaly_ratio}_s{seed}_{sample_strategy}_h{hash_dim}.pt"
    cache_path = cache_dir / cache_name
    if cache_path.exists() and not force_rebuild:
        return load_graphs(cache_path)

    normals, anomalies = index_trace_candidates(source_data)
    print(f"indexed HDFS v3 candidates; normals={len(normals):,}, anomalies={len(anomalies):,}", flush=True)
    selected = select_candidates(normals, anomalies, num_graphs, anomaly_ratio, seed, sample_strategy)
    graphs = build_graphs_for_candidates(selected, hash_dim=hash_dim)
    save_graphs(graphs, cache_path)
    return graphs


__all__ = [
    "get_or_build_hdfsv3_graphs",
    "label_distribution",
    "make_loaders",
    "split_graphs",
]
