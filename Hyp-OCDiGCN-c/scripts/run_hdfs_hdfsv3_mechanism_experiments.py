#!/usr/bin/env python
"""Mechanism experiments for graph topology and center-distance separation.

Experiment 1 computes eta, Gromov delta, and delta/diameter.
Experiment 2 compares Euclidean SVDD and fixed-curvature Poincare SVDD by
their trained embedding distances to the normal training center.
"""

from __future__ import annotations

import argparse
import copy
import math
from collections import deque
from itertools import combinations
from pathlib import Path
import random
import sys
from typing import Dict, Iterable, List, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import pandas as pd
import torch

from hyp_ocdigcn.data_hdfs import get_or_build_hdfs_graphs, make_loaders, split_graphs
from hyp_ocdigcn.data_hdfsv3 import get_or_build_hdfsv3_graphs
from hyp_ocdigcn.hyperbolic import expmap0, poincare_distance
from hyp_ocdigcn.metrics import evaluate_scores
from hyp_ocdigcn.models import GraphData, GraphDataLoader
from hyp_ocdigcn.trainer import SVDDTrainer, TrainerConfig


EPS = 1e-12


def parse_num_graphs(value: str):
    if value.lower() == "all":
        return "all"
    return int(value)


def finite_values(values: Iterable[float]) -> List[float]:
    return [float(value) for value in values if math.isfinite(float(value))]


def summary_stats(values: Sequence[float]) -> Dict[str, object]:
    clean = finite_values(values)
    if not clean:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "num_valid_graphs": 0,
        }
    series = pd.Series(clean, dtype="float64")
    return {
        "mean": float(series.mean()),
        "std": float(series.std(ddof=1)) if len(clean) > 1 else 0.0,
        "median": float(series.median()),
        "q25": float(series.quantile(0.25)),
        "q75": float(series.quantile(0.75)),
        "num_valid_graphs": int(len(clean)),
    }


def graph_adjacency(graph: GraphData) -> List[set[int]]:
    """Return an undirected, unweighted adjacency list without self-loops."""

    num_nodes = int(graph.x.size(0))
    adjacency = [set() for _ in range(num_nodes)]
    if graph.edge_index.numel() == 0:
        return adjacency

    edge_index = graph.edge_index.detach().cpu()
    for src, dst in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        src = int(src)
        dst = int(dst)
        if src == dst:
            continue
        if src < 0 or dst < 0 or src >= num_nodes or dst >= num_nodes:
            continue
        adjacency[src].add(dst)
        adjacency[dst].add(src)
    return adjacency


def connected_components(adjacency: Sequence[set[int]]) -> List[List[int]]:
    seen = set()
    components: List[List[int]] = []
    for start in range(len(adjacency)):
        if start in seen:
            continue
        queue = deque([start])
        seen.add(start)
        component = []
        while queue:
            node = queue.popleft()
            component.append(node)
            for nxt in adjacency[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        components.append(component)
    return components


def edge_count(adjacency: Sequence[set[int]]) -> int:
    return sum(len(neighbors) for neighbors in adjacency) // 2


def bfs_distances(adjacency: Sequence[set[int]], source: int) -> List[int]:
    distances = [-1] * len(adjacency)
    distances[source] = 0
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for nxt in adjacency[node]:
            if distances[nxt] < 0:
                distances[nxt] = distances[node] + 1
                queue.append(nxt)
    return distances


def component_distance_matrix(adjacency: Sequence[set[int]], component: Sequence[int]) -> List[List[int]]:
    index = {node: idx for idx, node in enumerate(component)}
    distances: List[List[int]] = []
    for node in component:
        full = bfs_distances(adjacency, node)
        distances.append([full[other] for other in component])
    if any(value < 0 for row in distances for value in row):
        raise ValueError("component distance matrix contains unreachable node pairs")
    return distances


def quartet_delta(dist: Sequence[Sequence[int]], a: int, b: int, c: int, d: int) -> float:
    sums = [
        dist[a][b] + dist[c][d],
        dist[a][c] + dist[b][d],
        dist[a][d] + dist[b][c],
    ]
    sums.sort()
    return 0.5 * float(sums[2] - sums[1])


def estimate_gromov_delta(
    adjacency: Sequence[set[int]],
    exact_node_limit: int,
    samples: int,
    rng: random.Random,
) -> Tuple[float, float]:
    """Estimate graph hyperbolicity on the largest valid connected component."""

    components = [component for component in connected_components(adjacency) if len(component) >= 4]
    if not components:
        return float("nan"), float("nan")
    component = max(components, key=len)
    dist = component_distance_matrix(adjacency, component)
    n = len(component)
    diameter = max(max(row) for row in dist)
    if diameter <= 0:
        return float("nan"), float("nan")

    delta = 0.0
    if n <= exact_node_limit:
        iterator = combinations(range(n), 4)
    else:
        sample_count = max(1, int(samples))
        iterator = (tuple(rng.sample(range(n), 4)) for _ in range(sample_count))

    for a, b, c, d in iterator:
        delta = max(delta, quartet_delta(dist, a, b, c, d))
    return delta, float(diameter)


def structure_rows_for_graphs(
    dataset_name: str,
    graphs: Sequence[GraphData],
    exact_node_limit: int,
    delta_samples: int,
    seed: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for graph_index, graph in enumerate(graphs, start=1):
        adjacency = graph_adjacency(graph)
        num_nodes = int(graph.x.size(0))
        num_edges = edge_count(adjacency)
        num_components = len(connected_components(adjacency))
        eta = (num_edges - num_nodes + num_components) / max(num_nodes, 1)
        rng = random.Random(seed + graph_index)
        delta, diameter = estimate_gromov_delta(adjacency, exact_node_limit, delta_samples, rng)
        normalized_delta = delta / diameter if math.isfinite(delta) and diameter > 0 else float("nan")
        rows.append(
            {
                "dataset": dataset_name,
                "graph_id": graph.graph_id,
                "label": int(graph.label),
                "eta": float(eta),
                "delta": float(delta),
                "delta_over_diameter": float(normalized_delta),
            }
        )
        if graph_index % 1000 == 0:
            print(f"{dataset_name}: computed structure metrics for {graph_index:,} graphs", flush=True)
    return rows


def summarize_structure(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    summary_rows: List[Dict[str, object]] = []
    datasets = sorted({str(row["dataset"]) for row in rows})
    metric_names = ["eta", "delta", "delta_over_diameter"]
    for dataset in datasets:
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        for metric in metric_names:
            stats = summary_stats([float(row[metric]) for row in dataset_rows])
            summary_rows.append({"dataset": dataset, "metric": metric, **stats})
    return summary_rows


def main_runs(hidden_dim: int) -> List[Dict[str, object]]:
    return [
        {"run_id": "main_euclidean", "head": "euclidean", "hidden_dim": hidden_dim, "c_init": 1.0},
        {"run_id": "main_poincare_fixed_c1", "head": "hyp_fixed", "hidden_dim": hidden_dim, "c_init": 1.0},
    ]


def n_features(graphs: Sequence[GraphData]) -> int:
    if not graphs:
        raise ValueError("cannot infer feature dimension from an empty graph list")
    return int(graphs[0].x.size(1))


def train_best_svdd(
    config: TrainerConfig,
    train_loader: GraphDataLoader,
    val_loader: GraphDataLoader,
) -> Tuple[SVDDTrainer, int]:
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
        val_ap = float(val_metrics["ap"])
        if val_ap == val_ap and val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy(trainer.state_dict())
        if epoch % max(1, config.epochs // 5) == 0 or epoch == config.epochs:
            print(
                f"  epoch {epoch}/{config.epochs}; val_ap={val_metrics['ap']:.6f}",
                flush=True,
            )

    trainer.load_state_dict(best_state)
    return trainer, best_epoch


def center_from_graphs(
    trainer: SVDDTrainer,
    graphs: Sequence[GraphData],
    batch_size: int,
    seed: int,
) -> torch.Tensor:
    loader = GraphDataLoader(graphs, batch_size=batch_size, shuffle=False, seed=seed)
    embeddings = []
    trainer.model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(trainer.device)
            embeddings.append(trainer.model(batch))
    if not embeddings:
        raise RuntimeError("cannot compute center from empty graph list")
    return torch.cat(embeddings, dim=0).mean(dim=0).detach()


def distance_rows_for_graphs(
    dataset_name: str,
    run_id: str,
    head: str,
    trainer: SVDDTrainer,
    center_tangent: torch.Tensor,
    graphs: Sequence[GraphData],
    batch_size: int,
    seed: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    loader = GraphDataLoader(graphs, batch_size=batch_size, shuffle=False, seed=seed)
    trainer.model.eval()
    c = trainer.current_c()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(trainer.device)
            embeddings = trainer.model(batch)
            if head == "euclidean":
                distances = torch.linalg.norm(embeddings - center_tangent.view(1, -1), dim=1)
            else:
                if c is None:
                    raise RuntimeError("hyperbolic distance requested without curvature")
                x = expmap0(embeddings, c)
                center_h = expmap0(center_tangent.view(1, -1), c)
                distances = poincare_distance(x, center_h.expand_as(x), c)
            for graph_id, label, distance in zip(
                batch.graph_ids,
                batch.y.detach().cpu().tolist(),
                distances.detach().cpu().tolist(),
            ):
                rows.append(
                    {
                        "dataset": dataset_name,
                        "run_id": run_id,
                        "model": head,
                        "split": "test",
                        "graph_id": graph_id,
                        "label": int(label),
                        "distance_to_normal_center": float(distance),
                    }
                )
    return rows


def mean(values: Sequence[float]) -> float:
    clean = finite_values(values)
    return sum(clean) / len(clean) if clean else float("nan")


def std(values: Sequence[float]) -> float:
    clean = finite_values(values)
    if len(clean) <= 1:
        return 0.0
    avg = sum(clean) / len(clean)
    return math.sqrt(sum((value - avg) ** 2 for value in clean) / (len(clean) - 1))


def summarize_distances(
    rows: Sequence[Dict[str, object]],
    best_epoch: int,
    final_c: object,
) -> Dict[str, object]:
    normal = [float(row["distance_to_normal_center"]) for row in rows if int(row["label"]) == 0]
    anomaly = [float(row["distance_to_normal_center"]) for row in rows if int(row["label"]) == 1]
    normal_mean = mean(normal)
    anomaly_mean = mean(anomaly)
    normal_std = std(normal)
    anomaly_std = std(anomaly)
    pooled = math.sqrt((normal_std * normal_std + anomaly_std * anomaly_std) / 2.0)
    return {
        "dataset": rows[0]["dataset"] if rows else "",
        "run_id": rows[0]["run_id"] if rows else "",
        "model": rows[0]["model"] if rows else "",
        "split": "test",
        "normal_mean_distance": normal_mean,
        "anomaly_mean_distance": anomaly_mean,
        "normal_std_distance": normal_std,
        "anomaly_std_distance": anomaly_std,
        "mean_difference": anomaly_mean - normal_mean,
        "mean_ratio": anomaly_mean / (normal_mean + EPS),
        "standardized_separation": (anomaly_mean - normal_mean) / (pooled + EPS),
        "num_normal": len(normal),
        "num_anomaly": len(anomaly),
        "best_epoch": best_epoch,
        "final_c": final_c,
    }


def distance_experiment_rows(
    dataset_name: str,
    graphs: Sequence[GraphData],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    summary_rows: List[Dict[str, object]] = []
    detail_rows: List[Dict[str, object]] = []
    train, val, test = split_graphs(graphs, seed=args.data_seed, contamination=0.0)
    train_normal = [graph for graph in train if int(graph.label) == 0]
    if not train_normal:
        raise RuntimeError(f"{dataset_name}: no normal graphs in training split")

    for run_index, run in enumerate(main_runs(args.hidden_dim), start=1):
        print(f"{dataset_name}: training {run['run_id']} for center-distance experiment", flush=True)
        train_loader, val_loader, _ = make_loaders(train, val, test, args.batch_size, args.data_seed)
        config = TrainerConfig(
            head=str(run["head"]),
            n_features=n_features(graphs),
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
        trainer, best_epoch = train_best_svdd(config, train_loader, val_loader)
        center = center_from_graphs(trainer, train_normal, args.batch_size, args.data_seed)
        rows = distance_rows_for_graphs(
            dataset_name=dataset_name,
            run_id=str(run["run_id"]),
            head=str(run["head"]),
            trainer=trainer,
            center_tangent=center,
            graphs=test,
            batch_size=args.batch_size,
            seed=args.data_seed,
        )
        final_c = trainer.current_c()
        final_c_value = float(final_c.detach().cpu()) if final_c is not None else ""
        summary_rows.append(summarize_distances(rows, best_epoch=best_epoch, final_c=final_c_value))
        detail_rows.extend(rows)
    return summary_rows, detail_rows


def load_datasets(args: argparse.Namespace, cache_dir: Path) -> List[Tuple[str, List[GraphData]]]:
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
    print(f"{args.hdfsv3_dataset_name} graphs: {len(hdfsv3_graphs):,}", flush=True)

    return [("HDFS", hdfs_graphs), (args.hdfsv3_dataset_name, hdfsv3_graphs)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HDFS/HDFS v3 mechanism experiments.")
    parser.add_argument("--hdfs-source-data", type=Path, default=PROJECT_ROOT.parent / "Logs2Graph-main" / "Data")
    parser.add_argument("--hdfsv3-source-data", type=Path, default=Path(r"D:\data\Downloads\HDFS_v3_TraceBench"))
    parser.add_argument("--hdfsv3-dataset-name", default="HDFSv3")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT.parent / "results" / "hdfs_hdfsv3_mechanism")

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

    parser.add_argument("--delta-exact-node-limit", type=int, default=30)
    parser.add_argument("--delta-samples", type=int, default=4096)
    parser.add_argument("--skip-structure", action="store_true")
    parser.add_argument("--skip-distance", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    tables_dir = output_dir / "tables"
    cache_dir = output_dir / "cache"
    tables_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_datasets(args, cache_dir)

    if not args.skip_structure:
        print("running experiment 1: topology metrics", flush=True)
        structure_detail_rows: List[Dict[str, object]] = []
        for dataset_name, graphs in datasets:
            structure_detail_rows.extend(
                structure_rows_for_graphs(
                    dataset_name=dataset_name,
                    graphs=graphs,
                    exact_node_limit=args.delta_exact_node_limit,
                    delta_samples=args.delta_samples,
                    seed=args.seed,
                )
            )
        pd.DataFrame(structure_detail_rows).to_csv(
            tables_dir / "experiment1_graph_structure_details.csv",
            index=False,
            encoding="utf-8",
        )
        pd.DataFrame(summarize_structure(structure_detail_rows)).to_csv(
            tables_dir / "experiment1_graph_structure_summary.csv",
            index=False,
            encoding="utf-8",
        )

    if not args.skip_distance:
        print("running experiment 2: center-distance separation", flush=True)
        distance_summary_rows: List[Dict[str, object]] = []
        distance_detail_rows: List[Dict[str, object]] = []
        for dataset_name, graphs in datasets:
            summary, detail = distance_experiment_rows(dataset_name, graphs, args)
            distance_summary_rows.extend(summary)
            distance_detail_rows.extend(detail)
        pd.DataFrame(distance_summary_rows).to_csv(
            tables_dir / "experiment2_center_distance_summary.csv",
            index=False,
            encoding="utf-8",
        )
        pd.DataFrame(distance_detail_rows).to_csv(
            tables_dir / "experiment2_center_distance_details.csv",
            index=False,
            encoding="utf-8",
        )

    print(f"wrote mechanism experiment outputs to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
