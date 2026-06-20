"""Pure PyTorch DiGCN encoder and graph batching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class GraphData:
    graph_id: str
    label: int
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor


@dataclass
class GraphBatch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    batch: torch.Tensor
    y: torch.Tensor
    graph_ids: List[str]
    num_graphs: int

    def to(self, device: torch.device) -> "GraphBatch":
        return GraphBatch(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            edge_weight=self.edge_weight.to(device),
            batch=self.batch.to(device),
            y=self.y.to(device),
            graph_ids=self.graph_ids,
            num_graphs=self.num_graphs,
        )


def collate_graphs(graphs: Sequence[GraphData]) -> GraphBatch:
    xs = []
    edge_indices = []
    edge_weights = []
    batch_parts = []
    labels = []
    graph_ids = []
    node_offset = 0

    for graph_idx, graph in enumerate(graphs):
        x = graph.x.float()
        xs.append(x)
        labels.append(int(graph.label))
        graph_ids.append(str(graph.graph_id))
        batch_parts.append(torch.full((x.size(0),), graph_idx, dtype=torch.long))

        if graph.edge_index.numel() > 0:
            edge_indices.append(graph.edge_index.long() + node_offset)
            edge_weights.append(graph.edge_weight.float().view(-1))
        node_offset += x.size(0)

    if edge_indices:
        edge_index = torch.cat(edge_indices, dim=1)
        edge_weight = torch.cat(edge_weights, dim=0)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0,), dtype=torch.float32)

    return GraphBatch(
        x=torch.cat(xs, dim=0),
        edge_index=edge_index,
        edge_weight=edge_weight,
        batch=torch.cat(batch_parts, dim=0),
        y=torch.tensor(labels, dtype=torch.long),
        graph_ids=graph_ids,
        num_graphs=len(graphs),
    )


class GraphDataLoader:
    """Small deterministic DataLoader for variable-size graph objects."""

    def __init__(self, dataset: Sequence[GraphData], batch_size: int, shuffle: bool, seed: int = 0):
        self.dataset = list(dataset)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self._epoch)
            indices = torch.tensor(indices)[torch.randperm(len(indices), generator=generator)].tolist()
        self._epoch += 1
        for start in range(0, len(indices), self.batch_size):
            yield collate_graphs([self.dataset[i] for i in indices[start:start + self.batch_size]])

    def __len__(self) -> int:
        if not self.dataset:
            return 0
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


class DIGCNConv(nn.Module):
    """Directed weighted graph convolution used by OCDiGCN."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        xw = x.matmul(self.weight)
        out = torch.zeros((xw.size(0), xw.size(1)), dtype=xw.dtype, device=xw.device)
        if edge_index.numel() > 0:
            src = edge_index[0]
            dst = edge_index[1]
            msg = xw[src] * edge_weight.view(-1, 1).to(xw.dtype)
            out.index_add_(0, dst, msg)
        if self.bias is not None:
            out = out + self.bias
        return out


class DiGCN(nn.Module):
    """DiGCN encoder followed by mean graph readout."""

    def __init__(self, nfeat: int, nhid: int, nlayer: int = 2, bias: bool = False):
        super().__init__()
        if nlayer < 1:
            raise ValueError("nlayer must be >= 1")
        dims = [nfeat] + [nhid] * nlayer
        self.convs = nn.ModuleList(
            [DIGCNConv(dims[i], dims[i + 1], bias=bias) for i in range(nlayer)]
        )

    def forward(self, batch: GraphBatch) -> torch.Tensor:
        x = batch.x
        for i, conv in enumerate(self.convs):
            x = conv(x, batch.edge_index, batch.edge_weight)
            if i != len(self.convs) - 1:
                x = F.relu(x)
        return mean_readout(x, batch.batch, batch.num_graphs)


def mean_readout(node_embeddings: torch.Tensor, batch_index: torch.Tensor, num_graphs: int) -> torch.Tensor:
    out = torch.zeros((num_graphs, node_embeddings.size(1)), dtype=node_embeddings.dtype, device=node_embeddings.device)
    out.index_add_(0, batch_index, node_embeddings)
    counts = torch.bincount(batch_index, minlength=num_graphs).to(node_embeddings.device).clamp_min(1)
    return out / counts.view(-1, 1)
