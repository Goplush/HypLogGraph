"""SVDD trainers for Euclidean and Poincare heads."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from .hyperbolic import LearnableCurvature, curvature_regularizer, expmap0, poincare_distance
from .metrics import evaluate_scores
from .models import DiGCN, GraphDataLoader


@dataclass
class TrainerConfig:
    head: str
    n_features: int
    hidden_dim: int = 128
    layers: int = 2
    encoder_lr: float = 1e-3
    curvature_lr: float = 1e-4
    weight_decay: float = 1e-4
    c_init: float = 1.0
    c_min: float = 0.05
    c_max: float = 5.0
    curvature_gamma: float = 1e-4
    epochs: int = 150
    model_seed: int = 0
    device: str = "cpu"


class SVDDTrainer:
    def __init__(self, config: TrainerConfig):
        self.config = config
        torch.manual_seed(config.model_seed)
        self.device = torch.device(config.device)
        self.model = DiGCN(config.n_features, config.hidden_dim, config.layers).to(self.device)
        self.center_tangent: torch.Tensor | None = None

        if config.head == "hyp_learnable":
            self.curvature = LearnableCurvature(config.c_init, config.c_min, config.c_max).to(self.device)
            params = [
                {"params": self.model.parameters(), "lr": config.encoder_lr, "weight_decay": config.weight_decay},
                {"params": self.curvature.parameters(), "lr": config.curvature_lr, "weight_decay": 0.0},
            ]
        elif config.head in {"euclidean", "hyp_fixed"}:
            self.curvature = None
            params = [{"params": self.model.parameters(), "lr": config.encoder_lr, "weight_decay": config.weight_decay}]
        else:
            raise ValueError("head must be euclidean, hyp_fixed, or hyp_learnable")
        self.optimizer = torch.optim.Adam(params)

    def current_c(self) -> torch.Tensor | None:
        if self.config.head == "euclidean":
            return None
        if self.curvature is not None:
            return self.curvature()
        return torch.tensor(float(self.config.c_init), dtype=torch.float32, device=self.device)

    def init_center(self, train_loader: GraphDataLoader) -> None:
        self.model.eval()
        embeddings = []
        with torch.no_grad():
            for batch in train_loader:
                batch = batch.to(self.device)
                embeddings.append(self.model(batch))
        if not embeddings:
            raise RuntimeError("Cannot initialize center from empty train loader.")
        self.center_tangent = torch.cat(embeddings, dim=0).mean(dim=0).detach()

    def _scores_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.center_tangent is None:
            raise RuntimeError("SVDD center is not initialized.")
        if self.config.head == "euclidean":
            return torch.linalg.norm(embeddings - self.center_tangent.view(1, -1), dim=1)
        c = self.current_c()
        assert c is not None
        h = expmap0(embeddings, c)
        center_h = expmap0(self.center_tangent.view(1, -1), c)
        return poincare_distance(h, center_h.expand_as(h), c)

    def train_epoch(self, train_loader: GraphDataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        total_graphs = 0
        for batch in train_loader:
            batch = batch.to(self.device)
            embeddings = self.model(batch)
            scores = self._scores_from_embeddings(embeddings)
            loss = scores.pow(2).mean()
            c = self.current_c()
            if self.config.head == "hyp_learnable" and c is not None:
                loss = loss + self.config.curvature_gamma * curvature_regularizer(c)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            total_loss += float(loss.detach().cpu()) * batch.num_graphs
            total_graphs += batch.num_graphs
        return total_loss / max(total_graphs, 1)

    def score_loader(self, loader: GraphDataLoader) -> Tuple[List[str], List[int], List[float]]:
        self.model.eval()
        graph_ids: List[str] = []
        labels: List[int] = []
        scores: List[float] = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                batch_scores = self._scores_from_embeddings(self.model(batch)).detach().cpu().tolist()
                graph_ids.extend(batch.graph_ids)
                labels.extend([int(v) for v in batch.y.detach().cpu().tolist()])
                scores.extend([float(v) for v in batch_scores])
        return graph_ids, labels, scores

    def state_dict(self) -> Dict[str, object]:
        return {
            "model": copy.deepcopy(self.model.state_dict()),
            "curvature": copy.deepcopy(self.curvature.state_dict()) if self.curvature is not None else None,
            "center_tangent": self.center_tangent.detach().clone() if self.center_tangent is not None else None,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.model.load_state_dict(state["model"])
        if self.curvature is not None and state["curvature"] is not None:
            self.curvature.load_state_dict(state["curvature"])
        self.center_tangent = state["center_tangent"].to(self.device)


def fit_svdd(
    config: TrainerConfig,
    train_loader: GraphDataLoader,
    val_loader: GraphDataLoader,
    test_loader: GraphDataLoader,
) -> Dict[str, object]:
    trainer = SVDDTrainer(config)
    trainer.init_center(train_loader)

    best_state = trainer.state_dict()
    best_val_ap = float("-inf")
    best_epoch = 0
    epoch_rows: List[Dict[str, object]] = []

    for epoch in range(1, config.epochs + 1):
        loss = trainer.train_epoch(train_loader)
        _, val_labels, val_scores = trainer.score_loader(val_loader)
        threshold = evaluate_scores(val_labels, val_scores)["threshold"]
        val_metrics = evaluate_scores(val_labels, val_scores, threshold=threshold)
        _, test_labels, test_scores = trainer.score_loader(test_loader)
        test_metrics = evaluate_scores(test_labels, test_scores, threshold=threshold)
        c = trainer.current_c()
        c_value = float(c.detach().cpu()) if c is not None else ""

        row = {
            "epoch": epoch,
            "train_loss": loss,
            "curvature": c_value,
            "val_roc_auc": val_metrics["roc_auc"],
            "val_ap": val_metrics["ap"],
            "val_f1": val_metrics["f1"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_ap": test_metrics["ap"],
            "test_f1": test_metrics["f1"],
            "threshold": threshold,
        }
        epoch_rows.append(row)

        val_ap = float(val_metrics["ap"])
        if val_ap == val_ap and val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = epoch
            best_state = trainer.state_dict()

    trainer.load_state_dict(best_state)
    val_ids, val_labels, val_scores = trainer.score_loader(val_loader)
    best_threshold = evaluate_scores(val_labels, val_scores)["threshold"]
    val_metrics = evaluate_scores(val_labels, val_scores, threshold=best_threshold)
    test_ids, test_labels, test_scores = trainer.score_loader(test_loader)
    test_metrics = evaluate_scores(test_labels, test_scores, threshold=best_threshold)
    c = trainer.current_c()
    c_value = float(c.detach().cpu()) if c is not None else ""

    return {
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "final_c": c_value,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "epochs": epoch_rows,
        "val_scores": (val_ids, val_labels, val_scores),
        "test_scores": (test_ids, test_labels, test_scores),
    }
