"""Binary anomaly detection metrics backed by sklearn."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score as sk_average_precision_score
from sklearn.metrics import precision_recall_curve as sk_precision_recall_curve
from sklearn.metrics import roc_auc_score as sk_roc_auc_score
from sklearn.metrics import roc_curve as sk_roc_curve


def _to_lists(labels: Iterable[int], scores: Iterable[float]) -> Tuple[List[int], List[float]]:
    y = [int(v) for v in labels]
    s = [float(v) for v in scores]
    if len(y) != len(s):
        raise ValueError("labels and scores length mismatch")
    return y, s


def roc_auc_score(labels: Iterable[int], scores: Iterable[float]) -> float:
    y, s = _to_lists(labels, scores)
    if len(set(y)) < 2:
        return float("nan")
    return float(sk_roc_auc_score(y, s))


def average_precision_score(labels: Iterable[int], scores: Iterable[float]) -> float:
    y, s = _to_lists(labels, scores)
    if sum(y) == 0:
        return float("nan")
    return float(sk_average_precision_score(y, s))


def classification_metrics(labels: Iterable[int], scores: Iterable[float], threshold: float) -> Dict[str, float]:
    y, s = _to_lists(labels, scores)
    tp = fp = tn = fn = 0
    for label, score in zip(y, s):
        pred = 1 if score >= threshold else 0
        if pred == 1 and label == 1:
            tp += 1
        elif pred == 1 and label == 0:
            fp += 1
        elif pred == 0 and label == 0:
            tn += 1
        else:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def best_f1_threshold(labels: Iterable[int], scores: Iterable[float]) -> Tuple[float, Dict[str, float]]:
    y, s = _to_lists(labels, scores)
    if not s:
        return 0.0, classification_metrics(y, s, 0.0)
    candidates = sorted(set(s), reverse=True)
    best_threshold = candidates[0]
    best_metrics = classification_metrics(y, s, best_threshold)
    for threshold in candidates:
        metrics = classification_metrics(y, s, threshold)
        if (metrics["f1"], metrics["recall"], metrics["precision"]) > (
            best_metrics["f1"],
            best_metrics["recall"],
            best_metrics["precision"],
        ):
            best_threshold = threshold
            best_metrics = metrics
    return best_threshold, best_metrics


def evaluate_scores(labels: Iterable[int], scores: Iterable[float], threshold: float | None = None) -> Dict[str, float]:
    y, s = _to_lists(labels, scores)
    if threshold is None:
        threshold, cls = best_f1_threshold(y, s)
    else:
        cls = classification_metrics(y, s, threshold)
    out = {
        "roc_auc": roc_auc_score(y, s),
        "ap": average_precision_score(y, s),
        "threshold": threshold,
    }
    out.update(cls)
    return out


def roc_curve(labels: Sequence[int], scores: Sequence[float]) -> List[Tuple[float, float]]:
    y, s = _to_lists(labels, scores)
    if len(set(y)) < 2:
        return []
    fpr, tpr, _ = sk_roc_curve(np.asarray(y), np.asarray(s), pos_label=1)
    return list(zip(fpr.astype(float), tpr.astype(float)))


def pr_curve(labels: Sequence[int], scores: Sequence[float]) -> List[Tuple[float, float]]:
    y, s = _to_lists(labels, scores)
    if sum(y) == 0:
        return []
    precision, recall, _ = sk_precision_recall_curve(np.asarray(y), np.asarray(s), pos_label=1)
    points = list(zip(recall.astype(float), precision.astype(float)))
    return sorted(points, key=lambda item: item[0])
