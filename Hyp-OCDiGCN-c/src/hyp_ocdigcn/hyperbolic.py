"""Poincare ball operations with curvature -c."""

from __future__ import annotations

import math

import torch
from torch import nn


def _atanh(x: torch.Tensor) -> torch.Tensor:
    if hasattr(torch, "atanh"):
        return torch.atanh(x)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def _asinh(x: torch.Tensor) -> torch.Tensor:
    if hasattr(torch, "asinh"):
        return torch.asinh(x)
    return torch.log(x + torch.sqrt(x * x + 1.0))


class LearnableCurvature(nn.Module):
    """Positive curvature constrained to [c_min, c_max]."""

    def __init__(self, c_init: float = 1.0, c_min: float = 0.05, c_max: float = 5.0):
        super().__init__()
        if c_min <= 0 or c_max <= c_min:
            raise ValueError("Require 0 < c_min < c_max.")
        self.c_min = float(c_min)
        self.c_max = float(c_max)
        ratio = (float(c_init) - self.c_min) / (self.c_max - self.c_min)
        ratio = min(max(ratio, 1e-6), 1.0 - 1e-6)
        raw = math.log(ratio / (1.0 - ratio))
        self.raw = nn.Parameter(torch.tensor(raw, dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        span = self.c_max - self.c_min
        return self.c_min + span * torch.sigmoid(self.raw)


def project(x: torch.Tensor, c: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Clip points to the open Poincare ball."""

    c = torch.as_tensor(c, dtype=x.dtype, device=x.device)
    max_norm = (1.0 - eps) / torch.sqrt(c).clamp_min(eps)
    norm = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(eps)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return x * scale


def expmap0(v: torch.Tensor, c: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Exponential map from tangent space at origin to the Poincare ball."""

    c = torch.as_tensor(c, dtype=v.dtype, device=v.device)
    sqrt_c = torch.sqrt(c).clamp_min(eps)
    norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    denom = (sqrt_c * norm).clamp_min(eps)
    mapped = torch.tanh(sqrt_c * norm) * v / denom
    return project(mapped, c)

'''Not used'''
def mobius_add(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mobius addition on the Poincare ball."""

    c = torch.as_tensor(c, dtype=x.dtype, device=x.device)
    x2 = torch.sum(x * x, dim=-1, keepdim=True)
    y2 = torch.sum(y * y, dim=-1, keepdim=True)
    xy = torch.sum(x * y, dim=-1, keepdim=True)
    numerator = (1.0 + 2.0 * c * xy + c * y2) * x + (1.0 - c * x2) * y
    denominator = 1.0 + 2.0 * c * xy + (c * c) * x2 * y2
    return project(numerator / denominator.clamp_min(eps), c)


def poincare_distance(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Geodesic distance in the Poincare ball."""

    c = torch.as_tensor(c, dtype=x.dtype, device=x.device)
    sqrt_c = torch.sqrt(c).clamp_min(eps)
    x2 = torch.sum(x * x, dim=-1)
    y2 = torch.sum(y * y, dim=-1)
    diff = torch.linalg.norm(x - y, dim=-1)
    denom = (1.0 - c * x2).clamp_min(eps) * (1.0 - c * y2).clamp_min(eps)
    arg = sqrt_c * diff / torch.sqrt(denom)
    return 2.0 * _asinh(arg) / sqrt_c


def curvature_regularizer(c: torch.Tensor, c0: float = 1.0) -> torch.Tensor:
    target = torch.tensor(float(c0), dtype=c.dtype, device=c.device)
    return (torch.log(c) - torch.log(target)).pow(2)
