"""Branch 1: tone features -> 64-D unit sphere."""

from __future__ import annotations

import torch
from torch import Tensor, nn

EPS = 1e-8


def l2_normalise(x: Tensor) -> Tensor:
    """Unit norm; epsilon keeps the zero vector finite."""
    out: Tensor = x / (x.norm(dim=-1, keepdim=True) + EPS)
    return out


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = x + self.net(x)
        return out


class ProsodyEncoder(nn.Module):
    mean: Tensor
    std: Tensor

    def __init__(self, in_dim: int = 128, width: int = 256, out_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        # Feature standardisation is fitted on training speakers and travels with the model.
        self.register_buffer("mean", torch.zeros(in_dim))
        self.register_buffer("std", torch.ones(in_dim))
        self.norm = nn.LayerNorm(in_dim)
        self.inp = nn.Linear(in_dim, width)
        self.blocks = nn.Sequential(ResidualBlock(width, dropout), ResidualBlock(width, dropout))
        self.proj = nn.Linear(width, out_dim)

    def fit_scaler(self, features: Tensor) -> None:
        self.mean.copy_(features.mean(0))
        self.std.copy_(features.std(0).clamp_min(1e-4))

    def forward(self, x: Tensor) -> Tensor:
        scaled = ((x - self.mean) / self.std).clamp(-6.0, 6.0)
        out: Tensor = self.proj(self.blocks(self.inp(self.norm(scaled))))
        return l2_normalise(out)
