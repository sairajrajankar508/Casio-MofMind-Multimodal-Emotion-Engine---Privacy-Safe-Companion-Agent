"""Branch 2: touch tokens x context tokens (cross-attention) then GRU over episodes."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

D_MODEL = 64
N_CATEGORIES = 5
N_TOUCH_CLASSES = 5


@dataclass(slots=True, frozen=True)
class CoreConfig:
    cross_attention: bool = True  # False: concatenate pooled touch and context
    use_familiarity: bool = True
    temporal: str = "gru"  # or "transformer" (ablation; not exportable as a step graph)
    hidden: int = 96
    touch_encoder: str = "spatial"  # "temporal" drops the per-frame 2-D conv (the blueprint version)


class TouchEncoder(nn.Module):
    """Conv1d over time with the 64 taxels as channels, plus positional embedding."""

    def __init__(self, kind: str = "temporal") -> None:
        super().__init__()
        self.spatial: nn.Module | None = None
        if kind == "spatial":
            # The 64 taxels are an 8x8 grid: read its local shape before looking across time.
            self.spatial = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(128, D_MODEL),
                nn.GELU(),
            )
        self.conv1 = nn.Conv1d(64, D_MODEL, 5, padding=2)
        self.conv2 = nn.Conv1d(D_MODEL, D_MODEL, 5, padding=2)
        self.act = nn.GELU()
        self.pos = nn.Parameter(torch.zeros(64, D_MODEL))
        nn.init.normal_(self.pos, std=0.02)
        self.classifier = nn.Sequential(
            nn.Linear(2 * D_MODEL, D_MODEL), nn.GELU(), nn.Linear(D_MODEL, N_TOUCH_CLASSES)
        )

    def forward(self, frames: Tensor) -> Tensor:
        x = (frames - 0.1) * 5.0  # fixed pressure scaling
        if self.spatial is not None:
            n = x.shape[0]
            x = self.spatial(x.reshape(n * 64, 1, 8, 8)).reshape(n, 64, D_MODEL)
        x = self.act(self.conv1(x.transpose(1, 2)))
        x = self.act(self.conv2(x))
        out: Tensor = x.transpose(1, 2) + self.pos
        return out

    def classify(self, tokens: Tensor) -> Tensor:
        pooled = torch.cat([tokens.mean(1), tokens.amax(1)], dim=-1)
        out: Tensor = self.classifier(pooled)
        return out


class AffectiveCore(nn.Module):
    def __init__(self, config: CoreConfig | None = None) -> None:
        super().__init__()
        self.config = config or CoreConfig()
        self.touch = TouchEncoder(self.config.touch_encoder)
        self.token_weight = nn.Parameter(torch.empty(4, D_MODEL, D_MODEL))
        self.token_bias = nn.Parameter(torch.zeros(4, D_MODEL))
        for i in range(4):
            nn.init.xavier_uniform_(self.token_weight.data[i])
        self.attention = nn.MultiheadAttention(embed_dim=D_MODEL, num_heads=4, batch_first=True)
        self.concat = nn.Linear(5 * D_MODEL, D_MODEL)
        self.norm = nn.LayerNorm(D_MODEL)
        self.category = nn.Embedding(N_CATEGORIES, D_MODEL)
        if self.config.temporal == "gru":
            self.gru: nn.GRU | None = nn.GRU(D_MODEL, self.config.hidden, batch_first=True)
            self.transformer: nn.TransformerEncoder | None = None
        else:
            layer = nn.TransformerEncoderLayer(D_MODEL, 4, 128, dropout=0.0, batch_first=True)
            self.gru = None
            self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.lift = nn.Linear(D_MODEL, self.config.hidden)

    def context_tokens(self, context: Tensor, familiarity: Tensor, has_voice: Tensor) -> Tensor:
        """Fill the familiarity token and project each token with its own weights."""
        if not self.config.use_familiarity:
            familiarity = familiarity * 0.0
        fam = torch.stack(
            [
                familiarity,
                has_voice,
                torch.sigmoid(10.0 * (familiarity - 0.3)) * has_voice,
                torch.sigmoid(10.0 * (familiarity - 0.6)) * has_voice,
                has_voice - familiarity,
            ],
            dim=-1,
        )
        fam = torch.cat([fam, fam.new_zeros(fam.shape[0], D_MODEL - fam.shape[1])], dim=-1)
        keep = torch.tensor([1.0, 1.0, 0.0, 1.0], device=context.device)[None, :, None]
        slot = torch.tensor([0.0, 0.0, 1.0, 0.0], device=context.device)[None, :, None]
        filled = context * keep + fam[:, None, :] * slot
        return torch.einsum("ntd,tde->nte", filled, self.token_weight) + self.token_bias

    def episode_embedding(
        self, frames: Tensor, context: Tensor, familiarity: Tensor, has_voice: Tensor
    ) -> tuple[Tensor, Tensor]:
        """``[N, 64]`` embedding and the touch tokens (for the gesture classifier)."""
        touch = self.touch(frames)
        tokens = self.context_tokens(context, familiarity, has_voice)
        if self.config.cross_attention:
            attended, _ = self.attention(touch, tokens, tokens, need_weights=False)
            pooled = self.norm(touch + attended).mean(dim=1)
        else:
            pooled = self.norm(self.concat(torch.cat([touch.mean(1), tokens.flatten(1)], dim=-1)))
        category = context[:, 1, 4 : 4 + N_CATEGORIES]
        return pooled + category @ self.category.weight, touch

    def temporal_pass(self, episodes: Tensor, h0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``[B, S, 64]`` -> states ``[B, S, hidden]`` and last state ``[1, B, hidden]``."""
        if self.gru is not None:
            states, last = self.gru(episodes, h0)
            return states, last
        assert self.transformer is not None
        length = episodes.shape[1]
        causal = nn.Transformer.generate_square_subsequent_mask(length)
        states = self.lift(self.transformer(episodes, mask=causal, is_causal=True))
        return states, states[:, -1][None]
