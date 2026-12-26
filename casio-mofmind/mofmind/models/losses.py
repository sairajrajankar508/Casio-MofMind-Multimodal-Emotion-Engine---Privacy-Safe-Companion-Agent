"""Triplet loss with online mining, KL personality budget, reward-weighted cross-entropy."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

EPS_PROB = 1e-6


def pairwise_distance(z: Tensor) -> Tensor:
    """Euclidean distance on the unit sphere: ``||u-v||^2 = 2 - 2 cos``."""
    return torch.sqrt((2.0 - 2.0 * z @ z.T).clamp_min(1e-12))


def triplet_margin(anchor: Tensor, positive: Tensor, negative: Tensor, margin: float = 0.3) -> Tensor:
    d_ap = (anchor - positive).norm(dim=-1)
    d_an = (anchor - negative).norm(dim=-1)
    return F.relu(d_ap - d_an + margin)


def online_triplet_loss(
    z: Tensor, labels: Tensor, margin: float = 0.3, hard_cap: float = 0.30
) -> tuple[Tensor, dict[str, float]]:
    """For every (anchor, positive) pick a semi-hard negative; hard ones are capped at ``hard_cap``."""
    dist = pairwise_distance(z)
    same = labels[:, None] == labels[None, :]
    pos_mask = same & ~torch.eye(len(z), dtype=torch.bool)
    a_idx, p_idx = pos_mask.nonzero(as_tuple=True)
    d_ap = dist[a_idx, p_idx]
    d_an = dist[a_idx]
    negative = ~same[a_idx]
    semi = negative & (d_an > d_ap[:, None]) & (d_an < d_ap[:, None] + margin)
    hard = negative & (d_an <= d_ap[:, None])

    def sample(mask: Tensor) -> Tensor:
        return (torch.rand_like(d_an) * mask).argmax(dim=1)

    has_semi, has_hard = semi.any(1), hard.any(1)
    n_semi = int(has_semi.sum())
    # Semi-hard is the main signal; hard anchors fill at most ``hard_cap`` of the final set.
    hard_only = (has_hard & ~has_semi).nonzero(as_tuple=True)[0]
    budget = int(n_semi * hard_cap / max(1e-6, 1.0 - hard_cap)) if n_semi else len(hard_only)
    chosen_hard = hard_only[torch.randperm(len(hard_only))[:budget]]
    semi_rows = has_semi.nonzero(as_tuple=True)[0]
    rows = torch.cat([semi_rows, chosen_hard])
    picks = torch.cat([sample(semi)[semi_rows], sample(hard)[chosen_hard]])
    stats = {
        "semi_hard": float(len(semi_rows)),
        "hard": float(len(chosen_hard)),
        "mean_cosine": float(mean_pairwise_cosine(z.detach())),
    }
    if len(rows) == 0:
        return z.sum() * 0.0, stats
    loss = F.relu(d_ap[rows] - d_an[rows, picks] + margin).mean()
    return loss, stats


def mean_pairwise_cosine(z: Tensor) -> Tensor:
    n = len(z)
    total = (z @ z.T).sum() - (z * z).sum()
    return total / max(1, n * (n - 1))


def has_collapsed(z: Tensor, threshold: float = 0.95) -> bool:
    return bool(mean_pairwise_cosine(z) > threshold)


def kl_divergence(p: Tensor, q: Tensor) -> Tensor:
    """``KL(p || q)`` with probabilities clamped at 1e-6 before the log."""
    p = p.clamp_min(EPS_PROB)
    q = q.clamp_min(EPS_PROB)
    p = p / p.sum(-1, keepdim=True)
    q = q / q.sum(-1, keepdim=True)
    return (p * (p.log() - q.log())).sum(-1)


def kl_budget(pi_now: Tensor, pi_before: Tensor, kappa: float = 0.02) -> Tensor:
    """``mean(max(0, KL(P_t || P_{t-1}) - kappa))``."""
    return F.relu(kl_divergence(pi_now, pi_before) - kappa).mean()


def reward_weights(reward: Tensor, eta: float = 0.5) -> Tensor:
    """``w_n = exp(r_n/eta) / mean(exp(r/eta))``: always positive, mean 1."""
    scaled = torch.exp(reward / eta)
    return scaled / scaled.mean()


def reward_weighted_ce(logits: Tensor, target: Tensor, reward: Tensor, eta: float = 0.5) -> Tensor:
    ce = F.cross_entropy(logits, target, reduction="none")
    return (reward_weights(reward, eta) * ce).mean()
