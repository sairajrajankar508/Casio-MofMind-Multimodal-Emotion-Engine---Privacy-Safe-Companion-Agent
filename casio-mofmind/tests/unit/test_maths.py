"""Section 5 edge cases, NumPy prototypes and PyTorch versions."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mofmind.features import maths
from mofmind.models import losses
from mofmind.models.heads import exploration_temperature, gate_max
from mofmind.models.prosody_encoder import l2_normalise

finite = st.floats(-5, 5, allow_nan=False)


def test_zero_vector_normalises_without_nan() -> None:
    assert np.isfinite(maths.l2_normalise(np.zeros((2, 64)))).all()
    assert torch.isfinite(l2_normalise(torch.zeros(2, 64))).all()


def test_distance_cosine_identity() -> None:
    z = l2_normalise(torch.randn(8, 64))
    torch.testing.assert_close(
        losses.pairwise_distance(z) ** 2, (2 - 2 * z @ z.T).clamp_min(1e-12), atol=1e-5, rtol=1e-4
    )


def test_triplet_boundaries() -> None:
    a = np.array([[1.0, 0.0]])
    far = np.array([[-1.0, 0.0]])
    assert maths.triplet_loss(a, a, far)[0] == 0.0
    assert maths.triplet_loss(a, a, a)[0] == pytest.approx(0.3)
    t = torch.tensor(a)
    assert float(losses.triplet_margin(t, t, t)[0]) == pytest.approx(0.3, abs=1e-6)


def test_online_mining_and_collapse_monitor() -> None:
    z = l2_normalise(torch.randn(32, 16, requires_grad=True))
    labels = torch.arange(8).repeat_interleave(4)
    loss, stats = losses.online_triplet_loss(z, labels)
    loss.backward()
    assert (
        loss >= 0 and stats["hard"] <= max(1.0, 0.3 / 0.7 * stats["semi_hard"] + 1) or stats["semi_hard"] == 0
    )
    assert losses.has_collapsed(l2_normalise(torch.ones(10, 4)))
    assert not losses.has_collapsed(z.detach())
    separated = torch.eye(4).repeat_interleave(2, 0)
    assert float(losses.online_triplet_loss(separated, torch.arange(4).repeat_interleave(2))[0]) == 0.0


@settings(max_examples=50, deadline=None)
@given(st.lists(finite, min_size=12, max_size=12), st.floats(0.05, 50))
def test_softmax_sums_to_one(z: list[float], tau: float) -> None:
    p = maths.softmax_temperature(np.array(z), tau)
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1.0)


def test_softmax_temperature_extremes() -> None:
    z = np.arange(12.0)
    assert maths.softmax_temperature(z, 1e-9)[-1] == pytest.approx(1.0)
    p = maths.softmax_temperature(z, 1e9)
    assert -(p * np.log(p)).sum() == pytest.approx(math.log(12), abs=1e-6)


@settings(max_examples=50, deadline=None)
@given(finite, finite, st.floats(0, 10_000))
def test_decay_never_overshoots(start: float, rest: float, dt: float) -> None:
    out = maths.homeostasis_decay(np.array([start, start]), np.array([rest, rest]), dt)
    assert (out >= min(start, rest) - 1e-9).all() and (out <= max(start, rest) + 1e-9).all()


def test_decay_limits_and_half_life() -> None:
    e, a = np.array([1.0, -1.0]), np.array([0.2, 0.1])
    np.testing.assert_allclose(maths.homeostasis_decay(e, a, 0.0), e)
    np.testing.assert_allclose(maths.homeostasis_decay(e, a, 1e9), a)
    half = maths.homeostasis_decay(e, a, 20 * math.log(2))
    assert half[0] - a[0] == pytest.approx((e[0] - a[0]) / 2)


def test_kl_edges() -> None:
    p = np.array([1.0, 0.0, 0.0, 0.0])
    q = np.full(4, 0.25)
    assert math.isfinite(maths.kl(p, q)) and math.isfinite(maths.kl(q, p))
    assert maths.kl(q, q) == pytest.approx(0.0)
    assert maths.kl(p, q) != pytest.approx(maths.kl(q, p))
    tp, tq = torch.tensor(p), torch.tensor(q)
    assert float(losses.kl_divergence(tp, tq)) == pytest.approx(maths.kl(p, q))
    assert float(losses.kl_budget(tq, tq)) == 0.0
    assert float(losses.kl_budget(tp, tq)) > 0


def test_reward_weights_positive_mean_one() -> None:
    w = losses.reward_weights(torch.tensor([-1.0, 0.0, 1.0]))
    assert (w > 0).all() and float(w.mean()) == pytest.approx(1.0) and w[2] > w[1] > w[0]
    logits = torch.zeros(3, 12)
    assert float(losses.reward_weighted_ce(logits, torch.tensor([0, 1, 2]), torch.zeros(3))) == pytest.approx(
        math.log(12)
    )


def test_temperature_and_gate_schedules() -> None:
    assert exploration_temperature(10, 0) == 1.5 and exploration_temperature(0, 10) == 0.5
    assert exploration_temperature(0, 0) == 1.0
    g = gate_max(torch.tensor([1.0, 50.0]))
    assert g[0] > g[1] > 0
