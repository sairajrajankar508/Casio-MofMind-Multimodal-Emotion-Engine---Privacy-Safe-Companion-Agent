"""Shapes, a training smoke run on the synthetic store, export parity and engines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mofmind.core.decorators import LatencyBudgetExceeded, atomic_checkpoint, latency_budget_ms
from mofmind.core.profiling import inference_profile
from mofmind.core.protocols import LatentEngine, Observation
from mofmind.domain.snapshots import LatentSnapshot
from mofmind.models import evaluate, export, trainer
from mofmind.models.affective_core import CoreConfig
from mofmind.models.dataset import Store
from mofmind.models.network import MofBrainNet, count_parameters
from mofmind.runtime import enrolment
from mofmind.runtime.onnx_engine import GestureSampler, OnnxEngine
from mofmind.runtime.torch_engine import TorchEngine


@pytest.fixture(scope="module")
def trained(mini_store: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[MofBrainNet, Store, Path]:
    store = Store.load(mini_store)
    out = tmp_path_factory.mktemp("model")
    net = trainer.fit(store, out, scale=0.02)
    return net, store, out


def test_sequence_shapes_and_size() -> None:
    net = MofBrainNet()
    out = net(
        torch.rand(2, 5, 64, 64),
        torch.rand(2, 5, 4, 64),
        torch.rand(2, 5, 128),
        torch.rand(2, 64),
        torch.full((2, 4), 0.25),
        torch.ones(2, 5),
    )
    assert out.va.shape == (2, 5, 2) and out.pi.shape == (2, 5, 4) and out.logits.shape == (2, 5, 12)
    assert out.h_last.shape == (1, 2, 96)
    torch.testing.assert_close(out.pi.sum(-1), torch.ones(2, 5))
    assert count_parameters(net) < 700_000


@pytest.mark.parametrize(
    "config",
    [
        CoreConfig(cross_attention=False),
        CoreConfig(use_familiarity=False),
        CoreConfig(temporal="transformer"),
    ],
)
def test_ablation_variants_run(config: CoreConfig) -> None:
    net = MofBrainNet(config, policy_mlp=True)
    out = net(
        torch.rand(1, 3, 64, 64),
        torch.rand(1, 3, 4, 64),
        torch.zeros(1, 3, 128),
        torch.rand(1, 64),
        torch.full((1, 4), 0.25),
        torch.ones(1, 3),
    )
    assert torch.isfinite(out.logits).all() and (out.familiarity == 0).all()


def test_checkpoint_round_trip_and_evaluation(trained: tuple[MofBrainNet, Store, Path]) -> None:
    net, store, out = trained
    loaded, meta = trainer.load_checkpoint(out / "mofbrain.pt")
    assert meta["name"] == "full"
    torch.testing.assert_close(loaded.prosody(store.prosody[1:4]), net.prosody(store.prosody[1:4]))
    metrics = evaluate.evaluate(net, store, "test")
    assert 0 <= metrics["speaker"]["eer"] <= 1 and 0 <= metrics["touch"]["macro_f1"] <= 1
    assert metrics["personality"]["daily_kl_mean"] >= 0


def test_export_parity_and_engines(trained: tuple[MofBrainNet, Store, Path]) -> None:
    net, store, out = trained
    path = export.export_onnx(net, out)
    assert export.parity(net, path, steps=20) <= 1e-4
    assert export.quantise(path).stat().st_size < path.stat().st_size
    assert export.benchmark(path, runs=20, warmup=2)["p95_ms"] > 0

    session = export.session(out / "prosody_encoder.onnx")
    centroid = enrolment.enrol(lambda x: session.run(None, {"prosody": x})[0], store.prosody[1:11].numpy())
    assert np.linalg.norm(centroid) == pytest.approx(1.0, abs=1e-5)
    obs = Observation(
        0,
        1,
        "stroke_head",
        np.random.default_rng(0).random((64, 64), np.float32),
        store.prosody[1].numpy(),
        100.0,
        42.0,
        "upright",
        9.0,
        30.0,
    )
    start = LatentSnapshot(0, 0, 0, (0.25, 0.25, 0.25, 0.25), None, 1)
    a: LatentEngine = OnnxEngine(path, centroid)
    b: LatentEngine = TorchEngine(net, centroid)
    ra, rb = a.step(obs, start), b.step(obs, start)
    assert ra.snapshot.valence == pytest.approx(rb.snapshot.valence, abs=1e-4)
    np.testing.assert_allclose(ra.logits, rb.logits, atol=1e-4)


def test_enrolment_drift_and_storage(tmp_path: Path) -> None:
    c = enrolment.unit(np.ones(8, np.float32))
    near, accepted = enrolment.update_centroid(c, c + 0.05 * np.arange(8, dtype=np.float32) / 8)
    assert accepted and near @ c > 0.99
    assert not enrolment.update_centroid(c, -c)[1]
    assert not enrolment.update_centroid(c, c, anchor=-c)[1]
    enrolment.save_centroid(tmp_path / "c.npy", c)
    np.testing.assert_array_equal(enrolment.load_centroid(tmp_path / "c.npy"), c)
    with pytest.raises(ValueError):
        enrolment.enrol(lambda x: x, np.zeros((0, 8), np.float32))


def test_atomic_checkpoint_keeps_old_file_on_crash(tmp_path: Path) -> None:
    target = tmp_path / "f.txt"
    target.write_text("old")

    @atomic_checkpoint
    def crash(path: Path) -> None:
        path.write_text("half")
        raise RuntimeError

    with pytest.raises(RuntimeError):
        crash(target)
    assert target.read_text() == "old" and list(tmp_path.iterdir()) == [target]


def test_latency_budget_strict_and_profile() -> None:
    @latency_budget_ms(0.0, strict=True)
    def slow() -> int:
        return 1

    with pytest.raises(LatencyBudgetExceeded):
        slow()
    with inference_profile() as profile:
        torch.ones(10).sum()
    assert profile.elapsed_ms > 0


def test_sampler_penalises_repeats() -> None:
    sampler = GestureSampler()
    logits = np.zeros(12)
    first = sampler.sample(logits)
    from mofmind.domain.snapshots import GESTURES, GesturePrimitive

    assert sampler.probabilities(logits)[GESTURES.index(first.name)] < 1 / 12
    with pytest.raises(ValueError):
        GesturePrimitive("dance")
