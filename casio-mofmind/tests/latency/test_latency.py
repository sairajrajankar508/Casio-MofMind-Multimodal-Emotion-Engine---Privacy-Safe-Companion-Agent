"""Gate: ONNX full step P95 <= 15 ms, single thread."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mofmind.core.paths import MODELS
from mofmind.models import export
from mofmind.models.network import MofBrainNet


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if (MODELS / "mofbrain.onnx").exists():
        return MODELS / "mofbrain.onnx"
    return export.export_onnx(MofBrainNet(), tmp_path_factory.mktemp("onnx"))


def test_onnx_step_p95(onnx_path: Path) -> None:
    assert export.benchmark(onnx_path, runs=500)["p95_ms"] <= 15.0


def test_pytest_benchmark_step(onnx_path: Path, benchmark: Any) -> None:
    session = export.session(onnx_path)
    feeds = export.feeds(export.example_inputs(1))
    benchmark(session.run, None, feeds)
    assert benchmark.stats.stats.median < 0.015
