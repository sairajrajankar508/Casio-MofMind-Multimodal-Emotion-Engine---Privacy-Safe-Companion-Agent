"""ONNX export (opset 17), PyTorch parity, dynamic int8 quantisation and latency benchmark."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import torch

from mofmind.models.network import MofBrainNet, StepGraph, count_parameters

INPUTS = ["touch", "context", "prosody", "centroid", "h_prev", "pi_prev", "day", "tau"]
OUTPUTS = ["va", "pi", "logits", "h_next", "familiarity"]


def example_inputs(seed: int = 0, hidden: int = 96) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    context = torch.rand(1, 4, 64, generator=g)
    context[:, 1, 4:9] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    centroid = torch.randn(1, 64, generator=g)
    return (
        torch.rand(1, 64, 64, generator=g),
        context,
        torch.randn(1, 128, generator=g),
        centroid / centroid.norm(),
        torch.randn(1, 1, hidden, generator=g) * 0.3,
        torch.softmax(torch.randn(1, 4, generator=g), -1),
        torch.randint(1, 51, (1,), generator=g).float(),
        torch.rand(1, generator=g) + 0.5,
    )


def export_onnx(net: MofBrainNet, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    net.eval()
    path = out_dir / "mofbrain.onnx"
    # MultiheadAttention's fused fast path has no ONNX symbol.
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        torch.onnx.export(
            StepGraph(net).eval(),
            example_inputs(),
            str(path),
            opset_version=17,
            input_names=INPUTS,
            output_names=OUTPUTS,
            dynamo=False,
        )
        torch.onnx.export(
            net.prosody,
            (torch.zeros(1, 128),),
            str(out_dir / "prosody_encoder.onnx"),
            opset_version=17,
            input_names=["prosody"],
            output_names=["z"],
            dynamic_axes={"prosody": {0: "n"}, "z": {0: "n"}},
            dynamo=False,
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    return path


def quantise(path: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out = path.with_name(path.stem + ".int8.onnx")
    quantize_dynamic(str(path), str(out), weight_type=QuantType.QInt8)
    return out


def session(path: Path, threads: int = 1) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def feeds(inputs: tuple[torch.Tensor, ...]) -> dict[str, npt.NDArray[Any]]:
    return {name: t.numpy() for name, t in zip(INPUTS, inputs, strict=True)}


@torch.no_grad()
def parity(net: MofBrainNet, path: Path, steps: int = 500) -> float:
    """Largest absolute PyTorch-vs-ONNX output difference over ``steps`` random inputs."""
    graph = StepGraph(net).eval()
    run = session(path)
    worst = 0.0
    for seed in range(steps):
        inputs = example_inputs(seed)
        expected = graph(*inputs)
        actual = run.run(None, feeds(inputs))
        worst = max(
            worst, *(float(np.abs(e.numpy() - a).max()) for e, a in zip(expected, actual, strict=True))
        )
    return worst


def benchmark(path: Path, runs: int = 2000, warmup: int = 100) -> dict[str, float]:
    run = session(path)
    data = feeds(example_inputs(1))
    for _ in range(warmup):
        run.run(None, data)
    times = np.empty(runs)
    for i in range(runs):
        start = time.perf_counter_ns()
        run.run(None, data)
        times[i] = (time.perf_counter_ns() - start) / 1e6
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
    }


def export_all(net: MofBrainNet, out_dir: Path) -> dict[str, Any]:
    fp32 = export_onnx(net, out_dir)
    int8 = quantise(fp32)
    return {
        "parameters": count_parameters(net),
        "parity_max_abs": parity(net, fp32),
        "parity_int8_max_abs": parity(net, int8, steps=100),
        "size_fp32_mb": fp32.stat().st_size / 2**20,
        "size_int8_mb": int8.stat().st_size / 2**20,
        "latency_fp32": benchmark(fp32),
        "latency_int8": benchmark(int8),
    }
