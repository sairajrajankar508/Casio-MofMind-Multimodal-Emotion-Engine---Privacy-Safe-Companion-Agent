"""``inference_profile()``: deterministic inference with latency and memory report."""

from __future__ import annotations

import contextlib
import random
import time
import tracemalloc
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(slots=True)
class ProfileResult:
    elapsed_ms: float = 0.0
    peak_kib: float = 0.0


@contextlib.contextmanager
def inference_profile(seed: int = 50, threads: int = 1) -> Iterator[ProfileResult]:
    """Run under ``torch.inference_mode`` with fixed seeds and thread count."""
    previous = torch.get_num_threads()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    result = ProfileResult()
    owns_trace = not tracemalloc.is_tracing()
    if owns_trace:
        tracemalloc.start()
    tracemalloc.reset_peak()
    start = time.perf_counter_ns()
    try:
        with torch.inference_mode():
            yield result
    finally:
        result.elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        result.peak_kib = tracemalloc.get_traced_memory()[1] / 1024
        if owns_trace:
            tracemalloc.stop()
        torch.set_num_threads(previous)
