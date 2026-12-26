"""Tiny in-process counters and histograms (no external metrics server)."""

from __future__ import annotations

from collections import Counter, defaultdict, deque


class Metrics:
    """Named counters plus bounded latency histograms."""

    def __init__(self, window: int = 10_000) -> None:
        self.counters: Counter[str] = Counter()
        self.histograms: defaultdict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))

    def inc(self, name: str, value: int = 1) -> None:
        self.counters[name] += value

    def observe(self, name: str, value: float) -> None:
        self.histograms[name].append(value)

    def percentile(self, name: str, q: float) -> float:
        """Nearest-rank percentile, ``q`` in [0, 100]; 0.0 when empty."""
        values = sorted(self.histograms.get(name, ()))
        if not values:
            return 0.0
        rank = round(q / 100 * (len(values) - 1))
        return values[rank]


METRICS = Metrics()
