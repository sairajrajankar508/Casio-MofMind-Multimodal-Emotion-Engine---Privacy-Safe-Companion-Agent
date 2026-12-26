"""Latency budget, privacy guard and atomic checkpoint decorators."""

from __future__ import annotations

import asyncio
import functools
import inspect
import os
import tempfile
import time
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any, ParamSpec, TypeVar, cast, overload

from mofmind.core.metrics import METRICS
from mofmind.core.privacy import inspect_payload

P = ParamSpec("P")
R = TypeVar("R")


class LatencyBudgetExceeded(RuntimeError):
    """Raised in strict mode when a call is slower than its budget."""


def latency_budget_ms(budget: float, *, strict: bool = False) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Time each call with ``perf_counter_ns`` and record it in the metrics histogram.

    Strict mode (argument or ``MOFMIND_STRICT_LATENCY=1``) raises when over budget.
    """

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        name = f"latency_ms.{func.__qualname__}"

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = time.perf_counter_ns()
            result = func(*args, **kwargs)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            METRICS.observe(name, elapsed)
            if elapsed > budget:
                METRICS.inc(f"over_budget.{func.__qualname__}")
                if strict or os.environ.get("MOFMIND_STRICT_LATENCY") == "1":
                    raise LatencyBudgetExceeded(f"{func.__qualname__}: {elapsed:.2f} ms > {budget} ms")
            return result

        return wrapper

    return decorate


@overload
def privacy_schema_guard(func: Callable[P, R]) -> Callable[P, R]: ...  # noqa: UP047


@overload
def privacy_schema_guard(  # noqa: UP047
    func: None = None, *, allow_fields: Collection[str] = ()
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def privacy_schema_guard(func: Any = None, *, allow_fields: Collection[str] = ()) -> Any:  # noqa: UP047
    """Inspect a function's return value and reject anything that could carry speech."""

    def decorate(inner: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(inner):

            @functools.wraps(inner)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                result = await inner(*args, **kwargs)
                inspect_payload(result, allow_fields)
                return result

            return cast(Callable[P, R], async_wrapper)

        @functools.wraps(inner)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            result = inner(*args, **kwargs)
            if not asyncio.iscoroutine(result):
                inspect_payload(result, allow_fields)
            return result

        return wrapper

    return decorate(func) if func is not None else decorate


def atomic_checkpoint(func: Callable[..., None]) -> Callable[..., None]:
    """Make ``func(path, ...)`` crash-safe: write a temp file, fsync, ``os.replace``."""

    @functools.wraps(func)
    def wrapper(path: str | os.PathLike[str], *args: Any, **kwargs: Any) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            func(tmp, *args, **kwargs)
            with tmp.open("r+b") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)

    return wrapper
