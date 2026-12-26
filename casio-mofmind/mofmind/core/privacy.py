"""Speech-content detector shared by the decorator, the bus and the API."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Collection, Mapping
from functools import lru_cache
from typing import Any

from pydantic import BaseModel

from mofmind.core.paths import load_config


class PrivacyViolation(ValueError):
    """A payload carries a field or value that could hold speech."""


@lru_cache(maxsize=1)
def _rules() -> tuple[frozenset[str], tuple[re.Pattern[str], ...]]:
    cfg = load_config("privacy_patterns")
    fields = frozenset(str(f).lower() for f in cfg["forbidden_fields"])
    patterns = tuple(re.compile(p, re.IGNORECASE) for p in cfg["value_patterns"])
    return fields, patterns


def inspect_payload(obj: Any, allow_fields: Collection[str] = (), path: str = "$") -> None:
    """Recursively raise :class:`PrivacyViolation` for speech-bearing content.

    ``allow_fields`` exempts a field *name* (used for critic-approved diary frames and
    mentor-authored care documents, whose key is ``text``). Values are still checked,
    except under an allowed field, which the critic has already vetted.
    """
    fields, patterns = _rules()
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)

    if isinstance(obj, Mapping):
        for key, value in obj.items():
            name = str(key).lower()
            tokens = set(name.split("_"))
            if name in allow_fields:
                continue
            if name in fields or tokens & fields:
                raise PrivacyViolation(f"forbidden field name at {path}.{key}")
            inspect_payload(value, allow_fields, f"{path}.{key}")
    elif isinstance(obj, (list, tuple, set)):
        for i, value in enumerate(obj):
            inspect_payload(value, allow_fields, f"{path}[{i}]")
    elif isinstance(obj, bytes):
        raise PrivacyViolation(f"raw bytes are not allowed at {path}")
    elif isinstance(obj, str):
        for pattern in patterns:
            if pattern.search(obj):
                raise PrivacyViolation(f"speech-like value at {path}")
