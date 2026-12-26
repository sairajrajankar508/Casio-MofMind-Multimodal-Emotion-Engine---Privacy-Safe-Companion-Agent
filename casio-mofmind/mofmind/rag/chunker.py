"""Chunk care manuals by section, keeping category, applies_when and limits metadata."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mofmind.core.paths import MANUALS


@dataclass(slots=True, frozen=True)
class Chunk:
    doc_id: str
    category: str
    title: str
    body: str
    applies_when: dict[str, Any] = field(default_factory=dict)
    limits: dict[str, float] | None = None
    do_not: tuple[str, ...] = ()

    @property
    def indexed_text(self) -> str:
        return f"{self.title}. {self.body}"


def _split(body: str, max_words: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", body.strip())
    parts: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join([*current, sentence]).split()) > max_words:
            parts.append(" ".join(current))
            current = []
        current.append(sentence)
    parts.append(" ".join(current))
    return parts


def load_chunks(path: Path = MANUALS, max_words: int = 90) -> list[Chunk]:
    docs = json.loads(path.read_text(encoding="utf-8"))
    return [
        Chunk(
            doc_id=d["doc_id"],
            category=d["category"],
            title=d.get("title", d["doc_id"]),
            body=part,
            applies_when=d.get("applies_when", {}),
            limits=d.get("limits") or None,
            do_not=tuple(d.get("do_not", ())),
        )
        for d in docs
        for part in _split(d["text"], max_words)
    ]
