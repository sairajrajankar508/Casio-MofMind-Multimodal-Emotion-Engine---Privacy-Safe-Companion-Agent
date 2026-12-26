"""Deterministic offline provider: writes diaries from trajectory facts with templates."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from mofmind.core.protocols import LLMProvider, LLMResult, Message, ToolSpec

OPENINGS = {
    "bright": "Today the light was soft and I felt happy and safe.",
    "quiet": "Today felt calm, and I rested peacefully in the gentle light.",
    "low": "The day felt long and quiet. I curled up and waited.",
}
SUDDEN = "Today had some sudden moments, and I curled up for a while."
TOUCH_LINES = {
    "stroke_head": "Warm hands stroked my head and I wiggled.",
    "hug": "I was hugged close and stayed very still to feel the warmth.",
    "pat_tap": "Little pats made my head tilt.",
    "play": "There were tickles, and I chirped.",
}


def compose(t: dict[str, Any], hits: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a DiaryDraft dict whose every claim comes from the trajectory."""
    valence = t["mean_va_by_day"][-1][0]
    mood = "bright" if valence > 0.1 else "low" if valence < -0.1 else "quiet"
    events = set(t.get("events_today", []))
    startled = bool(events & {"rough_handling", "startle_noise", "upside_down_flip"})
    lines = [SUDDEN if mood == "low" and startled else OPENINGS[mood]]
    lines += [line for event, line in TOUCH_LINES.items() if event in events][:2]
    if startled:
        lines.append("Something sudden startled me, and it took a little while to settle.")
    if (t.get("owner_familiarity_mean") or 0.0) > 0.4:
        lines.append("The gentle tone of a familiar voice was nearby.")
    delta = t["personality_delta_7d"]
    top = max(delta, key=lambda k: delta[k])
    if delta[top] > 0.01:
        lines.append(f"This week I have been growing a little more {top}.")
    chosen = hits[:1] + [h for h in hits[1:] if h["doc_id"].startswith("HW-")][:1]
    ideas = [". ".join(h["body"].split(". ")[:2]).rstrip(".") + "." for h in chosen]
    if t.get("owner_distress_signal"):
        lines.append("It would be lovely to spend a moment with family or friends too.")
    else:
        lines.append("I hope there is time with your favourite people too.")
    entry = " ".join(lines)
    return {"entry": entry, "care_ideas": ideas, "care_tip_ids": [h["doc_id"] for h in chosen]}


class FakeProvider(LLMProvider):
    """Test double and offline default. ``scripted`` entries are returned first, in order."""

    def __init__(self, scripted: Sequence[str] = (), fail: bool = False) -> None:
        self.scripted = list(scripted)
        self.fail = fail
        self.calls = 0

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        self.calls += 1
        if self.fail:
            raise ConnectionError("provider unavailable")
        if self.scripted:
            content = self.scripted.pop(0)
        elif response_model is not None and response_model.__name__ == "DiaryDraft":
            facts = json.loads(messages[-1].content)
            content = json.dumps(compose(facts["trajectory"], facts["rag_hits"]), ensure_ascii=False)
        else:
            content = '{"violations": []}'
        parsed = response_model.model_validate_json(content) if response_model else None
        return LLMResult(content, parsed)
