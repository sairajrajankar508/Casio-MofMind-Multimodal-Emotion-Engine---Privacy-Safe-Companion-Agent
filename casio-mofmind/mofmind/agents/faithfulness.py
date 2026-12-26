"""Claim extraction: each diary feeling or event must be backed by a trajectory field."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from mofmind.agents.schemas import Trajectory


@dataclass(slots=True, frozen=True)
class Claim:
    span: str
    kind: str
    supported: bool


def _today(t: Trajectory) -> tuple[float, float]:
    return t.mean_va_by_day[-1]


def _lonely(t: Trajectory) -> bool:
    recent = [a for a in t.anomalies if a.type == "neglect" and a.day >= t.device_day - 6]
    return bool(recent) or any(v < 0 for v, _ in t.mean_va_by_day)


RULES: tuple[tuple[str, str, Callable[[Trajectory], bool]], ...] = (
    (
        "happy",
        r"\b(happy|joy(ful)?|delighted|glad|cheer(ful|y))\b",
        lambda t: max(v for v, _ in t.mean_va_by_day) > 0.1,
    ),
    (
        "excited",
        r"\b(excited|lively|bouncy|wiggled with energy)\b",
        lambda t: max(a for _, a in t.mean_va_by_day) > 0.05,
    ),
    (
        "calm",
        r"\b(calm|peaceful|relaxed|safe|cosy|cozy)\b",
        lambda t: max(v for v, _ in t.mean_va_by_day) > -0.1,
    ),
    ("sad", r"\b(sad|lonely|long and quiet|curled up|missed)\b", _lonely),
    ("sleepy", r"\b(sleepy|drowsy|dozed)\b", lambda t: min(a for _, a in t.mean_va_by_day) < 0.15),
    (
        "startled",
        r"\b(startled|frightened|scared|jumpy)\b",
        lambda t: bool({"rough_handling", "startle_noise", "upside_down_flip"} & set(t.events_today)),
    ),
    ("stroked", r"\b(stroke[ds]?|stroking)\b", lambda t: "stroke_head" in t.events_today),
    ("hugged", r"\b(hug(ged|s)?|cuddle[ds]?)\b", lambda t: "hug" in t.events_today),
    ("patted", r"\b(pat(ted|s)?|tap(ped|s)?)\b", lambda t: "pat_tap" in t.events_today),
    ("played", r"\b(tickle[ds]?|we played)\b", lambda t: "play" in t.events_today),
    ("familiar", r"\b(familiar|know(n)? best)\b", lambda t: (t.owner_familiarity_mean or 0.0) > 0.4),
    ("shy", r"\b(shy|timid)\b", lambda t: t.personality_delta_7d.shy > 0 or t.personality_now.shy >= 0.25),
)


def extract_claims(entry: str, trajectory: Trajectory) -> list[Claim]:
    claims: list[Claim] = []
    for kind, pattern, check in RULES:
        match = re.search(pattern, entry, re.IGNORECASE)
        if match:
            claims.append(Claim(match.group(0), kind, check(trajectory)))
    return claims


def faithfulness(entry: str, trajectory: Trajectory) -> float:
    """Share of extracted claims supported by the latent trajectory (1.0 if none)."""
    claims = extract_claims(entry, trajectory)
    if not claims:
        return 1.0
    return sum(c.supported for c in claims) / len(claims)
