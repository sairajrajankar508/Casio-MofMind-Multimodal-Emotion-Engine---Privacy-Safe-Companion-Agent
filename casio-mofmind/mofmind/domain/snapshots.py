"""Slots dataclasses exchanged between engine, state machine and bus."""

from __future__ import annotations

from dataclasses import dataclass

TRAITS = ("cheerful", "shy", "energetic", "affectionate")

GESTURES = (
    "tilt_up_slow",
    "tilt_left",
    "tilt_right",
    "nuzzle_left",
    "shake_small",
    "curl_down",
    "look_around",
    "freeze",
    "chirp_happy_short",
    "chirp_happy_long",
    "chirp_sleepy",
    "chirp_startle",
)
AFFECTIONATE_GESTURES = ("tilt_up_slow", "nuzzle_left", "chirp_happy_short", "chirp_happy_long")

EVENTS = (
    "stroke_head",
    "hug",
    "pat_tap",
    "play",
    "rough_handling",
    "startle_noise",
    "upside_down_flip",
    "picked_up",
    "set_down",
)
TOUCH_EVENTS = EVENTS[:5]
POSTURES = ("upright", "tilted", "upside_down", "held")


def attachment_stage(day: int) -> str:
    if day < 10:
        return "newborn"
    if day < 25:
        return "bonding"
    if day < 50:
        return "familiar"
    return "mature"


@dataclass(slots=True, frozen=True)
class LatentSnapshot:
    ts_ms: int
    valence: float
    arousal: float
    personality: tuple[float, float, float, float]  # cheerful, shy, energetic, affectionate
    familiarity: float | None
    day: int


@dataclass(slots=True, frozen=True)
class GesturePrimitive:
    name: str
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.name not in GESTURES:
            raise ValueError(f"unknown gesture primitive: {self.name}")
