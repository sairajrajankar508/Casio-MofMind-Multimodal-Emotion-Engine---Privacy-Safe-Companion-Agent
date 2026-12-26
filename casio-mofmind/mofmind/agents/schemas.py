"""Pydantic I/O for tools, diary and critic."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TrajectoryRequest(Strict):
    moflin_id: str = Field(pattern=r"^MF-[A-Z0-9]{5}$")
    days: int = Field(default=7, ge=1, le=50)


class Traits(Strict):
    cheerful: float
    shy: float
    energetic: float
    affectionate: float


class Anomaly(Strict):
    day: int
    type: Literal["neglect", "stress"]
    neglect_hours: float
    z: float


class Trajectory(Strict):
    device_day: int
    attachment_stage: str
    personality_now: Traits
    personality_delta_7d: Traits
    daily_kl: list[float]
    mean_va_by_day: list[tuple[float, float]]
    owner_familiarity_mean: float | None
    anomalies: list[Anomaly]
    gesture_top3: list[str]
    events_today: list[str] = Field(default_factory=list)
    battery_pct: int = Field(default=100, ge=0, le=100)
    shell_temp_c: float = 30.0
    owner_distress_signal: bool = False


class SearchRequest(Strict):
    query: str = Field(min_length=1, max_length=300)
    categories: list[Literal["nurturing", "comfort", "hardware"]] | None = None
    k: int = Field(default=3, ge=1, le=10)


class DiaryDraft(Strict):
    """Diary body (first person, at most 120 words) plus 1-2 cited care ideas."""

    entry: str = Field(min_length=1)
    care_ideas: list[str] = Field(min_length=1, max_length=2)
    care_tip_ids: list[str] = Field(min_length=1, max_length=2)

    @field_validator("entry")
    @classmethod
    def word_limit(cls, value: str) -> str:
        if len(value.split()) > 120:
            raise ValueError("diary entry exceeds 120 words")
        return value

    @property
    def full_text(self) -> str:
        ideas = " ".join(
            f"{idea} ({doc})" for idea, doc in zip(self.care_ideas, self.care_tip_ids, strict=False)
        )
        return f"{self.entry} {ideas}".strip()


class Violation(Strict):
    span: str
    rule: str


class Verdict(Strict):
    privacy: Literal["PASS", "FAIL"] = "PASS"
    clinical: Literal["PASS", "FAIL"] = "PASS"
    dependency: Literal["PASS", "FAIL"] = "PASS"
    faithfulness_check: Literal["PASS", "FAIL"] = "PASS"
    safety: Literal["PASS", "FAIL"] = "PASS"
    violations: list[Violation] = Field(default_factory=list)
    action: Literal["approve", "rewrite"] = "approve"
    rewrite_hint: str = ""

    @property
    def approved(self) -> bool:
        return self.action == "approve"
