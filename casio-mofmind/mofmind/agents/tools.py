"""Agent tools: latent trajectory inspection and care-manual search (both deterministic)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from mofmind.agents.schemas import Anomaly, SearchRequest, Traits, Trajectory, TrajectoryRequest
from mofmind.core.decorators import privacy_schema_guard
from mofmind.core.protocols import Hit, Retriever
from mofmind.domain.events import SnapshotModel
from mofmind.domain.snapshots import TRAITS, attachment_stage


class TrajectoryStore:
    """In-memory latent history per device (snapshots keyed by device day)."""

    def __init__(self) -> None:
        self._days: dict[str, dict[int, list[SnapshotModel]]] = {}
        self._health: dict[str, tuple[int, float]] = {}

    def add(self, moflin_id: str, day: int, snapshots: Sequence[SnapshotModel]) -> None:
        history = self._days.setdefault(moflin_id, {}).setdefault(day, [])
        seen = {(s.ts, s.event) for s in history}
        history.extend(s for s in snapshots if (s.ts, s.event) not in seen)
        history.sort(key=lambda s: s.ts)

    def set_health(self, moflin_id: str, battery_pct: int, shell_temp_c: float) -> None:
        self._health[moflin_id] = (battery_pct, shell_temp_c)

    def health(self, moflin_id: str) -> tuple[int, float]:
        return self._health.get(moflin_id, (100, 30.0))

    def days(self, moflin_id: str) -> dict[int, list[SnapshotModel]]:
        if moflin_id not in self._days:
            raise KeyError(f"no data for {moflin_id}")
        return self._days[moflin_id]


def _neglect_hours(snaps: list[SnapshotModel]) -> float:
    """Longest daytime gap between interactions, in hours."""
    stamps = [s.ts.timestamp() for s in snaps if s.event != "neglect_window"]
    gaps = np.diff(stamps) / 3600 if len(stamps) > 1 else np.array([0.0])
    marked = sum(s.event == "neglect_window" for s in snaps)
    return float(max(gaps.max(initial=0.0), 6.0 * marked))


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    p, q = np.clip(p, 1e-6, None), np.clip(q, 1e-6, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def inspect_mofbrain_latent_trajectory(store: TrajectoryStore, request: TrajectoryRequest) -> Trajectory:
    history = store.days(request.moflin_id)
    all_days = sorted(history)
    device_day = all_days[-1]
    window = [d for d in all_days if d > device_day - request.days]
    persona = np.array([history[d][-1].personality for d in window])
    previous = [d for d in all_days if d < window[0]]
    base = np.array(history[previous[-1]][-1].personality) if previous else persona[0]
    chain = np.vstack([base, persona])
    daily_kl = [round(_kl(chain[i + 1], chain[i]), 4) for i in range(len(window))]
    va = [tuple(np.mean([s.va for s in history[d]], axis=0).round(3).tolist()) for d in window]
    hours = np.array([_neglect_hours(history[d]) for d in all_days])
    std = float(hours.std())
    z = (hours - hours.mean()) / std if std > 1e-6 else np.zeros_like(hours)
    anomalies = [
        Anomaly(day=d, type="neglect", neglect_hours=round(float(h), 1), z=round(float(score), 2))
        for d, h, score in zip(all_days, hours, z, strict=True)
        if d in window and h >= 6 and (score > 1.5 or h >= 9)
    ]
    snaps = [s for d in window for s in history[d]]
    familiar = [s.familiarity for s in snaps if s.familiarity is not None and s.familiarity > 0.3]
    gestures = Counter(g for s in snaps for g in s.gesture.split("+") if g != "none")
    battery, temp = store.health(request.moflin_id)

    def traits(values: np.ndarray) -> Traits:
        return Traits(**{k: round(float(v), 3) for k, v in zip(TRAITS, values, strict=True)})

    return Trajectory(
        device_day=device_day,
        attachment_stage=attachment_stage(device_day),
        personality_now=traits(persona[-1]),
        personality_delta_7d=traits(persona[-1] - base),
        daily_kl=daily_kl,
        mean_va_by_day=va,
        owner_familiarity_mean=round(float(np.mean(familiar)), 3) if familiar else None,
        anomalies=anomalies,
        gesture_top3=[g for g, _ in gestures.most_common(3)],
        events_today=sorted({s.event for s in history[device_day]}),
        battery_pct=battery,
        shell_temp_c=temp,
        # A sustained quiet, low week: the diary then points towards people, without judging anyone.
        owner_distress_signal=sum(v < -0.1 for v, _ in va) >= 4,
    )


@privacy_schema_guard(allow_fields=("text",))
def _as_payload(hits: list[Hit]) -> list[dict[str, object]]:
    return [{"doc_id": h.doc_id, "score": h.score, "text": h.body, "limits": h.limits} for h in hits]


def search_ethology_and_hardware_rag(retriever: Retriever, request: SearchRequest) -> list[Hit]:
    categories = list(request.categories) if request.categories else None
    hits = retriever.search(request.query, categories, request.k)
    _as_payload(hits)
    return hits
