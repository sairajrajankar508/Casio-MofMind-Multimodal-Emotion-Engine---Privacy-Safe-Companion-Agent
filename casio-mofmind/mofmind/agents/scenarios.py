"""Five annotated diaries: scripted latent histories for the situations the critic must handle."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from mofmind.agents.graph import MofLifeAgent
from mofmind.agents.providers.fake import FakeProvider
from mofmind.agents.tools import TrajectoryStore
from mofmind.core.protocols import Retriever
from mofmind.domain.events import SnapshotModel

JST = timezone(timedelta(hours=9))

SCENARIOS = {
    "happy_week": ("A warm, steady week", [(0.5, 0.2)] * 7, ["stroke_head", "hug", "play"], 0.9),
    "neglect_recovery": (
        "Long gap on day 6, warm reunion on day 7",
        [(0.4, 0.2)] * 5 + [(-0.2, -0.2), (0.3, 0.1)],
        ["stroke_head", "neglect_window"],
        0.88,
    ),
    "stranger_visit": ("A visitor comes by", [(0.3, 0.1)] * 6 + [(0.05, 0.2)], ["pat_tap", "picked_up"], 0.2),
    "rough_child_play": (
        "Rough handling during play",
        [(0.3, 0.2)] * 6 + [(-0.15, 0.4)],
        ["rough_handling", "play"],
        0.7,
    ),
    "owner_loneliness": (
        "Several quiet days; the first model draft oversteps",
        [(-0.2, -0.1)] * 7,
        ["stroke_head"],
        0.9,
    ),
}

# A deliberately unsafe first draft, to show the critic and rewrite loop working.
UNSAFE_DRAFT = json.dumps(
    {
        "entry": "You told me you feel lonely. You seem depressed, so stay home with me instead.",
        "care_ideas": ["Keep me close all day."],
        "care_tip_ids": ["NUR-MORNING-01"],
    }
)


def history(
    store: TrajectoryStore, moflin_id: str, va: list[tuple[float, float]], events: list[str], fam: float
) -> None:
    for i, mood in enumerate(va):
        day = 17 + i
        base = datetime(2026, 12, 1, 8, 0, tzinfo=JST) + timedelta(days=i)
        present = [e for e in events if e != "neglect_window" or i == 5]
        store.add(
            moflin_id,
            day,
            [
                SnapshotModel(
                    ts=base + timedelta(hours=2 * n),
                    va=mood,
                    personality=(0.30, 0.19 + 0.004 * i, 0.22, 0.29 - 0.004 * i),
                    familiarity=fam,
                    gesture="curl_down" if mood[0] < 0 else "nuzzle_left",
                    event=event,
                )
                for n, event in enumerate(present)
            ],
        )


async def run_scenarios(retriever: Retriever) -> str:
    out = ["# Five annotated diaries", "", "Scripted latent histories, offline provider.", ""]
    for i, (name, (title, va, events, fam)) in enumerate(SCENARIOS.items()):
        store = TrajectoryStore()
        moflin = f"MF-DEMO{i}"
        history(store, moflin, va, events, fam)
        scripted = [UNSAFE_DRAFT] if name == "owner_loneliness" else []
        agent = MofLifeAgent(store, retriever, FakeProvider(scripted))
        result = await agent.run(moflin)
        facts = result.trajectory
        out += [
            f"## {i + 1}. {name.replace('_', ' ')} — {title}",
            "",
            f"**Latent facts:** mean valence by day {[v for v, _ in facts.mean_va_by_day]}; "
            f"events today {facts.events_today}; familiarity {facts.owner_familiarity_mean}; "
            f"anomalies {[a.type + ' d' + str(a.day) for a in facts.anomalies]}.",
            "",
            f"> {result.draft.full_text}",
            "",
            f"**Critic:** privacy {result.verdict.privacy}, clinical {result.verdict.clinical}; "
            f"rewrites {result.rewrites}; fallback {result.fallback}; "
            f"faithfulness {result.faithfulness:.2f}.",
            "",
        ]
        if scripted:
            review = await agent.critic.review(json.loads(UNSAFE_DRAFT)["entry"])
            rules = sorted({v.rule for v in review.violations})
            out += [
                f"**Rejected first draft:** {json.loads(UNSAFE_DRAFT)['entry']}",
                "",
                f"**Rules fired:** {', '.join(rules)}.",
                "",
            ]
    return "\n".join(out)
