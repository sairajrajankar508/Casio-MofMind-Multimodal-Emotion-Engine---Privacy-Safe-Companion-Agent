"""LangGraph loop: Planner -> Executor -> Diary -> Critic -> (rewrite <= 2) / template."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

import structlog
from langgraph.graph import END, START, StateGraph

from mofmind.agents.critic import PrivacyAndClinicalCritic
from mofmind.agents.diary import MofLifeDiaryAndCarePlanner
from mofmind.agents.faithfulness import faithfulness
from mofmind.agents.schemas import DiaryDraft, SearchRequest, Trajectory, TrajectoryRequest, Verdict
from mofmind.agents.tools import (
    TrajectoryStore,
    inspect_mofbrain_latent_trajectory,
    search_ethology_and_hardware_rag,
)
from mofmind.core.protocols import Hit, LLMProvider, Retriever

log = structlog.get_logger()


class AgentState(TypedDict, total=False):
    moflin_id: str
    days: int
    plan: list[SearchRequest]
    trajectory: Trajectory
    hits: list[Hit]
    draft: DiaryDraft
    verdict: Verdict
    rewrites: int
    fallback: bool


@dataclass(slots=True, frozen=True)
class DiaryResult:
    draft: DiaryDraft
    verdict: Verdict
    rewrites: int
    fallback: bool
    faithfulness: float
    trajectory: Trajectory
    first_verdict_ok: bool


def make_plan(t: Trajectory) -> list[SearchRequest]:
    """Deterministic planner: decide which care topics fit the trajectory."""
    delta = t.personality_delta_7d
    if t.anomalies:
        query = "quiet reunion after long absence, shy drift"
    elif "rough_handling" in t.events_today:
        query = "gentle care after rough handling with children"
    elif delta.shy > max(delta.energetic, delta.cheerful, 0.0):
        query = "encouraging a shy Moflin with slow gentle touch"
    elif delta.energetic > max(delta.cheerful, 0.0):
        query = "playful tickle time for a lively Moflin"
    elif t.attachment_stage == "newborn":
        query = "first days together praising favourite gestures"
    else:
        query = "gentle morning greeting and evening wind-down ritual"
    hardware = "battery charging when low" if t.battery_pct < 50 else "fur cleaning care"
    if t.shell_temp_c >= 38:
        hardware = "thermal cut-off shell too warm"
    return [
        SearchRequest(query=query, categories=["nurturing", "comfort"], k=2),
        SearchRequest(query=hardware, categories=["hardware"], k=1),
    ]


class MofLifeAgent:
    def __init__(
        self,
        store: TrajectoryStore,
        retriever: Retriever,
        provider: LLMProvider,
        critic: PrivacyAndClinicalCritic | None = None,
        max_rewrites: int = 2,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.planner = MofLifeDiaryAndCarePlanner(provider)
        self.critic = critic or PrivacyAndClinicalCritic()
        self.max_rewrites = max_rewrites
        self.graph = self._build()

    def _plan(self, state: AgentState) -> dict[str, Any]:
        request = TrajectoryRequest(moflin_id=state["moflin_id"], days=state.get("days", 7))
        trajectory = inspect_mofbrain_latent_trajectory(self.store, request)
        return {"trajectory": trajectory, "plan": make_plan(trajectory), "rewrites": 0, "fallback": False}

    def _execute(self, state: AgentState) -> dict[str, Any]:
        hits = [h for req in state["plan"] for h in search_ethology_and_hardware_rag(self.retriever, req)]
        return {"hits": hits}

    async def _diary(self, state: AgentState) -> dict[str, Any]:
        previous = state.get("verdict")
        try:
            draft = await self.planner.draft(
                state["trajectory"], state["hits"], previous.rewrite_hint if previous else ""
            )
        except Exception as exc:  # any provider failure must still yield a safe diary
            log.warning("diary_provider_failed", error=type(exc).__name__)
            return {"draft": self.planner.safe_template(), "fallback": True}
        return {"draft": draft}

    def _limits(self, hits: list[Hit]) -> dict[str, float]:
        limits: dict[str, float] = {}
        for hit in hits:
            limits.update(hit.limits or {})
        return limits

    async def _critic(self, state: AgentState) -> dict[str, Any]:
        verdict = await self.critic.review(
            state["draft"],
            state["trajectory"],
            self._limits(state["hits"]),
            allowed_docs=None if state["fallback"] else {h.doc_id for h in state["hits"]},
        )
        return {"verdict": verdict}

    def _route(self, state: AgentState) -> str:
        if state["verdict"].approved or state["fallback"]:
            return "done"
        return "rewrite" if state["rewrites"] < self.max_rewrites else "fallback"

    def _count(self, state: AgentState) -> dict[str, Any]:
        return {"rewrites": state["rewrites"] + 1}

    def _fallback(self, state: AgentState) -> dict[str, Any]:
        return {"draft": self.planner.safe_template(), "fallback": True, "verdict": Verdict()}

    def _build(self) -> Any:
        g: Any = StateGraph(AgentState)
        g.add_node("planner", self._plan)
        g.add_node("executor", self._execute)
        g.add_node("diary", self._diary)
        g.add_node("critic", self._critic)
        g.add_node("rewrite", self._count)
        g.add_node("fallback", self._fallback)
        g.add_edge(START, "planner")
        g.add_edge("planner", "executor")
        g.add_edge("executor", "diary")
        g.add_edge("diary", "critic")
        g.add_conditional_edges(
            "critic", self._route, {"done": END, "rewrite": "rewrite", "fallback": "fallback"}
        )
        g.add_edge("rewrite", "diary")
        g.add_edge("fallback", END)
        return g.compile()

    async def run(self, moflin_id: str, days: int = 7) -> DiaryResult:
        state: AgentState = await self.graph.ainvoke({"moflin_id": moflin_id, "days": days})
        draft, verdict = state["draft"], state["verdict"]
        return DiaryResult(
            draft=draft,
            verdict=verdict,
            rewrites=state["rewrites"],
            fallback=state["fallback"],
            faithfulness=faithfulness(draft.entry, state["trajectory"]),
            trajectory=state["trajectory"],
            first_verdict_ok=state["rewrites"] == 0 and not state["fallback"],
        )
