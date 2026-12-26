"""MofLifeDiaryAndCarePlanner: turns latent facts and care documents into a DiaryDraft."""

from __future__ import annotations

import json

from mofmind.agents.prompts import load_prompt
from mofmind.agents.schemas import DiaryDraft, Trajectory
from mofmind.core.protocols import Hit, LLMProvider, Message

SAFE_ENTRY = (
    "Today I rested in the soft light. I wiggled a little and tilted my head. "
    "I hope there is time with your favourite people too."
)
SAFE_IDEA = "Offer a few slow, gentle strokes from head to back."
SAFE_DOC = "NUR-MORNING-01"


class MofLifeDiaryAndCarePlanner:
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    async def draft(self, trajectory: Trajectory, hits: list[Hit], hint: str = "") -> DiaryDraft:
        facts = {
            "trajectory": trajectory.model_dump(mode="json"),
            "rag_hits": [{"doc_id": h.doc_id, "body": h.body} for h in hits],
        }
        system = (
            load_prompt("diary")
            .replace("{trajectory_json}", "in the user message")
            .replace("{rag_hits}", "in the user message")
        )
        if hint:
            system += f"\nA reviewer rejected the previous draft: {hint}"
        result = await self.provider.complete(
            [Message("system", system), Message("user", json.dumps(facts))], response_model=DiaryDraft
        )
        if not isinstance(result.parsed, DiaryDraft):
            raise ValueError("provider returned no DiaryDraft")
        return result.parsed

    @staticmethod
    def safe_template() -> DiaryDraft:
        """Deterministic fallback used when the model fails or cannot pass the critic."""
        return DiaryDraft(entry=SAFE_ENTRY, care_ideas=[SAFE_IDEA], care_tip_ids=[SAFE_DOC])
