"""SSE frames. Only critic-approved drafts are ever streamed."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator

from mofmind.agents.graph import DiaryResult
from mofmind.core.decorators import privacy_schema_guard


@privacy_schema_guard(allow_fields=("text",))
def token_frame(token: str) -> dict[str, str]:
    return {"text": token}


@privacy_schema_guard
def done_frame(result: DiaryResult) -> dict[str, object]:
    verdict = result.verdict
    return {
        "critic": {"privacy": verdict.privacy, "clinical": verdict.clinical, "rewrites": result.rewrites},
        "care_tip_ids": result.draft.care_tip_ids,
        "faithfulness": round(result.faithfulness, 3),
        "fallback": result.fallback,
    }


async def diary_events(result: DiaryResult) -> AsyncIterator[dict[str, str]]:
    for token in re.findall(r"\S+\s*", result.draft.full_text):
        yield {"event": "token", "data": json.dumps(token_frame(token), ensure_ascii=False)}
    yield {"event": "done", "data": json.dumps(done_frame(result))}
