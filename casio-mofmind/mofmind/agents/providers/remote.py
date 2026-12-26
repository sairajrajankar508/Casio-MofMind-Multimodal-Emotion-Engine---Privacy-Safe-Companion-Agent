"""Ollama (local) and Anthropic providers behind :class:`LLMProvider`."""

from __future__ import annotations

import json
from collections.abc import Sequence

import httpx
from pydantic import BaseModel

from mofmind.core.protocols import LLMProvider, LLMResult, Message, ToolSpec


def _schema_hint(response_model: type[BaseModel] | None) -> str:
    if response_model is None:
        return ""
    return "\nReply with JSON only, matching this schema: " + json.dumps(response_model.model_json_schema())


def _parse(content: str, response_model: type[BaseModel] | None) -> LLMResult:
    if response_model is None:
        return LLMResult(content)
    start, end = content.find("{"), content.rfind("}")
    return LLMResult(content, response_model.model_validate_json(content[start : end + 1]))


class OllamaProvider(LLMProvider):
    def __init__(self, model: str = "llama3.2:3b", url: str = "http://localhost:11434") -> None:
        self.model, self.url = model, url

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        payload[0]["content"] += _schema_hint(response_model)
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{self.url}/api/chat", json={"model": self.model, "messages": payload, "stream": False}
            )
            resp.raise_for_status()
        return _parse(resp.json()["message"]["content"], response_model)


class AnthropicProvider(LLMProvider):
    """Requires the ``llm`` extra and ``ANTHROPIC_API_KEY``. Sends only latent facts."""

    def __init__(self, model: str = "claude-sonnet-5-6") -> None:
        import anthropic

        self.model = model
        self.client = anthropic.AsyncAnthropic()

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        system = "\n".join(m.content for m in messages if m.role == "system") + _schema_hint(response_model)
        turns = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        reply = await self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=turns,  # type: ignore[arg-type]
        )
        content = "".join(block.text for block in reply.content if block.type == "text")
        return _parse(content, response_model)
