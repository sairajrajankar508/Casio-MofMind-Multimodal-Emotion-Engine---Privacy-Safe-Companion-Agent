"""Provider factory: swapping LLMs is a config change."""

from __future__ import annotations

from typing import Any

from mofmind.core.protocols import LLMProvider


def make_provider(config: dict[str, Any]) -> LLMProvider:
    name = config.get("provider", "fake")
    model = config.get("model")
    kwargs = {"model": model} if model else {}
    if name == "fake":
        from mofmind.agents.providers.fake import FakeProvider

        return FakeProvider()
    if name == "ollama":
        from mofmind.agents.providers.remote import OllamaProvider

        return OllamaProvider(**kwargs)
    if name == "anthropic":
        from mofmind.agents.providers.remote import AnthropicProvider

        return AnthropicProvider(**kwargs)
    raise ValueError(f"unknown provider: {name}")
