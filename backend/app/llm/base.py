"""
One interface over the LLM providers, so callers never import a vendor.

Pick one with LLM_PROVIDER. To add another: write a class with these fields
and `complete_json`, then add it to `get_provider`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

from app.config import settings


class LLMError(RuntimeError):
    """The provider is down, over quota, or returned something unusable."""


@dataclass(frozen=True)
class LLMResult:
    data: Any               # parsed JSON; the caller validates its shape
    model: str
    input_tokens: int
    output_tokens: int


class LLMProvider(Protocol):
    name: str
    model: str

    def complete_json(self, *, system: str, prompt: str, schema: dict[str, Any],
                      max_tokens: int) -> LLMResult:
        """`schema` must stay in the subset every provider accepts: plain
        types, properties, items, required. Use "" for a missing string
        instead of null."""
        ...


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    """0 unless prices are configured: Ollama and Gemini's free tier are free."""
    return (input_tokens * settings.llm_input_usd_per_mtok
            + output_tokens * settings.llm_output_usd_per_mtok) / 1_000_000


@lru_cache(maxsize=1)
def get_provider() -> LLMProvider:
    # Imported here so using one provider never needs the other's settings.
    if settings.llm_provider == "gemini":
        from app.llm.gemini import GeminiProvider
        return GeminiProvider()
    from app.llm.ollama import OllamaProvider
    return OllamaProvider()
