"""LLMProvider over the local Ollama transport in ollama_client.py."""

from __future__ import annotations

from typing import Any

from app.config import settings
from app.llm.base import LLMError, LLMResult
from app.llm.ollama_client import OllamaError, generate, parse_json


class OllamaProvider:
    name = "ollama"

    def __init__(self) -> None:
        self.model = settings.ollama_model

    def complete_json(self, *, system: str, prompt: str, schema: dict[str, Any],
                      max_tokens: int) -> LLMResult:
        try:
            r = generate(prompt, model=self.model, system=system, json_schema=schema,
                         temperature=0.0, num_predict=max_tokens,
                         timeout=settings.llm_timeout_seconds)
            return LLMResult(parse_json(r.text), r.model,
                             r.prompt_eval_count or 0, r.eval_count or 0)
        except (OllamaError, OSError, ValueError) as e:
            raise LLMError(f"ollama: {e}") from e
