"""
LLMProvider over Gemini's REST API (plain urllib, like the Ollama client).

Uses generateContent rather than the newer Interactions API: it is still
supported, and it is stateless, whereas Interactions stores requests by
default. Free-tier prompts may be used by Google to improve its products.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from app.config import settings
from app.llm.base import LLMError, LLMResult

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# maxOutputTokens includes any thinking tokens, so leave them room.
THINKING_ALLOWANCE = 512


class GeminiProvider:
    name = "gemini"

    def __init__(self) -> None:
        if not settings.gemini_api_key:
            raise LLMError("LLM_PROVIDER=gemini needs GEMINI_API_KEY")
        self.model = settings.gemini_model

    def complete_json(self, *, system: str, prompt: str, schema: dict[str, Any],
                      max_tokens: int) -> LLMResult:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": max_tokens + THINKING_ALLOWANCE,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }
        req = urllib.request.Request(
            URL.format(model=self.model),
            data=json.dumps(body).encode("utf-8"),
            # Header, not ?key=, so the key can't end up in a logged URL.
            headers={"Content-Type": "application/json",
                     "x-goog-api-key": settings.gemini_api_key or ""},
        )
        try:
            with urllib.request.urlopen(req, timeout=settings.llm_timeout_seconds) as r:
                raw = json.load(r)
            text = "".join(p.get("text", "")
                           for p in raw["candidates"][0]["content"]["parts"]
                           if not p.get("thought"))
            data = json.loads(text)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            raise LLMError(f"gemini: HTTP {e.code}: {detail}") from e
        except (OSError, KeyError, IndexError, TypeError, ValueError) as e:
            raise LLMError(f"gemini: {type(e).__name__}: {e}") from e
        usage = raw.get("usageMetadata") or {}
        return LLMResult(
            data, self.model, usage.get("promptTokenCount") or 0,
            (usage.get("candidatesTokenCount") or 0) + (usage.get("thoughtsTokenCount") or 0),
        )
