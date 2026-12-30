"""Text embeddings behind a small interface. fastembed is imported lazily so
the API can start, and tests can run, without loading a model."""

from __future__ import annotations

import html
from functools import lru_cache
from typing import Protocol, Sequence

from app.config import settings


class Embedder(Protocol):
    model_name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class FastEmbedder:
    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(list(texts))]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return FastEmbedder(settings.embedding_model)


def call_document(call_type: str, committing: str, disadvantaged: str,
                  comment: str) -> str:
    """The text embedded for one L2M row. No clock or ruling: SQL handles the
    clock, and a ruling would pull unrelated rows together."""
    people = " / ".join(p for p in (committing, disadvantaged) if p)
    return f"{call_type.strip()}. {people}. {html.unescape(comment).strip()}"
