"""Parsed question in, grounded answer out. The LLM steps (extraction before
this, wording after it) plug in around this function, not inside it."""

from __future__ import annotations

import datetime

from sqlalchemy.orm import Session

from app.chat.answer import render, render_clarify, render_outside
from app.chat.classify import classify
from app.chat.embeddings import Embedder
from app.chat.resolve import Clarify, OutsideWindow, resolve
from app.chat.retrieve import retrieve
from app.chat.schemas import ChatAnswer, Choices, ParsedQuery
from app.config import settings


def answer_query(
    session: Session,
    query: ParsedQuery,
    *,
    today: datetime.date,
    choices: Choices | None = None,
    embedder: Embedder | None = None,
    window_seconds: float | None = None,
) -> ChatAnswer:
    resolved = resolve(session, query, today=today, choices=choices)
    if isinstance(resolved, Clarify):
        return render_clarify(resolved)
    if isinstance(resolved, OutsideWindow):
        return render_outside(resolved)
    pad = settings.chat_window_seconds if window_seconds is None else window_seconds
    found = retrieve(session, resolved, pad=pad, embedder=embedder)
    return render(resolved, classify(resolved, found, today=today))
