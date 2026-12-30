"""Contracts for the RefereeAI pipeline."""

from __future__ import annotations

import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Outcome = Literal[
    "exact_match",          # the claimed violation is in the L2M at that moment
    "different_violation",  # something else was reviewed at that moment
    "not_reviewed",         # report exists, nothing in it at that moment
    "outside_coverage",     # not a moment (or game) the L2M covers
    "report_unavailable",   # we have no report and can't say why, or it's too early
    "needs_clarification",
]


class ParsedQuery(BaseModel):
    """What the LLM extracts, as the user said it. Every field is untrusted
    text: nothing here reaches SQL until resolve.py has matched it to a
    canonical id. extra='forbid' so a chatty model fails loudly."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    player: str | None = Field(default=None, max_length=80)
    team: str | None = Field(default=None, max_length=80)
    opponent: str | None = Field(default=None, max_length=80)
    game_date: str | None = Field(default=None, max_length=80)
    period: str | None = Field(default=None, max_length=40)
    game_clock: str | None = Field(default=None, max_length=80)
    call_type: str | None = Field(default=None, max_length=80)


class Choices(BaseModel):
    """Ids picked by answering a clarifying question. Client-supplied, so the
    resolver checks each one exists and fits before using it."""

    model_config = ConfigDict(extra="forbid")

    game_id: str | None = Field(default=None, max_length=20)
    player_id: int | None = None
    period: int | None = Field(default=None, ge=1, le=20)


class ClarifyOption(BaseModel):
    label: str
    choice: Choices


class CitedCall(BaseModel):
    """One L2M row as shown to the user."""

    l2m_call_id: int
    game_id: str
    game_label: str
    game_date: datetime.date
    period: str
    clock: str
    call_type: str
    call_rating: str | None
    ruling: str
    committing: str
    disadvantaged: str
    comment: str
    link: str


class ChatAnswer(BaseModel):
    outcome: Outcome
    reason: str = Field(description="Machine-readable detail behind the outcome.")
    text: str
    citations: list[CitedCall] = []
    options: list[ClarifyOption] = []
    game_id: str | None = None
