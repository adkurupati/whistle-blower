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
    # These three fall back to the whole message when the LLM misses them
    # (see extract.py), hence the length.
    game_date: str | None = Field(default=None, max_length=500)
    period: str | None = Field(default=None, max_length=500)
    game_clock: str | None = Field(default=None, max_length=500)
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
    citations: list[CitedCall] = Field(
        default=[], description="Every L2M row the answer relies on.")
    related: list[CitedCall] = Field(
        default=[], description="Similar review comments from the same game. "
                                "Suggestions only; the answer doesn't rely on them.")
    options: list[ClarifyOption] = []
    game_id: str | None = None


class ChatState(BaseModel):
    """What the conversation has established. The client sends it back
    unchanged, so nothing is stored; the server re-validates all of it."""

    model_config = ConfigDict(extra="forbid")

    query: ParsedQuery = ParsedQuery()
    choices: Choices = Choices()
    awaiting_reply: bool = Field(
        default=False, description="True when the last answer was a question.")


class ChatIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=500)
    state: ChatState | None = None
    choice: Choices | None = Field(
        default=None, description="Set when the user tapped a clarifying option.")
    timezone: str | None = Field(
        default=None, max_length=64,
        description="IANA name, so 'last night' means the user's last night.")


class ChatOut(ChatAnswer):
    state: ChatState


class L2MReportOut(BaseModel):
    status: Literal["report", "no_report", "unknown"] = Field(
        description="no_report: the NBA had none when we last checked. "
                    "unknown: we have never checked.")
    calls: list[CitedCall]
