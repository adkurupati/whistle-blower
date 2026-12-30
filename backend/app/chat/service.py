"""
RefereeAI end to end: message -> extract -> resolve -> retrieve -> classify
-> word. `answer_query` is the part with no LLM in it, which is what the eval
and most tests exercise.
"""

from __future__ import annotations

import datetime
import logging
import time
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.orm import Session

from app.chat import extract as ex
from app.chat import wording
from app.chat.answer import cite, compose, render, render_clarify, render_outside
from app.chat.classify import Decision, classify
from app.chat.clock import parse_moment
from app.chat.dates import resolve_dates
from app.chat.embeddings import Embedder
from app.chat.resolve import (
    Clarify, OutsideWindow, Resolved, match_call_type, match_players, match_teams,
    merge_choices, players_in, resolve,
)
from app.chat.retrieve import Retrieval, retrieve
from app.chat.schemas import ChatAnswer, ChatIn, ChatOut, ChatState, Choices, ParsedQuery
from app.config import settings
from app.llm.base import LLMError, LLMProvider, LLMResult

log = logging.getLogger(__name__)
MAX_RELATED = 2


@dataclass
class Usage:
    """One chat turn's timings and tokens, for chat_query_log."""
    extract_ms: int = 0
    answer_ms: int = 0
    word_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # template: no LLM wording tried. llm: used. rejected/failed: tried, and
    # the template was sent instead.
    wording: Literal["template", "llm", "rejected", "failed"] = "template"
    wording_problem: str | None = None
    rejected_text: str | None = None  # for the eval; never logged

    def add(self, r: LLMResult) -> None:
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens


@dataclass
class _Worked:
    answer: ChatAnswer
    resolved: Resolved | None = None
    decision: Decision | None = None


def _related(q: Resolved, d: Decision, r: Retrieval) -> list:
    """Similar comments, offered only when there was no direct answer."""
    if d.outcome != "not_reviewed":
        return []
    shown = {e.id for e in d.primary + d.elsewhere}
    hits = [e for e in r.semantic if e.id not in shown
            and (q.player_id is None or e.involves_player)]
    return [cite(e, q.game) for e in hits[:MAX_RELATED]]


def _work(
    session: Session, query: ParsedQuery, *, today: datetime.date,
    choices: Choices | None, embedder: Embedder | None, window_seconds: float | None,
) -> _Worked:
    resolved = resolve(session, query, today=today, choices=choices)
    if isinstance(resolved, Clarify):
        return _Worked(render_clarify(resolved))
    if isinstance(resolved, OutsideWindow):
        return _Worked(render_outside(resolved))
    pad = settings.chat_window_seconds if window_seconds is None else window_seconds
    found = retrieve(session, resolved, pad=pad, embedder=embedder)
    decision = classify(resolved, found, today=today)
    answer = render(resolved, decision)
    answer.related = _related(resolved, decision, found)
    return _Worked(answer, resolved, decision)


def answer_query(
    session: Session, query: ParsedQuery, *, today: datetime.date,
    choices: Choices | None = None, embedder: Embedder | None = None,
    window_seconds: float | None = None,
) -> ChatAnswer:
    """Parsed question in, grounded answer out. No LLM."""
    return _work(session, query, today=today, choices=choices, embedder=embedder,
                 window_seconds=window_seconds).answer


def _ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


OFF_TOPIC = ("I can only answer questions about plays in the NBA's Last Two Minute "
             "reports. Try a player, the call, the time left and the game, like "
             "“did Tatum travel with 1:10 left in the 4th vs the Knicks last night?”")


def _recognizes(session: Session, q: ParsedQuery, today: datetime.date) -> bool:
    """Did the message contain anything we can act on? Being non-empty isn't
    enough: a model will happily file "chipotle" under opponent."""
    if any(match_teams(t) for t in (q.team, q.opponent) if t):
        return True
    if q.call_type and match_call_type(q.call_type)[1]:
        return True
    moment = parse_moment(q.game_clock, q.period)
    if moment.has_clock or moment.period is not None:
        return True
    if q.game_date and resolve_dates(q.game_date, today):
        return True
    return bool(q.player and match_players(q.player, players_in(session, None)))


def next_state(
    session: Session, provider: LLMProvider, turn: ChatIn, *,
    today: datetime.date, usage: Usage,
) -> ChatState | None:
    """Combine this turn with what came before. None if the message had
    nothing in it to combine: without that check, merging nothing into the
    last question just answers the last question again."""
    prev = turn.state or ChatState()
    if turn.choice is not None:
        # A tapped option is already structured; no need to interpret it.
        return ChatState(query=prev.query,
                         choices=merge_choices(prev.choices, turn.choice))

    question = None
    if prev.awaiting_reply:
        # Re-derived rather than taken from the client, so nobody can put
        # their own text into the prompt as "our" question.
        question = answer_query(session, prev.query, today=today,
                                choices=prev.choices).text
        session.commit()  # don't hold a connection during the LLM call
    t0 = time.perf_counter()
    new, result = ex.extract(provider, turn.message, today=today, question=question)
    usage.extract_ms = _ms(t0)
    usage.add(result)
    if new.player is None:
        found = ex.spot_player(turn.message, players_in(session, None).values())
        if found:
            new = new.model_copy(update={"player": found})

    if not _recognizes(session, new, today):
        return None

    if not prev.awaiting_reply and (turn.state is None or ex.names_a_game(new)):
        return ChatState(query=new)  # a fresh question
    choices = prev.choices.model_copy()
    if ex.names_a_game(new):
        choices.game_id = None
    if new.player:
        choices.player_id = None
    if new.period:
        choices.period = None
    return ChatState(query=ex.merge(prev.query, new), choices=choices)


def chat(
    session: Session, provider: LLMProvider, turn: ChatIn, *,
    today: datetime.date, embedder: Embedder | None = None,
) -> tuple[ChatOut, Usage]:
    """Raises LLMError only if the message couldn't be read at all. Wording
    problems fall back to the template."""
    usage = Usage()
    state = next_state(session, provider, turn, today=today, usage=usage)

    if state is None:
        # Keep the conversation where it was, so a follow-up still works.
        state = turn.state or ChatState()
        reply = ChatAnswer(outcome="needs_clarification", reason="off_topic", text=OFF_TOPIC)
        if state.awaiting_reply:
            asked = answer_query(session, state.query, today=today, choices=state.choices)
            reply.text = f"I didn't catch that. {asked.text}"
            reply.options = asked.options
        session.commit()
        return ChatOut(**reply.model_dump(), state=state), usage

    t0 = time.perf_counter()
    worked = _work(session, state.query, today=today, choices=state.choices,
                   embedder=embedder, window_seconds=None)
    session.commit()
    usage.answer_ms = _ms(t0)
    answer, d = worked.answer, worked.decision
    state.awaiting_reply = answer.outcome == "needs_clarification"

    if (settings.chat_llm_wording and worked.resolved and d and d.primary
            and len(d.primary) <= wording.MAX_ROWS):
        rows = answer.citations[:len(d.primary)]
        t0 = time.perf_counter()
        try:
            sentences, problem, result = wording.word(provider, turn.message, rows)
            usage.add(result)
            usage.wording = "rejected" if problem else "llm"
            usage.wording_problem = problem
            usage.rejected_text = str(result.data) if problem else None
            if problem is None:
                answer.text = compose(worked.resolved, d, " ".join(sentences))
        except LLMError as e:
            log.warning("wording failed, using template: %s", e)
            usage.wording = "failed"
        usage.word_ms = _ms(t0)

    return ChatOut(**answer.model_dump(), state=state), usage
