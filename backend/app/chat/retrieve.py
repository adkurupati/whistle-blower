"""
Fetch L2M evidence for one resolved question.

  1. SQL: every reviewed play in the clock window, any call type. This is
     what decides the answer.
  2. Vectors: the closest review comments in the same game. Supporting
     context only. A similarity score never decides whether something
     happened, because "closest" always returns something.
"""

from __future__ import annotations

import datetime
import html
from dataclasses import dataclass, replace
from typing import Mapping

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.chat.clock import l2m_period
from app.chat.embeddings import Embedder
from app.chat.resolve import Resolved
from app.l2m_text import match_player_id, mentions, names_match, surname
from app.models import L2MCall, L2MCallEmbedding, L2MCheck, L2MReport

SEMANTIC_TOP_K = 3


@dataclass(frozen=True)
class Evidence:
    id: int
    period: str
    pc_time: str
    seconds: float | None
    call_type: str
    call_rating: str | None
    committing: str
    disadvantaged: str
    comment: str                    # HTML entities decoded
    in_window: bool
    is_committing: bool = False     # the asked-about player is the one ruled on
    is_disadvantaged: bool = False
    is_mentioned: bool = False      # named only in the comment
    similarity: float | None = None

    @property
    def involves_player(self) -> bool:
        return self.is_committing or self.is_disadvantaged or self.is_mentioned


@dataclass(frozen=True)
class ReportStatus:
    has_report: bool
    last_checked: datetime.datetime | None = None
    last_outcome: str | None = None


@dataclass(frozen=True)
class Retrieval:
    status: ReportStatus
    calls: list[Evidence]       # the whole report, clock order
    semantic: list[Evidence]    # best comment matches, best first

    @property
    def window(self) -> list[Evidence]:
        return [c for c in self.calls if c.in_window]


def _display_name(raw: str, roster: Mapping[int, str]) -> str:
    """The roster spelling when we know who it is ('Jakob Poeltl', not the
    feed's 'Jakob P?ltl'); otherwise the raw string, e.g. a team name."""
    pid = match_player_id(raw, roster)
    return roster[pid] if pid is not None else raw


def report_status(session: Session, game_id: str) -> tuple[int | None, ReportStatus]:
    """(l2m_reports.id or None, what we know about the report)."""
    report_id = session.execute(
        select(L2MReport.id).where(L2MReport.game_id == game_id)
    ).scalar_one_or_none()
    check = session.get(L2MCheck, game_id)
    return report_id, ReportStatus(
        has_report=report_id is not None,
        last_checked=check.last_checked_at if check else None,
        last_outcome=check.outcome if check else None,
    )


def load_calls(
    session: Session, report_id: int, roster: Mapping[int, str],
) -> list[tuple[L2MCall, Evidence]]:
    """Every call in a report, in game order."""
    rows = session.execute(
        select(L2MCall)
        .where(L2MCall.l2m_report_id == report_id)
        .order_by(L2MCall.period, L2MCall.seconds_remaining.desc().nulls_last(),
                  L2MCall.id)
    ).scalars().all()
    return [(c, Evidence(
        id=c.id, period=c.period, pc_time=c.pc_time, seconds=c.seconds_remaining,
        call_type=c.call_type.strip(), call_rating=c.call_rating,
        committing=_display_name(c.committing_player_name, roster),
        disadvantaged=_display_name(c.disadvantaged_player_name, roster),
        comment=html.unescape(c.nba_comment).strip(), in_window=False,
    )) for c in rows]


def _tag_player(e: Evidence, q: Resolved, call: L2MCall) -> Evidence:
    if q.player_id is None or q.player_name is None:
        return e
    # Ids can be null (see app/l2m_text.py), so names are checked too.
    committing = (call.committing_player_id == q.player_id
                  or names_match(call.committing_player_name, q.player_name))
    disadvantaged = (call.disadvantaged_player_id == q.player_id
                     or names_match(call.disadvantaged_player_name, q.player_name))
    # Comments use surnames only, so a shared surname proves nothing.
    last = surname(q.player_name)
    unique = sum(surname(n) == last for n in q.roster.values()) == 1
    return replace(e, is_committing=committing, is_disadvantaged=disadvantaged,
                   is_mentioned=unique and mentions(e.comment, last))


def retrieve(
    session: Session, q: Resolved, *, pad: float, embedder: Embedder | None = None,
) -> Retrieval:
    report_id, status = report_status(session, q.game.id)
    if report_id is None:
        return Retrieval(status, [], [])

    low, high = q.moment.window(pad)
    period = l2m_period(q.moment.period) if q.moment.period else None
    calls = []
    for call, e in load_calls(session, report_id, q.roster):
        in_window = (e.seconds is not None and low <= e.seconds <= high
                     and (period is None or e.period == period))
        calls.append(_tag_player(replace(e, in_window=in_window), q, call))

    return Retrieval(status, calls, _semantic(session, q, report_id, calls, embedder))


def _semantic(
    session: Session, q: Resolved, report_id: int, calls: list[Evidence],
    embedder: Embedder | None,
) -> list[Evidence]:
    words = [q.family.label if q.family else "", q.player_name or ""]
    text = " ".join(w for w in words if w)
    if embedder is None or not text:
        return []
    distance = L2MCallEmbedding.embedding.cosine_distance(embedder.embed([text])[0])
    hits = session.execute(
        select(L2MCall.id, distance)
        .join(L2MCallEmbedding, L2MCallEmbedding.l2m_call_id == L2MCall.id)
        .where(L2MCall.l2m_report_id == report_id)
        # Vectors from another model aren't comparable.
        .where(L2MCallEmbedding.model_name == embedder.model_name)
        .order_by(distance)
        .limit(SEMANTIC_TOP_K)
    ).all()
    by_id = {c.id: c for c in calls}
    return [replace(by_id[cid], similarity=1.0 - float(d)) for cid, d in hits]
