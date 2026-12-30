"""
Decide which of the outcomes applies. Plain rules over retrieved rows: the
LLM never makes this call, so it can't get it wrong or be talked out of it.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from datetime import timedelta
from zoneinfo import ZoneInfo

from app.chat.aliases import CallFamily, family_matches
from app.chat.clock import L2M_WINDOW_SECONDS
from app.chat.resolve import Resolved
from app.chat.retrieve import Evidence, ReportStatus, Retrieval
from app.chat.schemas import Outcome

# Game dates are Eastern, so check times have to be compared in Eastern too.
EASTERN = ZoneInfo("America/New_York")
# Same span daily_ingest keeps retrying: after this, no report means none.
REPORT_FINAL_AFTER_DAYS = 2


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    reason: str
    primary: list[Evidence] = field(default_factory=list)   # answers the question
    elsewhere: list[Evidence] = field(default_factory=list) # same claim, other moment


def _is_claim(e: Evidence, q: Resolved, family: CallFamily) -> bool:
    """Is this row the violation the user claimed, by the player they named?"""
    if not family_matches(family, e.call_type):
        return False
    if q.player_id is None:
        return True
    if e.call_type.lower().startswith("foul"):
        # "Was that a foul on Tatum?" can mean by him or against him.
        return e.is_committing or e.is_disadvantaged
    if e.call_type.lower().startswith("stoppage"):
        # These name teams, not players; the comment has the player.
        return e.involves_player
    # A travel is something you do. Being listed as the other side of
    # someone else's travel is not "Tatum traveled".
    return e.is_committing


def _distance(e: Evidence, q: Resolved) -> float:
    if e.seconds is None or q.moment.seconds is None:
        return 0.0
    return abs(e.seconds - q.moment.seconds)


def _no_report(q: Resolved, status: ReportStatus, today: datetime.date) -> Decision:
    settled = q.game.date + timedelta(days=REPORT_FINAL_AFTER_DAYS)
    if status.last_outcome == "no_report" and status.last_checked is not None:
        if status.last_checked.astimezone(EASTERN).date() >= settled:
            return Decision("outside_coverage", "game_has_no_report")
    if today < settled:
        return Decision("report_unavailable", "not_published_yet")
    return Decision("report_unavailable", "not_on_file")


def classify(q: Resolved, r: Retrieval, *, today: datetime.date) -> Decision:
    outside = (q.moment.seconds is not None
               and q.moment.seconds > L2M_WINDOW_SECONDS)

    if not r.status.has_report:
        if outside:
            return Decision("outside_coverage", "before_last_two_minutes")
        return _no_report(q, r.status, today)

    window = sorted(r.window, key=lambda e: _distance(e, q))
    claimed = [e for e in window if q.family and _is_claim(e, q, q.family)]
    if claimed:
        return Decision("exact_match", "claim_in_window", claimed)

    # "2:05 left" is close enough that a real 1:58 play counts, but if the
    # exact play isn't there the moment itself is still out of range.
    if outside:
        return Decision("outside_coverage", "before_last_two_minutes")

    elsewhere = [e for e in r.calls
                 if not e.in_window and q.family and _is_claim(e, q, q.family)
                 and (q.player_id is not None)]

    mine = [e for e in window if e.involves_player]
    if q.family is None:
        # No violation named: whatever was reviewed there is the answer.
        if q.player_id is None and window:
            return Decision("exact_match", "reviewed_in_window", window)
        if mine:
            return Decision("exact_match", "reviewed_in_window", mine)

    if not q.moment.has_clock:
        # Asked about the whole report ("did Tatum travel at all?"), so
        # listing every other play he was in would be noise.
        return Decision("not_reviewed", "claim_not_in_report")
    if mine:
        return Decision("different_violation", "same_player", mine, elsewhere)
    if window:
        return Decision("different_violation",
                        "other_players" if q.player_id is not None else "same_moment",
                        window, elsewhere)
    return Decision("not_reviewed", "nothing_in_window", [], elsewhere)
