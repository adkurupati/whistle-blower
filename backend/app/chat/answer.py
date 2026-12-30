"""
Word a Decision using only the rows behind it. No LLM: this is the answer
the bot falls back to when model wording fails verification, so it has to be
correct by itself.
"""

from __future__ import annotations

from app.chat.classify import Decision
from app.chat.clock import Moment, format_clock, l2m_period_number, period_label
from app.chat.resolve import Clarify, GameRef, OutsideWindow, Resolved, _day
from app.chat.retrieve import Evidence
from app.chat.schemas import ChatAnswer, CitedCall

RULINGS = {
    "CC": "correct call",
    "CNC": "correct non-call",
    "IC": "incorrect call",
    "INC": "incorrect non-call",
}
NOT_GRADED = "reviewed but not graded"
MAX_LISTED = 3


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _clock(e: Evidence) -> str:
    return format_clock(e.seconds) if e.seconds is not None else e.pc_time


def _period(e: Evidence) -> str:
    n = l2m_period_number(e.period)
    return period_label(n) if n is not None else e.period


def cite(e: Evidence, game: GameRef) -> CitedCall:
    return CitedCall(
        l2m_call_id=e.id, game_id=game.id, game_label=game.label,
        game_date=game.date, period=_period(e), clock=_clock(e),
        call_type=e.call_type, call_rating=e.call_rating,
        ruling=RULINGS.get(e.call_rating or "", NOT_GRADED),
        committing=e.committing, disadvantaged=e.disadvantaged,
        comment=e.comment, link=f"/games/{game.id}#call-{e.id}",
    )


def _moment(m: Moment) -> str:
    period = period_label(m.period) if m.period else None
    if m.seconds is not None:
        clock = format_clock(m.seconds)
        return f"{clock} left in {period}" if period else f"{clock} left"
    if m.span is not None:
        return f"the last {m.span[1]:g} seconds" + (f" of {period}" if period else "")
    return "the reviewed part of the game"


def _describe(e: Evidence) -> str:
    """'Turnover: Traveling at 0:03.4 in OT (Jayson Tatum / Raptors): ruled an
    incorrect non-call. NBA comment: "..."'"""
    people = " / ".join(p for p in (e.committing, e.disadvantaged) if p)
    ruling = RULINGS.get(e.call_rating or "")
    text = f"{e.call_type} at {_clock(e)} in {_period(e)}"
    text += f" ({people})" if people else ""
    text += f": ruled {_article(ruling)} {ruling}." if ruling else f": {NOT_GRADED}."
    if e.comment:
        text += f" NBA comment: “{e.comment}”"
    return text


def _listing(calls: list[Evidence]) -> str:
    text = " ".join(_describe(e) for e in calls[:MAX_LISTED])
    extra = len(calls) - MAX_LISTED
    return text + (f" Plus {extra} more reviewed at that moment." if extra > 0 else "")


def _claim(q: Resolved) -> str:
    what = q.family.label if q.family else "play"
    return f"{what} involving {q.player_name}" if q.player_name else what


def render_clarify(c: Clarify) -> ChatAnswer:
    return ChatAnswer(outcome="needs_clarification", reason=c.reason,
                      text=c.question, options=c.options)


def render_outside(o: OutsideWindow) -> ChatAnswer:
    return ChatAnswer(
        outcome="outside_coverage", reason="before_fourth_quarter",
        text=f"The Last Two Minute report doesn't cover {period_label(o.moment.period)}. "
             "It only reviews the last two minutes of the 4th quarter and overtime "
             "in close games.",
    )


def lead(q: Resolved, d: Decision) -> str:
    """The sentence that states the outcome. Never written by the LLM."""
    game = f"{q.game.label} on {_day(q.game.date)}"
    when = _moment(q.moment)

    if d.outcome == "exact_match":
        if d.reason == "reviewed_in_window":
            return f"Here's what the L2M report for {game} reviewed."
        return f"The L2M report for {game} reviewed this."
    if d.outcome == "different_violation":
        return (f"The L2M report for {game} has no {_claim(q)} around {when}, "
                "but it did review something else then"
                + (", with other players listed." if d.reason == "other_players" else "."))
    if d.outcome == "not_reviewed":
        where = f"around {when}" if q.moment.has_clock else "anywhere in it"
        return (f"The L2M report for {game} has no {_claim(q)} {where}. "
                "That means the play wasn't reviewed. It doesn't mean it didn't happen.")
    if d.reason == "before_last_two_minutes":
        return (f"{when[0].upper()}{when[1:]} is outside what the L2M report covers. "
                "It only reviews the last two minutes of the 4th quarter and overtime "
                "in close games.")
    if d.reason == "game_has_no_report":
        return (f"The NBA didn't publish an L2M report for {game}. Only games that "
                "are close in the last two minutes get one, so this play was never "
                "part of a review.")
    if d.reason == "not_published_yet":
        return (f"There's no L2M report on file for {game} yet. They usually come out "
                "about a day after the game, and only for close games.")
    return (f"I don't have an L2M report on file for {game}, so I can't say "
            "whether that play was reviewed.")


def compose(q: Resolved, d: Decision, primary: str) -> str:
    """Full answer around `primary`, the description of the rows that answer
    the question (template or verified LLM wording)."""
    text = f"{lead(q, d)} {primary}".strip()
    if d.elsewhere:
        text += (" The report does have this at another point: "
                 + _listing(d.elsewhere))
    if q.assumed_period and (d.primary or d.elsewhere):
        text += " (You didn't give a quarter, so I looked at the 4th.)"
    return text


def render(q: Resolved, d: Decision) -> ChatAnswer:
    return ChatAnswer(
        outcome=d.outcome, reason=d.reason, text=compose(q, d, _listing(d.primary)),
        citations=[cite(e, q.game) for e in d.primary + d.elsewhere],
        game_id=q.game.id,
    )
