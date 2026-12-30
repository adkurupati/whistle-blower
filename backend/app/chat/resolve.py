"""
Match extracted text to canonical ids: teams, players, call types, game.

Nothing here guesses. Each step yields one answer, or a list to ask the user
about. Player names are matched against who actually played in the candidate
games first, which settles most nicknames and shared surnames by itself.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Iterable, Mapping

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session, aliased

from app.chat.aliases import (
    CALL_FAMILIES,
    GENERIC_CALL_PHRASES,
    PLAYER_NICKNAMES,
    TEAMS,
    CallFamily,
)
from app.chat.clock import Moment, l2m_period_number, parse_moment, parse_period
from app.chat.dates import resolve_dates
from app.chat.schemas import Choices, ClarifyOption, ParsedQuery
from app.l2m_text import fold, strip_suffix
from app.models import Game, L2MCall, L2MReport, Player, PlayerGameStats, Team
from app.season_type import public_games_filter

FUZZY_MIN = 0.76        # "tatem"/"tatum" is 0.80, "yannis"/"giannis" 0.77
FUZZY_MARGIN = 0.06     # runners-up this close to the best are also candidates
FUZZY_MIN_LEN = 4       # "ant", "jt": too short to misspell safely
MAX_OPTIONS = 5


@dataclass(frozen=True)
class GameRef:
    id: str
    date: datetime.date
    home_team_id: int
    away_team_id: int
    home_team: str
    away_team: str

    @property
    def label(self) -> str:
        return f"{self.away_team} @ {self.home_team}"


@dataclass(frozen=True)
class Resolved:
    game: GameRef
    moment: Moment
    player_id: int | None
    player_name: str | None
    roster: Mapping[int, str]
    family: CallFamily | None
    assumed_period: bool = False


@dataclass(frozen=True)
class Clarify:
    reason: str
    question: str
    options: list[ClarifyOption] = field(default_factory=list)


@dataclass(frozen=True)
class OutsideWindow:
    """The moment alone rules out L2M coverage, whatever game it was."""
    moment: Moment


# ---------- fuzzy matching ----------

def similarity(a: str, b: str) -> float:
    # SequenceMatcher isn't symmetric; take the better direction.
    return max(SequenceMatcher(None, a, b).ratio(), SequenceMatcher(None, b, a).ratio())


def _best(scores: Mapping[int, float]) -> list[int]:
    if not scores:
        return []
    top = max(scores.values())
    if top < FUZZY_MIN:
        return []
    return [k for k, s in scores.items() if s >= top - FUZZY_MARGIN]


def match_teams(text: str, *, fuzzy: bool = True) -> list[int]:
    """Team ids `text` could mean, best tier only. 'LA' returns both."""
    q = fold(text).removeprefix("the ").strip()
    if not q:
        return []
    names = {
        tid: {fold(t.nickname), t.tricode.lower(), *t.aliases}
        for tid, t in TEAMS.items()
    }
    exact = [tid for tid, ns in names.items() if q in ns]
    if exact:
        return exact
    # Full name ("boston celtics", "la clippers"): the nickname decides.
    by_nickname = [tid for tid, t in TEAMS.items()
                   if q.endswith(" " + fold(t.nickname))]
    if by_nickname:
        return by_nickname
    if not fuzzy or len(q) < FUZZY_MIN_LEN:
        return []
    last = q.split()[-1]
    return _best({
        tid: max(similarity(w, n) for n in ns if len(n) >= FUZZY_MIN_LEN
                 for w in {q, last})
        for tid, ns in names.items()
    })


def match_players(
    text: str, pool: Mapping[int, str], *, fuzzy: bool = True,
) -> list[int]:
    """Player ids `text` could mean within `pool`, best tier only."""
    q = strip_suffix(fold(text))
    if not q:
        return []
    names = {pid: strip_suffix(fold(n)) for pid, n in pool.items()}

    exact = [pid for pid, n in names.items() if n == q]
    if exact:
        # Two people can share a name apart from Jr.; prefer what was typed.
        typed = [pid for pid in exact if fold(pool[pid]) == fold(text)]
        return typed or exact

    nick = {strip_suffix(fold(n)) for n in PLAYER_NICKNAMES.get(q, ())}
    hits = [pid for pid, n in names.items() if n in nick]
    if hits:
        return hits

    # First name, surname, or any run of whole words ("gilgeous alexander").
    partial = [pid for pid, n in names.items() if f" {q} " in f" {n} "]
    if partial:
        return partial

    if not fuzzy or len(q) < FUZZY_MIN_LEN:
        return []

    def score(name: str) -> float:
        parts = name.split()
        if " " in q:
            return similarity(q, name)
        whole = [" ".join(parts[1:]), *parts]
        return max((similarity(q, p) for p in whole if len(p) >= FUZZY_MIN_LEN),
                   default=0.0)

    return _best({pid: score(n) for pid, n in names.items()})


_PHRASES = {fold(p): f for f in CALL_FAMILIES for p in f.phrases}


def match_call_type(
    text: str | None, *, fuzzy: bool = True,
) -> tuple[CallFamily | None, bool]:
    """(family, understood). (None, True): no specific violation was named."""
    if not text or not fold(text):
        return None, True
    q = fold(text)
    for article in ("a ", "an ", "the "):
        q = q.removeprefix(article)
    if q in GENERIC_CALL_PHRASES:
        return None, True
    if q in _PHRASES:
        return _PHRASES[q], True
    # Longest known phrase contained in the text: "obvious travel".
    contained = [p for p in _PHRASES if f" {p} " in f" {q} "]
    if contained:
        return _PHRASES[max(contained, key=len)], True
    if fuzzy and len(q) >= FUZZY_MIN_LEN:
        scored = sorted(
            ((similarity(q, p), p) for p in _PHRASES if len(p) >= FUZZY_MIN_LEN),
            reverse=True,
        )
        if scored and scored[0][0] >= FUZZY_MIN:
            return _PHRASES[scored[0][1]], True
    return None, False


# ---------- database lookups ----------

def find_games(
    session: Session,
    *,
    dates: list[datetime.date] | None = None,
    team_groups: Iterable[list[int]] = (),
    player_ids: list[int] | None = None,
    game_id: str | None = None,
) -> list[GameRef]:
    """Newest first. Each team group must be on one side of the game."""
    home, away = aliased(Team), aliased(Team)
    stmt = (
        select(Game.id, Game.date, Game.home_team_id, Game.away_team_id,
               home.name, away.name)
        .join(home, home.id == Game.home_team_id)
        .join(away, away.id == Game.away_team_id)
        .where(public_games_filter())
        .order_by(Game.date.desc(), Game.id)
    )
    if game_id is not None:
        stmt = stmt.where(Game.id == game_id)
    if dates is not None:
        stmt = stmt.where(Game.date.in_(dates))
    groups = [g for g in team_groups if g]
    if len(groups) == 2:
        a, b = groups
        stmt = stmt.where(or_(
            and_(Game.home_team_id.in_(a), Game.away_team_id.in_(b)),
            and_(Game.home_team_id.in_(b), Game.away_team_id.in_(a)),
        ))
    elif groups:
        stmt = stmt.where(or_(Game.home_team_id.in_(groups[0]),
                              Game.away_team_id.in_(groups[0])))
    if player_ids is not None:
        stmt = stmt.where(Game.id.in_(
            select(PlayerGameStats.game_id)
            .where(PlayerGameStats.player_id.in_(player_ids))
        ))
    return [GameRef(*row) for row in session.execute(stmt).all()]


def players_in(session: Session, game_ids: list[str] | None) -> dict[int, str]:
    stmt = select(Player.id, Player.name)
    if game_ids is not None:
        stmt = stmt.where(Player.id.in_(
            select(PlayerGameStats.player_id)
            .where(PlayerGameStats.game_id.in_(game_ids))
        ))
    return dict(session.execute(stmt).all())


def _report_periods(session: Session, game_id: str) -> set[int]:
    raws = session.execute(
        select(L2MCall.period).distinct()
        .join(L2MReport, L2MReport.id == L2MCall.l2m_report_id)
        .where(L2MReport.game_id == game_id)
    ).scalars()
    return {n for n in map(l2m_period_number, raws) if n is not None}


# ---------- the resolver ----------

def _day(d: datetime.date) -> str:
    return f"{d:%b} {d.day}, {d.year}"


def _ask_game(games: list[GameRef], reason: str) -> Clarify:
    shown = games[:MAX_OPTIONS]
    more = len(games) > len(shown)
    return Clarify(
        reason,
        "Which game do you mean?"
        + (" These are the most recent matches; a date would narrow it down."
           if more else ""),
        [ClarifyOption(label=f"{g.label}, {_day(g.date)}",
                       choice=Choices(game_id=g.id)) for g in shown],
    )


def _ask_player(text: str, pids: list[int], pool: Mapping[int, str]) -> Clarify:
    names = sorted((pool[p], p) for p in pids)[:MAX_OPTIONS]
    return Clarify(
        "ambiguous_player", f"Which player do you mean by “{text}”?",
        [ClarifyOption(label=n, choice=Choices(player_id=p)) for n, p in names],
    )


def resolve(
    session: Session,
    query: ParsedQuery,
    *,
    today: datetime.date,
    choices: Choices | None = None,
) -> Resolved | Clarify | OutsideWindow:
    choices = choices or Choices()
    moment = parse_moment(query.game_clock, query.period)
    if choices.period is not None:
        moment = Moment(choices.period, moment.seconds, moment.span)

    # L2M starts in Q4. No need to know the game to answer this.
    if moment.period is not None and moment.period < 4:
        return OutsideWindow(moment)

    # "4th quarter" in the clock field is a period, not a bad clock.
    if (query.game_clock and not moment.has_clock
            and parse_period(query.game_clock) is None):
        return Clarify("unclear_clock",
                       f"I couldn't read “{query.game_clock}” as a game clock. "
                       "How much time was left, for example 1:10?")

    family, understood = match_call_type(query.call_type)
    if not understood:
        return Clarify("unknown_call_type",
                       f"I don't recognize “{query.call_type}” as a call. "
                       "Was it a foul, a travel, a double dribble, or something else?")

    # --- teams ---
    groups: list[list[int]] = []
    for text in (query.team, query.opponent):
        if not text:
            continue
        ids = match_teams(text)
        if not ids:
            return Clarify("unknown_team", f"Which team do you mean by “{text}”?")
        if ids not in groups:
            groups.append(ids)

    # --- candidate games ---
    dates = resolve_dates(query.game_date, today)
    if dates == [] and choices.game_id is None:
        return Clarify("unclear_date",
                       f"I couldn't work out a date from “{query.game_date}”. "
                       "What day was the game?")
    if choices.game_id is not None:
        games = find_games(session, game_id=choices.game_id)
        scoped = True
    else:
        scoped = bool(groups) or dates is not None
        if not scoped and not query.player and choices.player_id is None:
            return Clarify("missing_game", "Which game was this? "
                                           "Give me the teams and the date.")
        games = find_games(session, dates=dates, team_groups=groups)
    if not games:
        return Clarify(
            "no_matching_game",
            "I don't have a game on file that matches"
            + (f" for {' or '.join(_day(d) for d in dates)}"
               if dates and len(dates) <= 2 else "")
            + ". Can you check the teams and the date?",
        )

    # --- player, within those games ---
    pids: list[int] | None = None
    pool: dict[int, str] = {}
    if choices.player_id is not None or query.player:
        pool = players_in(session, [g.id for g in games] if scoped else None)
        if choices.player_id is not None:
            pids = [choices.player_id] if choices.player_id in pool else []
        else:
            pids = match_players(query.player, pool, fuzzy=False)
            # Only treat the name as a typo if nobody in the league has it.
            # Otherwise "Tatum" in a game he didn't play becomes "Batum".
            if not pids and not (scoped and match_players(
                    query.player, players_in(session, None), fuzzy=False)):
                pids = match_players(query.player, pool)
        if not pids:
            where = (f"in {games[0].label} on {_day(games[0].date)}"
                     if len(games) == 1 else "in the games that match")
            return Clarify("player_not_in_game",
                           f"I couldn't find “{query.player or 'that player'}” {where}. "
                           "Can you check the player, teams and date?")
        with_player = {
            g.id for g in find_games(session, dates=dates, team_groups=groups,
                                      player_ids=pids, game_id=choices.game_id)
        }
        games = [g for g in games if g.id in with_player]

    if len(games) > 1:
        # Two dates from one phrase ("last Tuesday") is its own reason.
        if pids and len(pids) > 1 and not scoped:
            return _ask_player(query.player or "", pids, pool)
        return _ask_game(games, "ambiguous_game")
    game = games[0]

    if pids and len(pids) > 1:
        in_game = players_in(session, [game.id])
        pids = [p for p in pids if p in in_game]
        if len(pids) > 1:
            return _ask_player(query.player or "", pids, in_game)

    # --- enough to go on? ---
    if not moment.has_clock and family is None and not pids:
        return Clarify("missing_moment",
                       "What moment do you mean? Tell me roughly how much time "
                       "was left, or which player and call.")

    # --- period ---
    assumed = False
    if moment.period is None and moment.has_clock:
        periods = sorted(_report_periods(session, game.id))
        if any(p > 4 for p in periods):
            return Clarify(
                "ambiguous_period", "Was that in the 4th quarter or overtime?",
                [ClarifyOption(
                    label="4th quarter" if p == 4 else
                          ("Overtime" if p == 5 else f"Overtime {p - 4}"),
                    choice=Choices(period=p)) for p in sorted({4, *periods})],
            )
        moment = Moment(4, moment.seconds, moment.span)
        assumed = True

    roster = players_in(session, [game.id])
    pid = pids[0] if pids else None
    return Resolved(
        game=game, moment=moment, player_id=pid,
        player_name=roster.get(pid) if pid is not None else None,
        roster=roster, family=family, assumed_period=assumed,
    )


def merge_choices(old: Choices, new: Choices) -> Choices:
    """Keep earlier answers when a second clarifying question is answered."""
    return old.model_copy(update=new.model_dump(exclude_none=True))
