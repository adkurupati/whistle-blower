"""
Derived season-type helpers.

NBA game ids encode season type in the first three characters:
    001xxxxxxx  Preseason
    002xxxxxxx  Regular Season
    003xxxxxxx  All-Star
    004xxxxxxx  Playoffs
    005xxxxxxx  Play-In

The live site surfaces Regular Season, Playoffs, and Play-In; Preseason and
All-Star are hidden at read time. We hide via a derived prefix check instead
of a new `season_type` column because the id is already the canonical NBA
identifier and we don't want a migration + backfill risk for a two-condition
WHERE clause. If some future query shape ever needs an indexed season-type
scan at scale, that's the point to revisit this call.
"""

from __future__ import annotations

from sqlalchemy import or_

from app.models import Game


SEASON_TYPE_LABELS: dict[str, str] = {
    "001": "preseason",
    "002": "regular_season",
    "003": "all_star",
    "004": "playoffs",
    "005": "play_in",
}

# Public = what the live dashboard shows. Everything else (preseason, all-star)
# is hidden by every read endpoint and every aggregate.
PUBLIC_PREFIXES: tuple[str, ...] = ("002", "004", "005")


def season_type_from_id(game_id: str) -> str:
    """Return a human label for the game's season type, or 'unknown' if the
    id has an unrecognised prefix. Doesn't raise — callers may want to log
    'unknown' rows and keep going."""
    return SEASON_TYPE_LABELS.get(game_id[:3], "unknown")


def is_public_game_id(game_id: str) -> bool:
    """Pure-Python check — use when you already have the id in hand and
    don't need a SQL predicate (e.g. endpoint input validation)."""
    return game_id[:3] in PUBLIC_PREFIXES


def public_games_filter():
    """SQLAlchemy predicate equivalent to is_public_game_id for use inside
    .where(). Use this on every query that surfaces game rows or aggregates
    over them.

    `Game.id LIKE '002%' OR Game.id LIKE '004%' OR Game.id LIKE '005%'` —
    not indexed by prefix, but the games table is small (hundreds-to-
    thousands of rows per season) so a seq scan is fine.
    """
    return or_(*[Game.id.like(f"{p}%") for p in PUBLIC_PREFIXES])
