"""
Message -> ParsedQuery. The only step where an LLM reads user text.

The model may only copy words out of the message. Names it tidied up
("Jayson Tatum" for "tatem") are mapped back to what was typed, and anything
else the message doesn't contain is dropped: small models like to fill blanks
from the prompt's examples, and a made-up opponent would silently answer
about the wrong game. Clock, period, date and call type are then backfilled
by the same deterministic parsers the resolver uses.
"""

from __future__ import annotations

import datetime
import re
from typing import Iterable

from pydantic import ValidationError

from app.chat.aliases import PLAYER_NICKNAMES
from app.chat.clock import parse_moment, parse_period
from app.chat.dates import resolve_dates
from app.chat.resolve import (
    FUZZY_MIN, FUZZY_MIN_LEN, match_call_type, match_teams, similarity,
)
from app.chat.schemas import ParsedQuery
from app.l2m_text import fold, strip_suffix, surname
from app.llm.base import LLMError, LLMProvider, LLMResult

FIELDS = ("player", "team", "opponent", "game_date", "period", "game_clock", "call_type")
MAX_TOKENS = 200

SCHEMA = {
    "type": "object",
    "properties": {f: {"type": "string"} for f in FIELDS},
    "required": list(FIELDS),
}

SYSTEM = """You pull search fields out of a basketball fan's message. You do not answer the message.

Copy the fan's own words exactly, including slang and misspellings. Do not correct, translate or explain them. If the message doesn't give a field, return "" for it. Never fill a field from the examples.

player: the player the question is about. For "did A foul B", that is A.
team: the player's own team, or the first team named, only if the message says it.
opponent: the other team, usually after "vs", "against" or "at".
game_date: when the game was, e.g. "last night", "nov 16", "tuesday".
period: quarter or overtime, e.g. "4th", "ot".
game_clock: time left in the period, e.g. "1:10 left", "70 seconds", "end of regulation".
call_type: the violation or foul claimed, e.g. "travel", "double dribble", "fouled"."""

EXAMPLES = """Message: did tatem travel with like 1:10 left in the 4th vs the knicks last night?
{"player": "tatem", "team": "", "opponent": "knicks", "game_date": "last night", "period": "4th", "game_clock": "1:10 left", "call_type": "travel"}

Message: celts sixers on friday, was that a push off at the end of regulation
{"player": "", "team": "celts", "opponent": "sixers", "game_date": "friday", "period": "regulation", "game_clock": "end of regulation", "call_type": "push off"}

Message: overtime
{"player": "", "team": "", "opponent": "", "game_date": "", "period": "overtime", "game_clock": "", "call_type": ""}
"""


def _in_message(value: str, message: str) -> bool:
    """Every word of `value` appears in the message."""
    words = fold(value).split()
    have = set(fold(message).split())
    return bool(words) and all(w in have for w in words)


def _anchor(value: str, message: str) -> str | None:
    """The part of the message a name came from, or None if it came from
    nowhere. Mapping back instead of trusting the model's spelling leaves
    typo handling to the resolver, which can ask when it's unsure."""
    typed = fold(message).split()
    found = []
    for word in fold(value).split():
        if word in typed:
            found.append(word)
        elif len(word) >= FUZZY_MIN_LEN:
            best = max(typed, key=lambda t: similarity(word, t), default="")
            if len(best) >= FUZZY_MIN_LEN and similarity(word, best) >= FUZZY_MIN:
                found.append(best)
    found = [w for w in found if w not in _FILLER]
    if found:
        return " ".join(dict.fromkeys(found))

    # Expanded nickname: "Jayson Tatum" for "JT", "76ers" for "sixers".
    phrases = [*typed, *(f"{a} {b}" for a, b in zip(typed, typed[1:]))]
    for p in phrases:
        if fold(value) in {fold(n) for n in PLAYER_NICKNAMES.get(p, ())}:
            return p
    teams = match_teams(value)
    return next((p for p in phrases if p not in _FILLER and teams
                 and match_teams(p, fuzzy=False) == teams), None)


_FILLER = {"the", "of", "at", "in", "on", "vs", "a", "and", "no", "la"}

# "3 seconds left" is a clock, not a three-second violation.
_CLOCK_WORDS = re.compile(
    r"\b(?:last|final|with|w|like|under|about)?\s*\d+(?:\.\d+)?\s*(?:seconds?|secs?|s)\s+"
    r"(?:left|remaining|to\s+go|to\s+play|of|on\s+the\s+clock)\b"
    r"|\b(?:last|final|with|w|under)\s+\d+\s*(?:seconds?|secs?|s)\b", re.I)

# "nov 2nd" must not read as the 2nd quarter.
_DATE_WORDS = re.compile(
    r"\b(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*\b"
    r"|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|\b\d{4}-\d{1,2}-\d{1,2}\b",
    re.I,
)


def ground(message: str, data: object, today: datetime.date) -> ParsedQuery:
    """Keep what the message supports, then fill gaps deterministically."""
    if not isinstance(data, dict):
        raise LLMError("extraction was not an object")
    # fold() keeps "?" because the L2M feed uses it for lost accents. In a
    # question it's punctuation, and "travel?" would not match "travel".
    message = message.replace("?", " ")
    data = {k: v.replace("?", " ") if isinstance(v, str) else v for k, v in data.items()}
    kept: dict[str, str] = {}
    for f in FIELDS:
        v = data.get(f)
        if not isinstance(v, str) or not v.strip():
            continue
        if f in ("player", "team", "opponent"):
            v = _anchor(v, message)
        elif not _in_message(v, message):
            v = None
        if v:
            kept[f] = v.strip()
    undated = _DATE_WORDS.sub(" ", message)

    if "game_clock" not in kept or not parse_moment(kept["game_clock"]).has_clock:
        kept.pop("game_clock", None)
        if parse_moment(undated).has_clock:
            kept["game_clock"] = undated
    if parse_period(kept.get("period")) is None:
        kept.pop("period", None)
        if parse_period(undated) is not None:
            kept["period"] = undated
    if not resolve_dates(kept.get("game_date"), today):
        if resolve_dates(message, today):
            kept["game_date"] = message
    unclocked = _CLOCK_WORDS.sub(" ", message)
    if "call_type" in kept and not _in_message(kept["call_type"], unclocked):
        kept.pop("call_type")
    family, understood = match_call_type(kept.get("call_type"))
    if family is None:
        found = match_call_type(unclocked, fuzzy=False)[0]
        if found is not None:
            kept["call_type"] = found.phrases[0]
        elif not understood and len(fold(kept["call_type"]).split()) > 4:
            kept.pop("call_type")  # a stray clause, not a call
    # The same team in both slots means the model wasn't sure where it goes.
    if fold(kept.get("team", "")) == fold(kept.get("opponent", "")):
        kept.pop("team", None)
    try:
        return ParsedQuery(**kept)
    except ValidationError as e:
        raise LLMError(f"extraction failed validation: {e.error_count()} errors") from e


# Real names and nicknames that are more often just words.
_NOT_NAMES = _FILLER | {
    "ball", "black", "book", "brown", "dean", "fox", "grant", "green", "hart", "hill",
    "house", "jordan", "little", "love", "max", "naw", "rose", "small", "smart",
    "strong", "wells", "white", "will", "young", "game", "play", "call", "quarter",
}


def spot_player(message: str, names: Iterable[str]) -> str | None:
    """The first exact player name in the message, for when the LLM missed
    it. Without this the answer would silently be about whoever else was
    reviewed at that moment. Exact matches only: fuzzy matching every word of
    a sentence against 500 players finds a player in anything."""
    known: set[str] = set(PLAYER_NICKNAMES)
    for name in names:
        full = strip_suffix(fold(name))
        known |= {full, *full.split(), surname(name)}
    words = fold(_DATE_WORDS.sub(" ", message.replace("?", " "))).split()
    for i in range(len(words)):
        for size in (3, 2, 1):
            phrase = " ".join(words[i:i + size])
            if len(words[i:i + size]) < size or phrase not in known:
                continue
            if phrase in _NOT_NAMES or match_teams(phrase, fuzzy=False):
                continue
            if match_call_type(phrase, fuzzy=False)[0] is not None:
                continue
            if size == 1 and len(phrase) < 4 and phrase not in PLAYER_NICKNAMES:
                continue
            return phrase
    return None


def extract(
    provider: LLMProvider, message: str, *, today: datetime.date,
    question: str | None = None,
) -> tuple[ParsedQuery, LLMResult]:
    """`question` is the clarifying question this message replies to."""
    context = f'The message replies to this question: "{question}"\n' if question else ""
    result = provider.complete_json(
        system=SYSTEM,
        prompt=f"{EXAMPLES}\n{context}Message: {' '.join(message.split())}\n",
        schema=SCHEMA, max_tokens=MAX_TOKENS,
    )
    return ground(message, result.data, today), result


def merge(old: ParsedQuery, new: ParsedQuery) -> ParsedQuery:
    """Later answers override earlier ones; silence keeps them."""
    return old.model_copy(update=new.model_dump(exclude_none=True))


def names_a_game(q: ParsedQuery) -> bool:
    return bool(q.team or q.opponent or q.game_date)
