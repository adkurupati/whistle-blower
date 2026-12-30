"""
Optional LLM wording on top of a finished answer, and the check that keeps
it honest.

The first sentence (what the outcome is) always comes from the template. The
model only rewrites the description of the cited rows, and every sentence
must survive `check`. On any doubt the template text is used instead, so a
rejection costs style, never accuracy.
"""

from __future__ import annotations

import json
import re

from app.chat.aliases import CALL_FAMILIES, family_matches
from app.chat.answer import RULINGS
from app.chat.schemas import CitedCall
from app.l2m_text import fold, surname
from app.llm.base import LLMProvider, LLMResult

MAX_ROWS = 3
# Enough for one sentence and its JSON. Tight on purpose: a small model that
# starts repeating itself should be cut off quickly, not after a minute.
TOKENS_PER_ROW = 110


def _schema(n: int) -> dict:
    """One required string per row: {"entry_1": ..., "entry_2": ...}. Lists
    don't work on a 3B model. A list of ids made it count until it ran out of
    tokens, and a list of sentences came back empty."""
    keys = [f"entry_{i}" for i in range(1, n + 1)]
    return {"type": "object", "required": keys,
            "properties": {k: {"type": "string"} for k in keys}}


SYSTEM = """You explain entries from the NBA's Last Two Minute report to a fan, in plain English.

Write one short sentence for each entry, under that entry's name. Each sentence must name the call_type in plain words ("travel", "shooting foul"), include the clock exactly as given, the ruling exactly as given, and what the reviewer said. Name "player" first, and write in active voice. Use only the entry's own facts and names. No opinions, no rules knowledge, no other plays, no numbers that aren't in the entry."""

_CLOCK = re.compile(r"\d+:\d{2}(?:\.\d+)?")
_NUMBER = re.compile(r"\d+(?:[:.]\d+)*")
_RULING = re.compile(r"\b(in)?correct(?:ly)?(?:[\s-]+(non|no)?[\s-]*(call\w*))?", re.I)
_CAPITALIZED = re.compile(r"[A-Z][\w'’.-]*")
# Verdicts in other words. The ruling has one approved phrasing.
_BANNED = re.compile(
    r"\b(?:missed|blown|wrong|wrongly|right call|should(?:n't)? have|robbed|"
    r"mistake\w*|error\w*|obvious\w*|clear\w*|egregious|probably|likely|"
    r"seems?|appears?|legal\w*|illegal\w*|violat\w*)\b", re.I)
# "not an incorrect non-call" contains the approved phrase and means the opposite.
_NEGATED_RULING = re.compile(r"\b(?:not|never|no|isn'?t|wasn'?t)\b[\w\s]{0,20}\b(?:in)?correct", re.I)
_PASSIVE = re.compile(r"\b(?:was|were|is|got|gets|being|been)\s+\w+(?:\s+\w+){0,3}\s+by\b", re.I)
# Words a sentence may add around the row's own. Everything else has to come
# from the row: a 3B model filled an empty comment with a detail from the
# prompt's example, which happened to say the opposite of the ruling.
_GLUE = set("""
    about after also and around because been before being both but call called
    calls clock during entry for foul from game had has have him his into it its
    last league left minute nba non off officials one onto over play player
    quarter report review reviewed reviewer reviewers ruled ruling said says
    seconds that the their them then there they this time two violation was were
    what when where which while who with
""".split())
_PLAIN_CAPITALS = {
    "the", "a", "an", "at", "in", "on", "with", "nba", "l2m", "it", "this", "that",
    "his", "he", "both", "reviewers", "reviewer", "league", "report", "officials",
    "ot", "after", "during", "while", "when", "as", "there", "no", "contact", "for",
}


def _facts(c: CitedCall) -> str:
    return " ".join([c.period, c.clock, c.call_type, c.ruling, c.committing,
                     c.disadvantaged, c.comment, c.game_label])


def _position(text: str, name: str) -> int | None:
    """Where `name` (full, or just the surname) first shows up in `text`."""
    last = surname(name)
    i = f" {fold(text)} ".find(f" {last} ") if last else -1
    return i if i >= 0 else None


def _unsupported(text: str, row: CitedCall, facts: str) -> list[str]:
    """Words that are neither glue, nor in the row, nor a name for its call."""
    known = set(fold(facts).split())
    for f in CALL_FAMILIES:
        if family_matches(f, row.call_type):
            known |= {w for p in f.phrases for w in p.split()}
    stems = {w[:5] for w in known if len(w) >= 5}
    return [w for w in fold(text).split()
            if len(w) > 2 and w not in _GLUE and w not in known
            and not (len(w) >= 5 and w[:5] in stems)]


def _names_call(folded_text: str, call_type: str) -> bool:
    phrases = [p for f in CALL_FAMILIES if family_matches(f, call_type) for p in f.phrases]
    phrases.append(fold(call_type.split(":")[-1]))
    return any(f" {p} " in folded_text for p in phrases)


def check(data: object, rows: list[CitedCall]) -> tuple[list[str], str | None]:
    """(sentences, None) if every claim traces to the row it cites, else
    ([], reason)."""
    if not isinstance(data, dict):
        return [], "bad_shape"
    texts = []
    # One row per sentence: with two, a true ruling can be pinned on the
    # wrong play and every word would still check out.
    for n, row in enumerate(rows, 1):
        text = data.get(f"entry_{n}")
        if not isinstance(text, str) or not text.strip():
            return [], "missing_entry"
        text = " ".join(text.split())
        if len(text) > 500:
            return [], "too_long"
        facts = _facts(row)

        if _CLOCK.findall(text) != [row.clock]:
            return [], "clock"
        if not set(_NUMBER.findall(text)) <= set(_NUMBER.findall(facts)):
            return [], "number"

        rulings = [m.group(0).lower() for m in _RULING.finditer(text)]
        if row.call_rating in RULINGS:
            if rulings != [row.ruling]:
                return [], "ruling"
        elif rulings:
            return [], "ruling"
        if _NEGATED_RULING.search(text):
            return [], "ruling"

        # Who did it to whom. Swapping the two uses only true words, so insist
        # on active voice with the player being ruled on named first.
        if _PASSIVE.search(text) and not _PASSIVE.search(row.comment):
            return [], "roles"
        spots = [_position(text, n) for n in (row.committing, row.disadvantaged)]
        if None not in spots and spots[0] > spots[1]:
            return [], "roles"

        banned = {m.group(0).lower() for m in _BANNED.finditer(text)}
        if any(b not in facts.lower() for b in banned):
            return [], "judgment"

        known = set(fold(facts).split())
        for word in _CAPITALIZED.findall(text):
            parts = fold(re.sub(r"['’]s$", "", word)).split()
            if any(p not in known and p not in _PLAIN_CAPITALS for p in parts):
                return [], "name"

        low = f" {fold(text)} "
        for family in CALL_FAMILIES:
            if (any(f" {p} " in low and f" {p} " not in f" {fold(facts)} "
                    for p in family.phrases)
                    and not family_matches(family, row.call_type)):
                return [], "call_type"
        if _unsupported(text, row, facts):
            return [], "unsupported"
        if not _names_call(low, row.call_type):
            return [], "vague"  # true, but doesn't say what was reviewed
        texts.append(text if text[-1] in ".!?”\"" else text + ".")
    return texts, None


def word(
    provider: LLMProvider, question: str, rows: list[CitedCall],
) -> tuple[list[str], str | None, LLMResult]:
    entries = {f"entry_{n}": {
        "clock": c.clock, "period": c.period,
        "call_type": c.call_type, "ruling": c.ruling, "player": c.committing,
        "other_side": c.disadvantaged, "reviewer_comment": c.comment,
    } for n, c in enumerate(rows, 1)}
    result = provider.complete_json(
        system=SYSTEM,
        prompt=f"Fan's question: {' '.join(question.split())}\n"
               f"Entries: {json.dumps(entries, ensure_ascii=False)}\n",
        schema=_schema(len(rows)), max_tokens=TOKENS_PER_ROW * len(rows),
    )
    sentences, problem = check(result.data, rows)
    return sentences, problem, result
