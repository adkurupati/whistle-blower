"""
Text helpers for raw L2M rows: game clock parsing and player-name matching.

Two source quirks these exist for:

  - `pc_time` comes in more than one shape ("02:00.0", "01:35"), so it can't
    be compared or range-filtered as text.
  - The L2M feed mangles accents two ways: dropped ("Nikola Jokic") or
    replaced by a literal "?" ("Dennis Schr?der"). `players.name` (from
    nba_api) keeps them, or spells an umlaut out ("Jakob Poeltl" for the
    feed's "Jakob P?ltl"). An exact name join misses all of these, so "?"
    matches any one letter, and "oe"/"ae"/"ue" also match as one letter.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Mapping

_PC_TIME = re.compile(r"^\s*(\d{1,2}):(\d{1,2}(?:\.\d+)?)\s*$")
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
# Letters NFKD does not decompose into base + accent.
_NON_DECOMPOSING = str.maketrans({
    "đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "ı": "i",
})


def parse_pc_time(pc_time: str) -> float | None:
    """'01:35' -> 95.0. None when the string isn't a clock."""
    m = _PC_TIME.match(pc_time or "")
    if m is None:
        return None
    seconds = float(m.group(2))
    if seconds >= 60:
        return None
    return int(m.group(1)) * 60 + seconds


def fold(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace. Keeps
    "?" because it is meaningful in L2M names (see module docstring)."""
    text = unicodedata.normalize("NFKD", text.translate(_NON_DECOMPOSING))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"['’.`]", "", text)
    text = re.sub(r"[^a-z0-9?]+", " ", text)
    return " ".join(text.split())


def strip_suffix(folded: str) -> str:
    """'kevin porter jr' -> 'kevin porter'."""
    parts = folded.split()
    while len(parts) > 1 and parts[-1] in _SUFFIXES:
        parts.pop()
    return " ".join(parts)


def surname(name: str) -> str:
    """Folded surname without a generational suffix. Everything after the
    first token counts, so 'Fred VanVleet' and 'Luguentz Dort' behave and
    two-word surnames stay whole."""
    parts = strip_suffix(fold(name)).split()
    return " ".join(parts[1:]) if len(parts) > 1 else (parts[0] if parts else "")


def _pattern(folded: str) -> str:
    # Each letter may appear as itself or as the feed's "?"; a spelled-out
    # umlaut may also have been a single letter.
    out = []
    for part in re.split(r"([aou]e)", folded):
        if re.fullmatch(r"[aou]e", part):
            out.append(f"[{part[0]}?][e?]?")
        else:
            out += [r"\s+" if c == " " else f"[{re.escape(c)}?]" for c in part]
    return "".join(out)


def names_match(raw: str, name: str) -> bool:
    """Does a raw L2M name refer to `name`, allowing lost accents and a
    missing or extra Jr./III?"""
    a, b = strip_suffix(fold(raw)), strip_suffix(fold(name))
    return bool(a and b) and re.fullmatch(_pattern(b), a) is not None


def mentions(text: str, folded_phrase: str) -> bool:
    """Whole-word search for an already-folded phrase inside free text."""
    if not folded_phrase:
        return False
    return re.search(
        rf"(?<![a-z0-9?]){_pattern(folded_phrase)}(?![a-z0-9])", fold(text)
    ) is not None


def match_player_id(raw: str | None, roster: Mapping[int, str]) -> int | None:
    """Resolve a raw L2M name against {player_id: name}. Returns None unless
    exactly one player fits: a wrong link is worse than a missing one."""
    if not raw:
        return None
    exact = [pid for pid, name in roster.items() if name == raw]
    if len(exact) == 1:
        return exact[0]
    hits = [pid for pid, name in roster.items() if names_match(raw, name)]
    if len(hits) > 1:  # e.g. father/son or Jr. vs no suffix: need the suffix
        hits = [pid for pid in hits
                if re.fullmatch(_pattern(fold(roster[pid])), fold(raw))]
    return hits[0] if len(hits) == 1 else None
