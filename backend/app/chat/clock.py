"""
Turn the way people say a game moment into period + seconds remaining.

L2M periods are "Q4", then "Q5", "Q6"... for overtimes, so OT1 is period 5.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

L2M_WINDOW_SECONDS = 120.0
ENDING_SECONDS = 10.0  # what "end of regulation" / "final seconds" covers

_ONES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50}
_ORDINALS = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
}
_ORD = "|".join(_ORDINALS)


@dataclass(frozen=True)
class Moment:
    period: int | None = None
    seconds: float | None = None               # an exact clock
    span: tuple[float, float] | None = None    # a vague one: (low, high)

    def window(self, pad: float) -> tuple[float, float]:
        """Inclusive (low, high) seconds-remaining range to search."""
        if self.seconds is not None:
            return max(0.0, self.seconds - pad), self.seconds + pad
        if self.span is not None:
            return self.span
        return 0.0, float("inf")  # no clock given: the whole report

    @property
    def has_clock(self) -> bool:
        return self.seconds is not None or self.span is not None


def period_label(period: int) -> str:
    if period <= 4:
        return f"Q{period}"
    return "OT" if period == 5 else f"{period - 4}OT"


def l2m_period(period: int) -> str:
    return f"Q{period}"


def l2m_period_number(raw: str) -> int | None:
    m = re.fullmatch(r"\s*Q(\d+)\s*", raw, re.I)
    return int(m.group(1)) if m else None


def format_clock(seconds: float) -> str:
    """70 -> '1:10', 3.4 -> '0:03.4'."""
    tenths = round(seconds * 10)
    minutes, rest = divmod(tenths, 600)
    whole, frac = divmod(rest, 10)
    return f"{minutes}:{whole:02d}" + (f".{frac}" if frac else "")


def _digits(text: str) -> str:
    """Replace spelled-out numbers: 'forty five' -> '45'. 'second' is left
    alone because it's an ordinal or a unit, never the number 2."""
    def tens(m: re.Match) -> str:
        return str(_TENS[m.group(1)] + (_ONES[m.group(2)] if m.group(2) else 0))

    ones_under_ten = "|".join(w for w, n in _ONES.items() if n < 10)
    text = re.sub(rf"\b({'|'.join(_TENS)})(?:[\s-]+({ones_under_ten}))?\b", tens, text)
    return re.sub(rf"\b({'|'.join(_ONES)})\b", lambda m: str(_ONES[m.group(1)]), text)


def parse_period(text: str | None) -> int | None:
    if not text:
        return None
    t = _digits(text.lower())
    t = re.sub(r"\bover\s*time\b", "ot", t)

    if re.search(r"\b(?:triple|3rd|third)\s*-?\s*ot\b|\b3\s*ot\b|\bot\s*3\b", t):
        return 7
    if re.search(r"\b(?:double|2nd|second)\s*-?\s*ot\b|\b2\s*ot\b|\bot\s*2\b", t):
        return 6
    if re.search(r"\bot\b|\b1\s*ot\b|\bot\s*1\b", t):
        return 5
    if re.search(r"\bregulation\b", t):
        return 4

    m = re.search(r"\bq\s*([1-9])\b|\b([1-4])\s*q\b", t)
    if m:
        return int(m.group(1) or m.group(2))
    m = re.search(rf"\b({_ORD})\s*-?\s*(?:quarter|qtr|q|period)\b", t)
    if m:
        return _ORDINALS[m.group(1)]
    m = re.search(r"\b(?:quarter|qtr|period)\s*([1-9])\b", t)
    if m:
        return int(m.group(1))
    # Bare "in the 4th" / "of the fourth".
    m = re.search(r"\b(1st|2nd|3rd|4th|first|third|fourth)\b(?!\s*(?:half|time))", t)
    if m:
        return _ORDINALS[m.group(1)]
    if re.fullmatch(r"\s*[1-9]\s*", t):
        return int(t)
    return None


def _parse_clock(text: str) -> tuple[float | None, tuple[float, float] | None]:
    t = _digits(text.lower())

    m = re.search(r"(?<![\d:])(\d{1,2}):([0-5]\d(?:\.\d+)?)(?![\d:])", t)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2)), None
    m = re.search(r"(?<![\d:]):([0-5]\d(?:\.\d+)?)(?!\d)", t)
    if m:
        return float(m.group(1)), None

    # "a minute and a half", "1.5 minutes"
    if re.search(r"\b(?:a|1)\s+(?:minute|min)\s+and\s+a\s+half\b", t):
        return 90.0, None
    if re.search(r"\bhalf\s+a\s+minute\b", t):
        return 30.0, None

    unit_min, unit_sec = r"(?:minutes?|mins?|m)", r"(?:seconds?|secs?|s)"
    m = re.search(
        rf"\b(\d+(?:\.\d+)?|an?)\s*{unit_min}\b"
        rf"(?:\s*(?:and\s+)?(\d+(?:\.\d+)?)(?:\s*{unit_sec})?\b(?!\s*(?:q\b|qtr|quarter|ot\b|st\b|nd\b|rd\b|th\b)))?",
        t,
    )
    ranged = re.search(r"\b(?:last|final|under|inside|within)\s+(?:the\s+)?(?:last\s+|final\s+)?", t)
    if m:
        minutes = 1.0 if m.group(1) in ("a", "an") else float(m.group(1))
        total = minutes * 60 + float(m.group(2) or 0)
        if ranged and ranged.end() <= m.start() + 1:
            return None, (0.0, total)
        return total, None
    if re.search(r"\b(?:last|final)\s+(?:minute|min)\b", t):
        return None, (0.0, 60.0)

    m = re.search(rf"(?<![\d.])(\d+(?:\.\d+)?)\s*{unit_sec}\b", t)
    if m:
        total = float(m.group(1))
        if ranged and ranged.end() <= m.start() + 1:
            return None, (0.0, total)
        return total, None

    if re.search(
        r"\b(?:end|close)\s+of\b|\b(?:last|final|closing|dying)\s+"
        r"(?:seconds?|play|possession|shot|moments?)\b|\bbuzzer\b|\bat\s+the\s+end\b",
        t,
    ):
        return None, (0.0, ENDING_SECONDS)

    # A bare number is only trusted when it's the whole string, which is how
    # it arrives from the extractor's game_clock field.
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:left|remaining|to\s+go)?\s*", t)
    if m:
        return float(m.group(1)), None
    return None, None


def parse_moment(game_clock: str | None, period: str | None = None) -> Moment:
    """Combine the extractor's two fields. Models often put the whole phrase
    in one of them, so each is also searched for the other's content."""
    seconds, span = _parse_clock(game_clock) if game_clock else (None, None)
    if seconds is None and span is None and period:
        # Not the bare-number fallback: "4" in `period` is a quarter.
        if not re.fullmatch(r"\s*\d+\s*", period):
            seconds, span = _parse_clock(period)
    found = parse_period(period)
    if found is None and game_clock and not re.fullmatch(r"[\s\d:.]+", game_clock):
        found = parse_period(game_clock)
    return Moment(period=found, seconds=seconds, span=span)
