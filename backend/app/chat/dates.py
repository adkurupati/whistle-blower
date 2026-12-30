"""Relative and partial dates -> concrete calendar dates. `today` is always
passed in: the caller knows the user's time zone, and tests need it fixed."""

from __future__ import annotations

import re
from datetime import date, timedelta

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_WD_ABBR = {"mon": 0, "tue": 1, "tues": 1, "wed": 2, "weds": 2, "thu": 3,
            "thur": 3, "thurs": 3, "fri": 4, "sat": 5, "sun": 6}
_MONTHS = ["january", "february", "march", "april", "may", "june", "july",
           "august", "september", "october", "november", "december"]
_MONTH_RE = "|".join([*_MONTHS, *(m[:3] for m in _MONTHS), "sept"])


def _month(word: str) -> int:
    return next(i for i, m in enumerate(_MONTHS, 1) if m.startswith(word[:3]))


def _past(month: int, day: int, year: int | None, today: date) -> list[date]:
    """A date with no year means its most recent past occurrence."""
    try:
        if year is not None:
            return [date(year + 2000 if year < 100 else year, month, day)]
        d = date(today.year, month, day)
        return [d if d <= today else date(today.year - 1, month, day)]
    except ValueError:
        return []


def resolve_dates(text: str | None, today: date) -> list[date] | None:
    """None: no date given. []: something was said but it isn't a date we
    understand. Otherwise the candidate dates; more than one means the phrase
    is ambiguous or covers a range, and the games on file have to settle it."""
    if not text or not text.strip():
        return None
    t = text.lower().strip()

    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", t)
    if m:
        return _past(int(m[2]), int(m[3]), int(m[1]), today)
    m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?\b", t)
    if m:
        return _past(int(m[1]), int(m[2]), int(m[3]) if m[3] else None, today)
    m = re.search(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s*(\d{{4}}))?", t)
    if m:
        return _past(_month(m[1]), int(m[2]), int(m[3]) if m[3] else None, today)
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\b(?:,?\s*(\d{{4}}))?", t)
    if m:
        return _past(_month(m[2]), int(m[1]), int(m[3]) if m[3] else None, today)

    if re.search(r"\b(?:day|night) before last\b|\b2 (?:days|nights) ago\b|\btwo (?:days|nights) ago\b", t):
        return [today - timedelta(days=2)]
    if re.search(r"\blast night\b|\byesterday\b|\blast nite\b", t):
        return [today - timedelta(days=1)]
    if re.search(r"\btonight\b|\btoday\b", t):
        return [today]
    m = re.search(r"\b(\d{1,2}) (?:days|nights) ago\b", t)
    if m:
        return [today - timedelta(days=int(m[1]))]

    m = re.search(rf"\b({'|'.join([*_WEEKDAYS, *_WD_ABBR])})\b", t)
    if m:
        wd = _WEEKDAYS.index(m[1]) if m[1] in _WEEKDAYS else _WD_ABBR[m[1]]
        back = (today.weekday() - wd) % 7
        recent = today - timedelta(days=back)
        if back == 0:
            # Asked on a Tuesday, "Tuesday" is today or a week ago.
            return [today, today - timedelta(days=7)]
        if re.search(r"\blast\b", t):
            # "Last Tuesday" means either to different people.
            return [recent, recent - timedelta(days=7)]
        return [recent]

    if re.search(r"\blast week\b", t):
        return [today - timedelta(days=n) for n in range(1, 15)]
    if re.search(r"\bthis week\b", t):
        return [today - timedelta(days=n) for n in range(0, 7)]
    if re.search(r"\bthis season\b|\brecent|\blast game\b|\bthe game\b|\bother (?:day|night)\b", t):
        return None
    return []
