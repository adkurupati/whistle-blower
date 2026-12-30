"""Clock, period and date parsing: the phrasings people actually type."""

from __future__ import annotations

import datetime

import pytest

from app.chat.clock import Moment, format_clock, parse_moment, period_label
from app.chat.dates import resolve_dates
from app.l2m_text import parse_pc_time


@pytest.mark.parametrize("text, period, seconds, span", [
    ("1:10 left in the 4th", 4, 70, None),
    ("4th q 70 seconds", 4, 70, None),
    ("end of regulation", 4, None, (0, 10)),
    ("like 1:10 left", None, 70, None),
    (":45", None, 45, None),
    ("0:03.4 in 2OT", 6, 3.4, None),
    ("a minute ten", None, 70, None),
    ("a minute and a half left", None, 90, None),
    ("half a minute left in overtime", 5, 30, None),
    ("forty five seconds left in the fourth quarter", 4, 45, None),
    ("second overtime 12 seconds", 6, 12, None),
    ("2 minutes left 4th", 4, 120, None),
    ("1 min 10 sec", None, 70, None),
    ("last minute", None, None, (0, 60)),
    ("last two minutes", None, None, (0, 120)),
    ("under 30 seconds", None, None, (0, 30)),
    ("final seconds of overtime", 5, None, (0, 10)),
    ("at the buzzer", None, None, (0, 10)),
    ("3rd quarter 5:00", 3, 300, None),
    ("90", None, 90, None),
    ("4th quarter", 4, None, None),
    ("whenever", None, None, None),
])
def test_parse_moment(text, period, seconds, span):
    assert parse_moment(text) == Moment(period, seconds, span)


def test_period_field_is_not_read_as_a_clock():
    assert parse_moment(None, "4") == Moment(4)
    assert parse_moment("1:10", "Q5") == Moment(5, 70)


def test_clock_found_in_the_period_field():
    assert parse_moment(None, "end of regulation") == Moment(4, None, (0, 10))


def test_window_does_not_go_below_zero():
    assert Moment(4, 5.0).window(15) == (0, 20)


@pytest.mark.parametrize("raw, seconds", [
    ("02:00.0", 120), ("01:35", 95), ("00:03.4", 3.4), ("", None), ("1:75", None),
])
def test_parse_pc_time(raw, seconds):
    assert parse_pc_time(raw) == seconds


def test_labels():
    assert [period_label(p) for p in (4, 5, 6)] == ["Q4", "OT", "2OT"]
    assert [format_clock(s) for s in (70, 3.4, 59.96)] == ["1:10", "0:03.4", "1:00"]


TODAY = datetime.date(2024, 12, 3)  # a Tuesday


def _d(month, day, year=2024):
    return datetime.date(year, month, day)


@pytest.mark.parametrize("text, expected", [
    (None, None),
    ("last night", [_d(12, 2)]),
    ("tonight", [_d(12, 3)]),
    ("two nights ago", [_d(12, 1)]),
    ("friday", [_d(11, 29)]),
    ("the knicks game sunday", [_d(12, 1)]),
    ("tuesday", [_d(12, 3), _d(11, 26)]),
    ("last friday", [_d(11, 29), _d(11, 22)]),
    ("nov 16", [_d(11, 16)]),
    ("dec 25", [_d(12, 25, 2023)]),
    ("November 16th, 2024", [_d(11, 16)]),
    ("11/16/24", [_d(11, 16)]),
    ("2024-11-16", [_d(11, 16)]),
    ("the other night", None),
    ("feb 30", []),
    ("whenever", []),
])
def test_resolve_dates(text, expected):
    assert resolve_dates(text, TODAY) == expected
