"""L2M ingest: numeric clock, accent-safe links, and remembering checks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import ingest_l2m_one_game as mod  # noqa: E402
from app.db import engine  # noqa: E402
from app.models import L2MCall, L2MCheck, L2MReport  # noqa: E402
from tests.eval.seed import fixture_session  # noqa: E402

GAME = "0022499004"  # DEN @ OKC in the fixture: no report, never checked


@pytest.fixture
def session():
    with fixture_session(engine) as s:
        yield s


def _payload() -> dict:
    return {"game": [{"GameId": GAME, "HomeTeamScore": 100, "VisitorTeamScore": 99}],
            "l2m": [{"PeriodName": "Q4", "PCTime": "01:35", "CallType": "Foul: Personal",
                     "CallRatingName": "CNC", "CP": "Nikola Joki?", "DP": "Thunder",
                     "posTeamId": 1610612760, "Comment": "x", "VideolLink": "1"}]}


def test_report_is_stored_and_recorded(session, monkeypatch):
    monkeypatch.setattr(mod, "fetch_l2m", lambda gid: _payload())
    mod.ingest(session, GAME)
    call = session.scalar(select(L2MCall).join(L2MReport).where(L2MReport.game_id == GAME))
    assert call.seconds_remaining == 95
    assert call.committing_player_id is not None
    assert call.disadvantaged_player_id is None
    assert session.get(L2MCheck, GAME).outcome == "report"


def test_missing_report_is_recorded_then_updated(session, monkeypatch):
    monkeypatch.setattr(mod, "fetch_l2m", lambda gid: None)
    assert mod.ingest(session, GAME) is None
    assert session.get(L2MCheck, GAME).outcome == "no_report"
    monkeypatch.setattr(mod, "fetch_l2m", lambda gid: _payload())
    mod.ingest(session, GAME)
    session.expire_all()
    assert session.get(L2MCheck, GAME).outcome == "report"
