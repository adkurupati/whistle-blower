"""
Shared fixtures. Tests run against the live Postgres from docker-compose
(the real schema — the app uses Postgres-specific types like ARRAY and
named enums, so SQLite in-memory isn't a drop-in substitute). Each test
inserts synthetic rows with id prefixes that cannot collide with any real
ingested game (`...9999...` sequences in historical season year 99) and
deletes them in teardown.

Rate-limit state is in-process; the rate-limit tests reset it between
tests via the dedicated fixture.
"""

from __future__ import annotations

import datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from app.auth import hash_password
from app.db import SessionLocal
from app.main import app
from app.models import Game, GameOfficial, Referee, Team, User
from app.rate_limit import reset_for_tests


# ---- deterministic test ids (prefix + "99" season + "99999" sequence) ----
PRESEASON_ID = "0019999999"
REGULAR_ID = "0029999999"
PLAYOFF_ID = "0049999999"

# Synthetic team / ref ids. BigInt range + unlikely to collide with real
# NBA ids (which are 10-digit integers in the 1.6B range).
TEST_HOME_TEAM = 9999901
TEST_AWAY_TEAM = 9999902
TEST_REF = 9999999


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def db():
    """Plain session — tests that insert fixtures use this to add + commit
    rows, and the fixture that owns them is responsible for teardown. We
    don't wrap the whole suite in a transaction because the app's own
    get_db dependency commits inside endpoint handlers, and we want those
    writes to be visible to subsequent reads within the same test."""
    with SessionLocal() as s:
        yield s


def _ensure_team(session, tid: int, name: str) -> None:
    if session.get(Team, tid) is None:
        session.add(Team(id=tid, name=name))
        session.flush()  # commit the parent row so FKs on games can resolve


def _ensure_ref(session, rid: int, name: str) -> None:
    if session.get(Referee, rid) is None:
        session.add(Referee(id=rid, name=name))
        session.flush()


def _make_game(session, gid: str, gdate: datetime.date, season: str) -> None:
    """Insert a game with a tiny crew-of-one so endpoint queries don't blow
    up on missing joins. Only used by the preseason-vs-regular tests."""
    _ensure_team(session, TEST_HOME_TEAM, "Test Home")
    _ensure_team(session, TEST_AWAY_TEAM, "Test Away")
    _ensure_ref(session, TEST_REF, "Test Ref")
    if session.get(Game, gid) is None:
        session.add(Game(
            id=gid, date=gdate, home_team_id=TEST_HOME_TEAM,
            away_team_id=TEST_AWAY_TEAM, season=season,
            home_score=100, away_score=99,
        ))
        session.flush()
        session.add(GameOfficial(game_id=gid, referee_id=TEST_REF))
        session.flush()


def _delete_test_games(session) -> None:
    session.execute(
        delete(GameOfficial).where(GameOfficial.game_id.in_(
            [PRESEASON_ID, REGULAR_ID, PLAYOFF_ID]
        ))
    )
    session.execute(
        delete(Game).where(Game.id.in_(
            [PRESEASON_ID, REGULAR_ID, PLAYOFF_ID]
        ))
    )


@pytest.fixture
def seeded_games(db):
    """Insert one preseason, one regular, one playoff game. Teardown drops
    them but leaves the shared Team/Referee rows (harmless, re-used across
    runs; nothing else keys off them)."""
    _make_game(db, PRESEASON_ID, datetime.date(2000, 10, 1), "1999-00")
    _make_game(db, REGULAR_ID, datetime.date(2000, 11, 1), "1999-00")
    _make_game(db, PLAYOFF_ID, datetime.date(2000, 4, 20), "1999-00")
    db.commit()
    yield
    _delete_test_games(db)
    db.commit()


@pytest.fixture
def seeded_user(db):
    """A valid user with a known password for login tests. Email suffix
    @example.com is reserved by RFC 2606 — no collisions with real users."""
    email = "ratelimit-fixture@example.com"
    password = "correcthorsebatterystaple"
    db.execute(delete(User).where(User.email == email))
    db.commit()
    user = User(email=email, hashed_password=hash_password(password))
    db.add(user)
    db.commit()
    db.refresh(user)
    yield {"email": email, "password": password, "id": user.id}
    db.execute(delete(User).where(User.email == email))
    db.commit()


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """Clear the in-process bucket store before every test so order doesn't
    matter and no test can leak limiter state into another."""
    reset_for_tests()
    yield
    reset_for_tests()


@pytest.fixture
def trust_proxy_header(monkeypatch):
    """Opt-in: tell the rate limiter to trust X-Forwarded-For for this
    test only. Mirrors the production configuration where nginx is in
    front and overwrites the header."""
    from app.config import settings
    monkeypatch.setattr(settings, "trust_proxy_forwarded_header", True)
    yield
