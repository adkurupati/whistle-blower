"""
Seed the eval fixture into a throwaway schema.

Everything, DDL included, happens in one transaction that is always rolled
back. The fixture uses real game ids, so it must never touch `public`, where
the same games already exist in a dev database.
"""

from __future__ import annotations

import datetime
import json
import math
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence
from uuid import uuid4
from zlib import crc32

from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from app.db import Base
from app.l2m_text import match_player_id, parse_pc_time
from app.models import Game, L2MCall, L2MCheck, L2MReport, Player, PlayerGameStats, Team

HERE = Path(__file__).resolve().parent
SCHEMA_PREFIX = "refereeai_eval_"


class HashEmbedder:
    """Word-overlap vectors: enough to test the plumbing without a model
    download. Says nothing about MiniLM's quality."""

    model_name = "test-hash"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * 384
            for word in re.findall(r"[a-z]+", t.lower()):
                v[crc32(word[:5].encode()) % 384] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


def load_cases() -> list[dict]:
    return json.loads((HERE / "chat_cases.json").read_text(encoding="utf-8"))["cases"]


def _seed(session: Session) -> None:
    data = json.loads((HERE / "fixture.json").read_text(encoding="utf-8"))
    tri = data["tricodes"]
    session.add_all(Team(id=int(k), name=n) for k, n in data["teams"].items())
    session.add_all(Player(id=i, name=n) for n, i in data["players"].items())
    session.flush()
    for g in data["games"]:
        day = datetime.date.fromisoformat(g["date"])
        session.add(Game(id=g["id"], date=day, season="2024-25",
                         home_team_id=tri[g["home"]], away_team_id=tri[g["away"]]))
        session.flush()
        roster = {}
        for code, names in g["roster"].items():
            for n in names:
                pid = data["players"][n]
                roster[pid] = n
                session.add(PlayerGameStats(game_id=g["id"], player_id=pid,
                                            team_id=tri[code]))
        if g["check"]:
            checked = g.get("checked") or (day + datetime.timedelta(days=2)).isoformat()
            session.add(L2MCheck(
                game_id=g["id"], outcome=g["check"],
                # 06:30 Pacific, when the scheduler runs.
                last_checked_at=datetime.datetime.fromisoformat(f"{checked}T14:30:00+00:00"),
            ))
        if g["check"] == "report":
            report = L2MReport(game_id=g["id"])
            session.add(report)
            session.flush()
            for period, clock, kind, rating, cp, dp, comment in g["calls"]:
                session.add(L2MCall(
                    l2m_report_id=report.id, period=period, pc_time=clock,
                    seconds_remaining=parse_pc_time(clock), call_type=kind,
                    call_rating=rating or None, committing_player_name=cp,
                    disadvantaged_player_name=dp,
                    committing_player_id=match_player_id(cp, roster),
                    disadvantaged_player_id=match_player_id(dp, roster),
                    pos_team_id=tri[g["home"]], nba_comment=comment,
                ))
        session.flush()


@contextmanager
def fixture_session(engine: Engine) -> Iterator[Session]:
    # Unique per call: a second CREATE SCHEMA with the same name would block
    # on the first one's open transaction.
    schema = SCHEMA_PREFIX + uuid4().hex[:8]
    with engine.connect() as conn:
        outer = conn.begin()
        try:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(text(f"CREATE SCHEMA {schema}"))
            conn.execute(text(f"SET LOCAL search_path TO {schema}, public"))
            Base.metadata.create_all(conn, checkfirst=False)
            with Session(conn, autoflush=False,
                         join_transaction_mode="create_savepoint") as session:
                _seed(session)
                yield session
        finally:
            outer.rollback()
