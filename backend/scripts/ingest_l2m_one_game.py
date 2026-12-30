"""
Ingest L2M reports for two hand-picked November 2024 games and print
every inserted row next to the raw source for manual verification.

Games:
  - 0022400044 (MIN 93, LAC 92 — 1 pt): all-CC/CNC "clean" game, baseline
  - 0022400002 (has 2 INCs): confirms IC/INC ratings and their surrounding
    fields (teamIdInFavor, errorInFavor) parse when a game actually has
    incorrect calls

Idempotent: existing l2m_reports for these game_ids are deleted first, and
the ON DELETE CASCADE on l2m_calls.l2m_report_id cleans up child rows.

Run from backend/:
    python scripts/ingest_l2m_one_game.py
"""

import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.l2m_text import match_player_id, parse_pc_time
from app.models import L2MCall, L2MCheck, L2MReport, Player, PlayerGameStats

GAME_IDS = ["0022400044", "0022400002"]

HEADERS = {
    "Referer": "https://official.nba.com/",
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
}


# ---------- fetch ----------

def fetch_l2m(game_id: str) -> dict | None:
    """Return the parsed JSON, or None if the API signals no L2M coverage.

    The endpoint returns 403 for games that didn't qualify for L2M (blowouts,
    non-close games) — same status as for a nonexistent game_id, so we can't
    tell those apart from the response alone. Since we only pass real game_ids
    from our DB, treating 403 as "no coverage" is safe."""
    req = urllib.request.Request(
        f"https://official.nba.com/l2m/json/{game_id}.json", headers=HEADERS
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None
        raise


# ---------- resolve player name → id ----------

def load_roster(session: Session, game_id: str) -> dict[int, str]:
    """{player_id: name} for everyone in this game's box score. Matching
    against the game rather than all of `players` keeps two players who share
    a name from ever being confused."""
    return dict(session.execute(
        select(Player.id, Player.name)
        .join(PlayerGameStats, PlayerGameStats.player_id == Player.id)
        .where(PlayerGameStats.game_id == game_id)
    ).all())


def record_check(session: Session, game_id: str, outcome: str) -> None:
    """Remember that we asked, and whether a report existed. Caller commits."""
    session.execute(
        pg_insert(L2MCheck)
        .values(game_id=game_id, outcome=outcome)
        .on_conflict_do_update(
            index_elements=[L2MCheck.game_id],
            set_={"outcome": outcome, "last_checked_at": func.now()},
        )
    )


# ---------- ingest one game ----------

def ingest(
    session: Session, game_id: str
) -> tuple[L2MReport, list[tuple[dict, L2MCall]], dict] | None:
    """Return (report, [(raw, call), ...], game_meta), or None if no L2M exists.
    Caller commits in BOTH cases: a None result still writes an l2m_checks row."""
    payload = fetch_l2m(game_id)
    if payload is None:
        record_check(session, game_id, "no_report")
        return None
    game_meta = payload["game"][0]
    raw_calls = payload["l2m"]

    # Idempotent: nuke any prior L2M for this game (cascade deletes calls).
    existing = session.execute(
        select(L2MReport).where(L2MReport.game_id == game_id)
    ).scalar_one_or_none()
    if existing is not None:
        session.delete(existing)
        session.flush()

    report = L2MReport(
        game_id=game_meta["GameId"],
        home_score=game_meta.get("HomeTeamScore"),
        away_score=game_meta.get("VisitorTeamScore"),
        published_at=datetime.now(timezone.utc),
    )
    session.add(report)
    session.flush()  # get report.id
    record_check(session, game_id, "report")
    roster = load_roster(session, game_id)

    paired: list[tuple[dict, L2MCall]] = []
    for c in raw_calls:
        call = L2MCall(
            l2m_report_id=report.id,
            period=c["PeriodName"],
            pc_time=c["PCTime"],
            seconds_remaining=parse_pc_time(c["PCTime"]),
            call_type=c["CallType"],
            call_rating=c.get("CallRatingName") or None,
            committing_player_name=c.get("CP") or "",
            disadvantaged_player_name=c.get("DP") or "",
            committing_player_id=match_player_id(c.get("CP"), roster),
            disadvantaged_player_id=match_player_id(c.get("DP"), roster),
            pos_team_id=c["posTeamId"],
            team_id_in_favor=c.get("teamIdInFavor"),
            nba_comment=c.get("Comment") or "",
            video_link_id=str(c["VideolLink"]) if c.get("VideolLink") else None,
        )
        session.add(call)
        paired.append((c, call))

    session.flush()
    return report, paired, game_meta


# ---------- pretty-print raw-vs-ingested ----------

def print_report_header(report: L2MReport, game_meta: dict, n_calls: int):
    print("\n" + "=" * 90)
    print(f"L2M REPORT  game_id={report.game_id}  "
          f"{game_meta['Away_team_abbr']} @ {game_meta['Home_team_abbr']}  "
          f"{game_meta['GameDateOut']}")
    print(f"  final: home={report.home_score}  away={report.away_score}")
    print(f"  l2m_reports.id = {report.id}   ingested {n_calls} calls")
    print("=" * 90)


def print_call(i: int, total: int, raw: dict, call: L2MCall):
    print(f"\n--- call {i}/{total}  (l2m_calls.id={call.id}) ---")
    print(
        "  RAW:  "
        f"period={raw['PeriodName']!r} pc={raw['PCTime']!r}  "
        f"type={raw['CallType']!r} rating={raw['CallRatingName']!r}"
    )
    print(
        f"        CP={raw.get('CP')!r}  DP={raw.get('DP')!r}  "
        f"posTeamId={raw.get('posTeamId')}  teamIdInFavor={raw.get('teamIdInFavor')!r}  "
        f"errorInFavor={raw.get('errorInFavor')!r}  VideolLink={raw.get('VideolLink')!r}"
    )
    print(f"        comment: {(raw.get('Comment') or '').strip()[:110]}")
    print(
        "  INS:  "
        f"period={call.period!r} pc={call.pc_time!r}  "
        f"type={call.call_type!r} rating={call.call_rating!r}"
    )
    print(
        f"        committing_player_name={call.committing_player_name!r} → id={call.committing_player_id}   "
        f"disadvantaged_player_name={call.disadvantaged_player_name!r} → id={call.disadvantaged_player_id}"
    )
    print(
        f"        pos_team_id={call.pos_team_id}  team_id_in_favor={call.team_id_in_favor}  "
        f"video_link_id={call.video_link_id!r}"
    )
    print(f"        nba_comment: {call.nba_comment.strip()[:110]}")


def main():
    with SessionLocal() as session:
        for gid in GAME_IDS:
            result = ingest(session, gid)
            if result is None:
                session.commit()
                print(f"\n(no L2M report published for {gid})")
                continue
            report, paired, game_meta = result
            session.commit()

            print_report_header(report, game_meta, len(paired))
            for i, (raw, call) in enumerate(paired, 1):
                print_call(i, len(paired), raw, call)


if __name__ == "__main__":
    main()
