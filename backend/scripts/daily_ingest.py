"""
Daily current-season ingestion — one entry point for the live-site pipeline.

For each target date (default: yesterday US/Pacific), runs four isolated
steps, continuing past any step that fails:

  (a) GAMES: find every game on the date via nba_api LeagueGameFinder
      (date_from/date_to, no season or season_type filter — so preseason
      prefix 001, regular 002, playoffs 004, play-in 005 all come through),
      then ingest_game() for each. Idempotent: ON CONFLICT DO NOTHING across
      every table ingest_game writes.
  (b) L2M: L2M reports publish ~24h after a game and may update. For each
      date in [date - L2M_RETRY_WINDOW_DAYS, date], find games in our DB
      and re-fetch L2M for games that don't yet have a report (the ingester
      is a delete-then-reinsert so re-fetching a game that DOES have one
      updates it in place — but we skip those to avoid thrashing on a shared
      DB). Beyond the retry window, if a game still has no L2M, treat it as
      "no coverage, final" and move on.
  (c) GAME_EVENTS: for every game on the date that has `game_officials`
      ingested, fetch PlayByPlayV3 and populate game_events. Reuses
      ingest_game_events() from app/ingestion/play_by_play.py.
  (d) YouTube is deliberately NOT part of this job: 10k quota units/day is
      too tight to run blindly every night, and the ingestor is meant to be
      invoked by hand or on a separate schedule.

~0.6s nba_api pacing. Per-game commit. One log file per run under
backend/logs/daily_ingest_YYYY-MM-DD.log, with a one-line summary at the
end. Non-zero exit code if any step for any date failed.

Run from backend/:
    python scripts/daily_ingest.py                      # yesterday US/Pacific
    python scripts/daily_ingest.py --date 2026-10-05
    python scripts/daily_ingest.py --since 2026-10-03 --date 2026-10-05
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nba_api.stats.endpoints import leaguegamefinder
from sqlalchemy import distinct, select
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.ingestion.play_by_play import (
    API_SLEEP_SEC,
    ingest_game_events,
)
from app.models import Game, GameOfficial, L2MReport
from ingest_l2m_one_game import ingest as ingest_l2m_one
from ingest_one_day import ingest_game

# L2M publishes ~24h after a game. Re-check games from today, yesterday, and
# the day before — after that, treat the absence as "no L2M coverage, final"
# (34% of regular-season games qualify; the rest never get one).
L2M_RETRY_WINDOW_DAYS = 3

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"


@dataclass
class StepResult:
    attempted: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    # Short reason-tagged notes (e.g. per-game failure causes) — kept bounded
    # so the summary line stays readable.
    notes: list[str] = field(default_factory=list)

    def record_failure(self, reason: str) -> None:
        self.failed += 1
        if len(self.notes) < 20:
            self.notes.append(reason)


@dataclass
class DayResult:
    target: date
    games: StepResult = field(default_factory=StepResult)
    l2m: StepResult = field(default_factory=StepResult)
    game_events: StepResult = field(default_factory=StepResult)


# ---------- helpers ----------

def us_pacific_yesterday() -> date:
    return (datetime.now(ZoneInfo("America/Los_Angeles")) - timedelta(days=1)).date()


def iso(d: date) -> str:
    return d.isoformat()


def _setup_logging(run_date: date) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("daily_ingest")
    logger.setLevel(logging.INFO)
    # Clear old handlers so re-invocations in the same process don't duplicate.
    for h in list(logger.handlers):
        logger.removeHandler(h)
    log_path = LOG_DIR / f"daily_ingest_{iso(run_date)}.log"
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.info(f"log file: {log_path}")
    return logger


def _find_game_ids_on(target: date) -> list[str]:
    """Return every nba_api game_id played on `target`, regardless of season
    type. Uses date_from/date_to so preseason/regular/playoffs/play-in all
    come through."""
    mmddyyyy = target.strftime("%m/%d/%Y")
    df = leaguegamefinder.LeagueGameFinder(
        date_from_nullable=mmddyyyy,
        date_to_nullable=mmddyyyy,
    ).get_data_frames()[0]
    if df.empty:
        return []
    return sorted(set(df["GAME_ID"].tolist()))


# ---------- steps ----------

def _step_games(
    session: Session, target: date, logger: logging.Logger
) -> StepResult:
    r = StepResult()
    try:
        game_ids = _find_game_ids_on(target)
    except Exception as e:
        logger.error(f"[games] LeagueGameFinder failed for {target}: "
                     f"{type(e).__name__}: {e}")
        r.record_failure(f"finder:{type(e).__name__}")
        return r
    logger.info(f"[games] {target}: {len(game_ids)} game(s) scheduled")
    r.attempted = len(game_ids)
    for gid in game_ids:
        try:
            ingest_game(session, gid)
            session.commit()
            r.succeeded += 1
            logger.info(f"[games]   ingested {gid}")
        except Exception as e:  # noqa: BLE001
            session.rollback()
            logger.error(f"[games]   FAIL {gid}: {type(e).__name__}: {e}")
            r.record_failure(f"{gid}:{type(e).__name__}")
        time.sleep(API_SLEEP_SEC)
    return r


def _step_l2m(
    session: Session, target: date, logger: logging.Logger
) -> StepResult:
    r = StepResult()
    # Which games in our DB are in the retry window and have no l2m_reports row?
    window_start = target - timedelta(days=L2M_RETRY_WINDOW_DAYS - 1)
    missing = session.execute(
        select(Game.id, Game.date)
        .where(Game.date >= window_start)
        .where(Game.date <= target)
        .where(~Game.id.in_(select(L2MReport.game_id)))
        .order_by(Game.date, Game.id)
    ).all()
    r.attempted = len(missing)
    logger.info(
        f"[l2m] retry window {window_start}..{target}: "
        f"{len(missing)} game(s) missing an L2M report"
    )
    for gid, gdate in missing:
        try:
            result = ingest_l2m_one(session, gid)
        except Exception as e:  # noqa: BLE001
            session.rollback()
            logger.error(f"[l2m]   FAIL {gid}: {type(e).__name__}: {e}")
            r.record_failure(f"{gid}:{type(e).__name__}")
            continue
        if result is None:
            # 403/404 — no L2M coverage (yet, or ever). Commit keeps the
            # l2m_checks row that records we asked.
            session.commit()
            r.skipped += 1
            logger.info(f"[l2m]   {gid} ({gdate}): no L2M (yet)")
        else:
            report, paired, _meta = result
            session.commit()
            r.succeeded += 1
            logger.info(
                f"[l2m]   {gid} ({gdate}): ingested, {len(paired)} calls"
            )
        time.sleep(API_SLEEP_SEC)
    return r


def _step_game_events(
    session: Session, target: date, logger: logging.Logger
) -> StepResult:
    r = StepResult()
    # Only games that have game_officials — ingest_game_events needs the crew
    # to resolve the calling ref. If step (a) succeeded, every game has it.
    game_ids = session.execute(
        select(distinct(Game.id))
        .join(GameOfficial, GameOfficial.game_id == Game.id)
        .where(Game.date == target)
        .order_by(Game.id)
    ).scalars().all()
    r.attempted = len(game_ids)
    logger.info(f"[game_events] {target}: {len(game_ids)} game(s) with crew ingested")
    for gid in game_ids:
        try:
            stats = ingest_game_events(session, gid)
            session.commit()
            r.succeeded += 1
            logger.info(
                f"[game_events]   {gid}: fouls={stats.foul_rows} "
                f"matched={stats.matched} unmatched={stats.unmatched} "
                f"ambiguous={stats.ambiguous} "
                f"(inserted={stats.inserted}, skipped={stats.skipped})"
            )
        except Exception as e:  # noqa: BLE001
            session.rollback()
            logger.error(f"[game_events]   FAIL {gid}: {type(e).__name__}: {e}")
            r.record_failure(f"{gid}:{type(e).__name__}")
        time.sleep(API_SLEEP_SEC)
    return r


# ---------- top-level loop ----------

def run_for_date(target: date, logger: logging.Logger) -> DayResult:
    logger.info(f"=== {target} ===")
    day = DayResult(target=target)
    with SessionLocal() as session:
        day.games = _step_games(session, target, logger)
        day.l2m = _step_l2m(session, target, logger)
        day.game_events = _step_game_events(session, target, logger)
    return day


def _summarize(day: DayResult) -> str:
    def fmt(r: StepResult) -> str:
        return (f"attempted={r.attempted} ok={r.succeeded} "
                f"fail={r.failed} skipped={r.skipped}")
    return (f"{iso(day.target)}  games[{fmt(day.games)}]  "
            f"l2m[{fmt(day.l2m)}]  "
            f"game_events[{fmt(day.game_events)}]")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--date", type=lambda s: date.fromisoformat(s), default=None,
        help="target date YYYY-MM-DD (default: yesterday US/Pacific)",
    )
    ap.add_argument(
        "--since", type=lambda s: date.fromisoformat(s), default=None,
        help="catch-up: iterate from this date up to --date inclusive",
    )
    args = ap.parse_args()

    end = args.date or us_pacific_yesterday()
    start = args.since or end
    if start > end:
        print(f"--since ({start}) must be <= --date ({end})", file=sys.stderr)
        return 2

    logger = _setup_logging(end)
    logger.info(f"range: {start}..{end}  "
                f"(l2m retry window per day: {L2M_RETRY_WINDOW_DAYS}d)")

    t0 = time.time()
    results: list[DayResult] = []
    any_failed = False
    d = start
    while d <= end:
        try:
            day = run_for_date(d, logger)
        except Exception as e:  # noqa: BLE001
            # Last-ditch guard — individual steps already have their own
            # try/except, so this is only for something truly unexpected.
            logger.exception(f"unexpected failure on {d}: {e}")
            any_failed = True
            d += timedelta(days=1)
            continue
        results.append(day)
        if (day.games.failed or day.l2m.failed or day.game_events.failed):
            any_failed = True
        logger.info(_summarize(day))
        d += timedelta(days=1)

    elapsed = time.time() - t0
    logger.info("=" * 72)
    for day in results:
        logger.info(_summarize(day))
    logger.info(f"TOTAL  elapsed={elapsed:.1f}s  "
                f"any_failed={any_failed}")
    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
