"""
Trivial daily scheduler for the production container. Runs
`scripts/daily_ingest.py` once per day at 06:30 America/Los_Angeles.

Why not supercronic/cron: adding a Go binary or BusyBox cron for one job is
more moving parts than this needs. A Python loop that computes "next 06:30
Pacific" and sleeps is small enough to fit on screen, logs with a known
format, and reuses the backend image unchanged.

Behaviour
---------
- Logs to stdout so `docker logs` works.
- Runs daily_ingest.py as a subprocess so a crash in a day's ingestion
  can't kill the scheduler process.
- Each run uses daily_ingest's own default --date (yesterday US/Pacific),
  so the scheduler just has to fire at the right local time.
- Catches SIGTERM so compose shutdown finishes within the default stop
  grace period instead of being killed by SIGKILL.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

SCHEDULE_TZ = ZoneInfo("America/Los_Angeles")
RUN_LOCAL_TIME = dtime(6, 30)
INGEST_SCRIPT = Path(__file__).resolve().parent / "daily_ingest.py"

log = logging.getLogger("scheduler")


def _next_run(now: datetime) -> datetime:
    """Next America/Los_Angeles 06:30 at or after `now`."""
    local = now.astimezone(SCHEDULE_TZ)
    today_run = local.replace(
        hour=RUN_LOCAL_TIME.hour,
        minute=RUN_LOCAL_TIME.minute,
        second=0,
        microsecond=0,
    )
    if local >= today_run:
        today_run += timedelta(days=1)
    return today_run


_stop = False


def _handle_sigterm(signum, frame):
    global _stop
    log.info("received signal %s, exiting after current wait", signum)
    _stop = True


def run_once() -> int:
    """Invoke daily_ingest.py as a subprocess, stream its output, return its
    exit code. Does not raise on non-zero — the main loop decides what to do."""
    log.info("starting daily_ingest.py")
    proc = subprocess.run(
        [sys.executable, str(INGEST_SCRIPT)],
        cwd=str(INGEST_SCRIPT.resolve().parent.parent),
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    log.info("daily_ingest.py exited with code=%d", proc.returncode)
    return proc.returncode


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )
    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    # Optionally run once at container startup so a fresh deploy picks up
    # yesterday's games without waiting for 06:30. Off by default; opt in
    # with RUN_ON_START=1.
    if os.environ.get("RUN_ON_START", "").lower() in ("1", "true", "yes"):
        log.info("RUN_ON_START set — running once before entering schedule")
        run_once()

    while not _stop:
        now = datetime.now(SCHEDULE_TZ)
        target = _next_run(now)
        sleep_s = (target - now).total_seconds()
        log.info(
            "next run at %s (%s), sleeping %.0fs",
            target.isoformat(),
            SCHEDULE_TZ.key,
            sleep_s,
        )
        # Sleep in 60s chunks so SIGTERM is responsive.
        while sleep_s > 0 and not _stop:
            chunk = min(60.0, sleep_s)
            time.sleep(chunk)
            sleep_s -= chunk
        if _stop:
            break
        run_once()

    log.info("scheduler shutting down")
    return 0


if __name__ == "__main__":
    sys.exit(main())
