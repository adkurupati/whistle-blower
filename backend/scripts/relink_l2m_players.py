"""
Fill in l2m_calls player ids that the old exact-name join missed, mostly
players with accented names ("Jakob P?ltl" in the feed). Only touches null
ids, never changes raw names, and keeps l2m_calls.id stable (unlike a
re-ingest). Safe to re-run.

Run from backend/:
    python scripts/relink_l2m_players.py --dry-run
    python scripts/relink_l2m_players.py
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqlalchemy import or_, select

from app.chat.aliases import TEAMS
from app.db import SessionLocal
from app.l2m_text import fold, match_player_id
from app.models import L2MCall, L2MReport
from ingest_l2m_one_game import load_roster

# Team names legitimately sit in the player fields; they're not misses.
TEAM_NAMES = {fold(n) for t in TEAMS.values() for n in (t.nickname, *t.aliases)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    linked: Counter[str] = Counter()
    unresolved: Counter[str] = Counter()
    rosters: dict[str, dict[int, str]] = {}

    with SessionLocal() as session:
        rows = session.execute(
            select(L2MCall, L2MReport.game_id)
            .join(L2MReport, L2MReport.id == L2MCall.l2m_report_id)
            .where(or_(L2MCall.committing_player_id.is_(None),
                       L2MCall.disadvantaged_player_id.is_(None)))
        ).all()
        for call, game_id in rows:
            if game_id not in rosters:
                rosters[game_id] = load_roster(session, game_id)
            for side in ("committing", "disadvantaged"):
                raw = getattr(call, f"{side}_player_name")
                if getattr(call, f"{side}_player_id") is not None or not raw:
                    continue
                pid = match_player_id(raw, rosters[game_id])
                if pid is not None:
                    setattr(call, f"{side}_player_id", pid)
                    linked[f"{raw} -> {rosters[game_id][pid]}"] += 1
                elif fold(raw) not in TEAM_NAMES:
                    unresolved[raw] += 1
        session.rollback() if args.dry_run else session.commit()

    print(f"{'would link' if args.dry_run else 'linked'}: {sum(linked.values())}")
    for k, n in linked.most_common():
        print(f"  {n:>3}  {k}")
    print(f"still unresolved (not team names): {sum(unresolved.values())}")
    for k, n in unresolved.most_common():
        print(f"  {n:>3}  {k!r}")


if __name__ == "__main__":
    main()
