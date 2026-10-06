#!/usr/bin/env bash
# Dump the local dev Postgres into a single file for restore into the prod
# compose DB. Excludes tables that don't belong in prod per the Phase 7
# shelve + Phase 10 scope.
#
# Excluded tables, and why:
#   social_discussion   — 18k rows of YouTube comments, only used by the
#                         shelved classifier/retrieval pipeline. Not in the
#                         prod image's import graph, and would nearly
#                         double the dump size.
#   ai_verdicts         — Phase 7 game-level verdicts. The table and its
#                         enum (verdict_category) are created by alembic
#                         so the schema stays consistent, but the ROWS
#                         are tossed — nothing in prod reads them.
#   game_events         — Phase 7 play-by-play foul rows. Also only used
#                         by the shelved verdict pipeline. Table structure
#                         stays via alembic, rows don't.
#
# Everything else carries over: teams, players, referees, games,
# game_officials, player_game_stats, l2m_reports, l2m_calls, users,
# followed_teams, notification_prefs, ref_votes. That gives the production
# site working rankings and ref profiles on the day-one deploy without
# re-ingesting the ~232-game backfill.
#
# Usage:
#     ./scripts/dump_dev_db.sh                              # dumps to ./whistle-blower-dev.sql
#     ./scripts/dump_dev_db.sh my-dump.sql                  # custom path
#
# Requires: pg_dump client (16+) locally, dev DB running on localhost:5432.

set -euo pipefail

OUT=${1:-whistle-blower-dev.sql}

# Dev credentials from docker-compose.yml. If you've overridden these in
# your local .env, update them here too (one-off script, kept simple).
PGUSER=${PGUSER:-nba_officiating}
PGPASSWORD=${PGPASSWORD:-devpassword}
PGHOST=${PGHOST:-localhost}
PGPORT=${PGPORT:-5432}
PGDATABASE=${PGDATABASE:-nba_officiating}

export PGPASSWORD

echo "Dumping ${PGDATABASE}@${PGHOST}:${PGPORT} -> ${OUT}"
# --data-only: schema in the prod DB is managed by alembic migrations;
#   this dump carries only COPY statements for row data, so the restore
#   doesn't conflict with the migrations' CREATE TABLEs.
# --disable-triggers: wrap each table's COPY in a session_replication_role
#   switch so FK constraints aren't checked during restore (dependency
#   order from --data-only is best-effort). Safe here because the dev DB
#   has already been consistent.
pg_dump \
    --host="${PGHOST}" --port="${PGPORT}" \
    --username="${PGUSER}" --dbname="${PGDATABASE}" \
    --format=plain \
    --data-only \
    --disable-triggers \
    --no-owner --no-privileges \
    --exclude-table-data=social_discussion \
    --exclude-table-data=ai_verdicts \
    --exclude-table-data=game_events \
    --exclude-table-data=alembic_version \
    --file="${OUT}"

ls -lh "${OUT}"
echo "Done. Restore into prod compose with:"
echo "  cat ${OUT} | docker compose -f docker-compose.prod.yml exec -T db \\"
echo "      psql -U \$POSTGRES_USER -d \$POSTGRES_DB"
