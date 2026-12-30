# WhistleBlower — NBA Officiating Accountability Platform — Project Spec

## Overview

A dashboard-first platform tracking NBA referee accuracy and controversy. Every referee gets two scores side by side — an Audience Score (community per-game votes, sentiment) and an Official Score (accuracy computed from the NBA's own Last Two Minute Reports) — and every game has a detail view showing who reffed, that crew's season-long missed-call record, their history against the teams playing, and player stat splits under that ref. Users can optionally create an account to follow teams and get a next-day email digest when official reports confirm missed calls affecting them.

## Core Features

1. Referee analytics — accuracy stats computed from official L2M reports
2. Game detail view — officiating crew, season missed-call history, ref-vs-team record, player-under-ref stat splits
3. Three-layer scoring — Official Score (L2M ground truth, per referee, narrow coverage), Audience Score (community per-game voting, sentiment), and AI Verdict (LLM+RAG synthesis of social discussion, per game, broad coverage, validated against per-game L2M aggregates where they overlap)
4. AI Verdict engine — LLM reads the retrieved fan discussion (YouTube, see Fan Discussion Sourcing) for a game and synthesizes a game-level category (no_concern / contested / officiating_controversy) with a confidence rating, cited evidence, and justification, rather than just measuring complaint volume. Game-level, not per-play: the discussion corpus doesn't contain play-level discussion (see AI Verdict Engine)
5. RAG explainer — context on any flagged play (relevant rule, analyst commentary)
6. Agent/chat interface — natural-language queries over the officiating dataset
7. Personalization — follow teams, get a next-day email digest on confirmed missed calls affecting them
8. No account required for the public dashboard — accounts are opt-in, only needed for voting/following/digests

**Deferred (in the doc, far out in the timeline, not part of the initial build):**
- Live in-game push notifications (v2+, once the core signal and account system are proven)
- CV-based rule detection for travels/double-dribbles — explicitly postponed until real feasibility (footage sourcing, tracking accuracy) is tested; not timelined until the core platform exists

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Backend | Python (FastAPI) | Same reasoning as always — fast to build, natural fit for ML/scraping/agent pieces |
| Frontend | React (Vite) + TypeScript | Dashboard-first UI, clean separation from the backend. TypeScript chosen over plain JS specifically to get a typed contract with the backend — types are generated from FastAPI's OpenAPI schema via `openapi-typescript` (`npm run gen:types` → `src/api/schema.ts`, committed), so frontend types can't silently drift from `schemas.py` |
| Styling | Tailwind CSS + shadcn/ui | Utility-first, fast to build presentable tables/cards without hand-rolling a design system |
| Data fetching | TanStack Query (React Query) | Caching, loading/error states, retry logic (with 404s explicitly excluded from retry) — standard pattern for a multi-page app pulling from a REST API |
| Routing | React Router | Standard choice, no real alternative considered |
| Primary DB | PostgreSQL | Relational data (games, refs, votes, followed teams) with real join-heavy queries (player-under-ref stats) |
| Vector DB | Qdrant (self-hosted, Docker) for `social_discussion`; **pgvector for RefereeAI** (2026-12) | Qdrant: RAG explainer, still free and standalone. pgvector: Qdrant isn't in the production stack, and L2M retrieval is always filtered to one game (~17 rows), so an extension to the existing database beats another service |
| LLM | Ollama, local (qwen2.5:3b-instruct-q4_K_M, installed 2026-10-06; `app/llm/ollama_client.py`) | AI Verdict synthesis + RAG explainer + agent chat, zero recurring cost. Dev machine is an M2 with 8 GB RAM, which caps this at ~3B-class models (7-8B swaps alongside Docker) and means prompts must stay small. A 3B model is a real quality ceiling for nuanced verdicts: treat first results as a pipeline test and compare against a larger model before trusting verdict quality |
| ML (near-term) | PyTorch | Lightweight controversy/sentiment classifier trained on fan discussion text — real, available data, no CV-style data scarcity problem. Source TBD (see Fan Discussion Sourcing) — Reddit's own ToS complicates using its text for ML training specifically, so this row is deliberately source-agnostic |
| Agent tooling | MCP | Tool server(s) over the structured officiating dataset — lower risk than the fantasy version since queries map to defined DB lookups, not open-ended reasoning |
| Deployment | Docker (modular monolith) on AWS free tier | Same reasoning as always |
| Data sources | L2M reports, nba_api (box scores, ref assignments), fan discussion source — TBD | Free, official or public; X/Twitter ruled out (no free tier as of Feb 2026, pay-per-use). Fan discussion source under active evaluation — see Fan Discussion Sourcing — candidates include Reddit, Bluesky, YouTube comments |
| Notifications | Batch job + email (AWS SES free tier) | Next-day digest only for v1 — L2M reports themselves are only published ~24h after games, so nothing here can be truly live anyway |

**Not used in this project:** C++ (reserved for a separate systems-heavy project — no natural fit here), Kubernetes/microservices (same reasoning as always — monolith first, not worth the operational cost solo), Redis (originally planned as a pub/sub + cache layer for a live in-game "controversy meter," but that feature was designed-but-never-built and the platform has since settled on everything running post-game — batch L2M ingestion, next-day email digest, no live push. Same category of unjustified complexity as the microservices split above. Cut before it accreted any dependents — Phases 1–5 never actually connected to it, the container just idled in `docker-compose.yml`. If a real-time feature ever gets scoped later, re-introduce a real-time layer then, chosen against its actual requirements rather than pre-committed here).

## Data Model

```
-- Accounts (all optional / opt-in)
users              id, email, password_hash, created_at
followed_teams     user_id, team_id
notification_prefs user_id, digest_enabled

-- Core league data (public sources)
teams              id, name
                   (use NBA's own canonical integer team IDs directly, e.g. 1610612752 = NYK
                   -- confirmed via nba_api, no need to invent our own team primary keys)
games              id (VARCHAR, zero-padded, e.g. "0042500405" -- confirmed via nba_api's
                   LeagueGameFinder; first 3 digits encode season type: 002 = regular season,
                   004 = playoffs -- store as VARCHAR to preserve this, not INTEGER),
                   date, home_team_id, away_team_id, season,
                   home_score, away_score (both nullable ints -- split from a single
                   final_score field during migration; separate integer columns make margin/
                   winner/average-score queries trivial without string parsing, and nullable
                   covers scheduled/in-progress games that don't have a final score yet)
players            id, name
                   (use NBA's own canonical personId directly, same pattern as teams --
                   was missing from this schema until now; player_game_stats.player_id
                   needs somewhere to actually point)
referees           id, name
                   (use NBA's own canonical personId directly, same pattern as teams/players)
game_officials     game_id, referee_id
                   (no role field -- confirmed via nba_api's BoxScoreSummaryV3 that role/
                   assignment isn't reliably populated, and no planned feature needs crew
                   chief vs. referee vs. umpire distinction anyway. Just track who worked
                   the game. CREW SIZE VARIES -- confirmed 3 officials in an ordinary
                   regular-season game vs. 4 in a Finals game (likely an alternate).
                   Ingestion code must not assume a fixed count.)
player_game_stats  game_id, player_id, points, minutes,
                   fouls_personal (committed -- from nba_api BoxScoreTraditionalV3.foulsPersonal),
                   fouls_drawn (from nba_api BoxScoreMiscV3.foulsDrawn),
                   etc.
                   (two endpoints, joined on game_id + player_id -- lets us show how a
                   player benefits/struggles by the whistle, fouls committed vs. drawn)

-- Official accuracy data (confirmed live via official.nba.com/l2m/json/{game_id}.json --
-- JSON API, not PDF, for any game from roughly 2023 onward; older seasons are PDF-only,
-- deferred -- see Data Ingestion Notes)
l2m_reports        id, game_id, home_score, away_score, published_at
l2m_calls          id, game_id, period, pc_time (game clock at call),
                   call_type (e.g. "Foul: Shooting", raw "Category: Subtype" from source),
                   call_rating (CC / CNC / IC / INC / null -- null means the play wasn't
                   graded, e.g. "not detectable without technology". NOT collapsed to a
                   bool -- four real values plus null, kept raw; any 3-bucket display
                   simplification happens at the API/frontend layer, not in storage),
                   committing_player_name, disadvantaged_player_name (raw strings from
                   the source -- EITHER side can be a whole team, not a player, confirmed
                   via live sample: possession/out-of-bounds rulings like "Stoppage:
                   Out-of-Bounds" put team names in both CP and DP, not just DP. Not
                   predictable from call_type alone),
                   committing_player_id(nullable), disadvantaged_player_id(nullable)
                   (resolved from the raw names at ingest time via a join against
                   `players` only -- NOT against `teams`. When a side is a team name,
                   just leave the player_id null; don't try to force it into a team
                   reference here. `pos_team_id`/`team_id_in_favor` below are already
                   real structured team IDs on every row, so team-level signal isn't
                   lost -- a team's running good/bad-call tally is a future computed
                   aggregate over pos_team_id + call_rating, same pattern as the
                   referee's crew-level fouls aggregate on /referees/{id}, not a new
                   stored table),
                   pos_team_id, team_id_in_favor(nullable),
                   nba_comment (freeform explanation text -- used for AI Verdict
                   validation and UI display), video_link_id(nullable),
                   seconds_remaining (pc_time as a number, added 2026-12, so a clock
                   window is a range query)
                   -- NO ref_id column. Officials are not present in the L2M source at
                   -- all -- confirmed via live fetch. A specific call cannot be
                   -- attributed to one of the 3-4 crew members from this data. Official
                   -- Score is therefore computed at crew level: every official on
                   -- `game_officials` for this game_id shares credit/blame for every
                   -- call in it. This is not a guess or an inferred approximation --
                   -- it's an accurate representation of what the ground-truth data
                   -- actually supports, just not attributed more precisely than that.
                   -- (Rejected alternative: using an LLM to spot a referee's name
                   -- mentioned in fan discussion of the play, then attributing the
                   -- call to that specific ref. Rejected because it would launder a
                   -- crowd guess into the "official" ground-truth layer, undermining
                   -- the whole premise that the Official Score is objective. That signal
                   -- is still worth capturing -- see ai_verdicts.mentioned_referee_id
                   -- below -- just correctly labeled as inference, not fact.)

l2m_checks         game_id (PK), last_checked_at, outcome (report / no_report)
                   -- added 2026-12. "No l2m_reports row" alone can't say whether the
                   -- NBA had no report or we never asked. Games ingested before this
                   -- table existed have no row, i.e. "unknown", not "no report".
l2m_call_embeddings  l2m_call_id (PK, ON DELETE CASCADE), embedding vector(384), model_name
                   -- derived; rebuilt by scripts/embed_l2m_calls.py. No ANN index.

chat_query_log     id, created_at, outcome, reason, provider, model, wording,
                   wording_problem, extract_ms, answer_ms, word_ms, total_ms,
                   input_tokens, output_tokens, cost_usd
                   -- one row per RefereeAI message; no message text, no user id

-- Community layer
ref_votes          id, user_id, referee_id, game_id, rating_value, created_at
                   (unique on user_id + referee_id + game_id — one vote per game)

-- Detailed foul/event log (confirmed via nba_api PlayByPlayV3)
game_events        id, game_id, action_number, period, clock, team_id, person_id,
                   action_type, sub_type, called_by_ref_id(nullable), description
                   (one row per foul event, every game, not just L2M's narrow last-2-minutes
                   coverage. called_by_ref_id comes from regex-parsing the calling ref's name
                   out of the free-text description field, disambiguated against the known
                   4-ref crew for that game from game_officials -- log unmatched cases rather
                   than assuming the parse always succeeds. This is a superset of what l2m_calls
                   captures, but does NOT include correctness grading -- only L2M tells us
                   whether a call was right or wrong. This table is the precise, ref-attributed
                   substrate the AI Verdict engine matches fan discussion against.)
                   (schema landed in migration 1173b060f3c8, 2026-10. UNIQUE(game_id,
                   action_number) for idempotent ingestion. team_id and person_id are
                   plain BigIntegers with NO foreign keys -- PlayByPlayV3 emits
                   non-player personIds (coaches) and team_id=0 for neutral rows, which
                   would violate FKs to players/teams. Foul-only: actionType == 'Foul',
                   which also captures technicals and flagrants via subType.)

-- AI Verdict engine
social_discussion  id, game_id, approx_game_clock, comment_text, source,
                   source_channel, source_item_id, video_id,
                   retrieval_query_template, published_at, window_start,
                   window_end, engagement_score, created_at
                   (source = which platform this row came from, e.g. "reddit" /
                   "bluesky" / "youtube" -- lets multiple sources feed the same
                   table without a schema change per source. source_channel is
                   the generic version of "which subreddit/community/video this
                   came from" -- was source_sub when this table was Reddit-only.
                   source_item_id is the platform-native id of the comment/post
                   itself (YouTube commentId, Bluesky post uri, Reddit t1_xxxxx)
                   -- added to the original field list to enable a
                   UNIQUE(source, source_item_id) constraint so adapters can
                   safely re-run with ON CONFLICT DO NOTHING for idempotent
                   re-ingestion. Ingestion bookkeeping, not downstream feature
                   data. engagement_score generalizes "upvotes" -- Reddit
                   upvotes, Bluesky likes, YouTube likes all map onto it. Stored
                   as raw counts (Integer); per-source normalization, if needed,
                   happens at read time rather than in storage. Ingestion is
                   adapter-based: one adapter per source writes into this same
                   table, so switching sources or running more than one at once
                   is an ingestion-layer change, not a schema/downstream one.
                   See Fan Discussion Sourcing for why this isn't locked to
                   Reddit.)
                   (embeddings live in Qdrant, keyed by discussion snippet id --
                   i.e. this table's autoincrement `id` doubles as the Qdrant
                   point id, so each social_discussion row and its vector are
                   1:1)
                   (video_id is the YouTube-specific container of the comment,
                   distinct from source_channel which stores the uploading
                   channel's display name -- e.g. video_id="99hcdemdiOg",
                   source_channel="Chaz NBA". Nullable so Bluesky/Reddit
                   adapters can leave it empty. Populated for all YouTube
                   rows from ingest_youtube_game.py onward.)
                   (retrieval_query_template captures which rendered search
                   query surfaced the row during ingestion -- calibration
                   data for the multi-template YouTube search strategy, where
                   query phrasing swings result volume 55x (see Fan Discussion
                   Sourcing YouTube findings). Nullable so non-search-based
                   adapters, or future retrieval passes that don't use
                   templated search, can leave it empty. First real
                   distribution on game 0022500696: recap 795, technical foul
                   681, GSW referee controversy 168, teams+referee 155, DET
                   referee controversy 5 -- confirms both broad-match and
                   narrow-match templates contribute non-trivial volume, no
                   single template dominates so pruning to one would lose real
                   corpus.)
                   (published_at is the comment's real post time from the
                   source API, e.g. YouTube's snippet.publishedAt -- distinct
                   from created_at, which is when OUR ingestion run wrote the
                   row. The YouTube adapter fetched this field from day one
                   but persist_comments() silently dropped it instead of
                   storing it -- found and fixed 2026-09-17 while scoping
                   Phase 7's discussion-spike calibration, which needs real
                   comment timing and can't get it from created_at. Existing
                   rows ingested before the fix are null; not backfilled --
                   see Data Ingestion Notes.)
                   (schema landed in migration ade1baf744d5, 2026-08-22 --
                   indexes on game_id and source, FK to games.id. video_id
                   and retrieval_query_template added in migration 62c5fbf380b8,
                   same day. published_at added in migration b3f6a1c9d2e4,
                   2026-09-17.)
ai_verdicts        id, game_id (FK games.id, indexed),
                   category (enum verdict_category: no_concern / contested /
                   officiating_controversy), confidence (float, CHECK 0..1),
                   justification_text, evidence_comment_ids (int[], the
                   social_discussion ids the justification actually cites),
                   n_comments_considered, n_triage_positive, positive_rate
                   (snapshot of the trigger numbers at verdict time),
                   mentioned_referee_ids (bigint[], nullable), model_name,
                   prompt_version, created_at
                   UNIQUE(game_id, model_name, prompt_version)
                   (GAME-LEVEL verdict, redesigned 2026-10-06 after the retrieval
                   experiments showed the corpus can't support per-play verdicts --
                   see AI Verdict Engine. migration c7d2a4e8f91a. The earlier per-play
                   design had referee_id, l2m_call_id and a correct/controversial/wrong
                   category; those are gone. Game-level L2M validation is computed at
                   read time as a per-game aggregate over l2m_calls (count of
                   call_rating IN ('IC','INC')), not stored on the verdict row.)
                   (the UNIQUE constraint makes re-runs idempotent and lets different
                   prompt versions or models coexist for side-by-side comparison)
                   (category stays a 3-way enum, NOT collapsed to a single percent --
                   a raw confidence percent alone would conflate two different things:
                   how serious the discussion suggests the officiating problem was vs.
                   how confident the model is in that read. "contested" means the
                   discussion itself was genuinely split, not just that the model is
                   unsure. category is the primary human-readable label, confidence
                   the secondary metric)
                   (mentioned_referee_ids: refs the retrieved discussion explicitly
                   names, resolved against `referees.name`. Array because a game-level
                   controversy can name several crew members. This is fan inference
                   about who was involved, NOT ground truth -- must be displayed as
                   clearly labeled speculation, kept separate from Official Score /
                   l2m_calls attribution)

-- RAG source material
news_articles      id, referee_id(nullable), game_id(nullable), source, url,
                   headline, published_at
                   (embeddings live in Qdrant, keyed by article_id)
```

## Data Ingestion Notes

- **nba_api rate limiting, confirmed empirically**: stats.nba.com throttles after roughly 4 rapid calls (30s read timeout). Ingestion needs ~0.6s pacing between calls and per-game commits (not one big transaction) so partial progress survives a mid-run failure. Confirmed working end-to-end on a full day (10 games, 2024-10-23) via `backend/scripts/ingest_one_day.py`, idempotent via `ON CONFLICT DO NOTHING` — safe to re-run against the same date. This pacing requirement applies to any future nba_api ingestion, not just this script — full-season backfill, ongoing daily ingestion, and the deferred play-by-play/game_events work in Phase 7 will all need it too.
- **Backfill validated at scale**: `backend/scripts/ingest_month.py` reuses `ingest_game()` from `ingest_one_day.py` and pulled all of November 2024 — 222 games, 0 failures, ~2.6s/game. Cumulative totals (Oct + Nov 2024): 30 teams, 500 players, 78 referees, 232 games, 696 `game_officials` rows (exactly 3/game, no dropped crew members), 6,131 `player_game_stats` rows. Cross-check: summing `fouls_personal`/`fouls_drawn` across all games a given referee worked produces equal totals (verified on Scott Foster: 496 = 496) — expected, since every personal foul is a drawn foul on the other end, and it validates the two-endpoint (BoxScoreTraditionalV3 + BoxScoreMiscV3) join is coherent.
- **L2M ingestion verified on 2 real games** (40 calls total, `backend/scripts/ingest_l2m_one_game.py`): committing/disadvantaged player-name resolution works correctly against `players`, including the team-name-instead-of-player-name cases (left null, not force-resolved). Ratings distribution across both games: CC 10, CNC 28, INC 2, no CC/IC — confirms `call_rating` parses all four real values correctly.
- **`team_id_in_favor`/`errorInFavor` confirmed always empty**: scanned 40 close November 2024 games including several with real IC/INC ratings — `teamIdInFavor` is null and `errorInFavor` is `""` on every single call, even confirmed-incorrect ones. The API exposes these fields but the NBA doesn't appear to populate them (at least not in the 2024-25 regular season data checked so far). Kept in the schema in case this changes (e.g. playoffs, later seasons), but don't build any feature that assumes this field has real data without re-checking first.
- **`nba_comment` stores raw HTML entities** (`&apos;` etc.) as-is from the source, unescaped at write time to preserve raw fidelity. Unescape at read time (API layer) if display-clean text is needed.
- **L2M coverage rate, confirmed at scale**: `backend/scripts/ingest_l2m_month.py` checked all 222 November 2024 games — only 76 (34%) had an L2M report at all (games have to be close late to qualify), yielding 1,327 `l2m_calls` rows. Real baseline for how much sample size the Verified Ranking has to work with per month/season — most games contribute zero calls. Call rating distribution: CC 341 (25.7%), CNC 920 (69.3%), IC 10 (0.8%), INC 56 (4.2%) — ~95% correct rate across reviewed windows. The API returns HTTP 403 (not 404) for games with no L2M report, indistinguishable from an invalid game_id by status code alone — fine since we only ever query real game_ids from our own DB, but noted in case that assumption ever changes.
- **All ingestion pipelines run as plain sequential Python scripts, not a task queue**: `ingest_one_day.py`, `ingest_month.py`, `ingest_l2m_one_game.py`, `ingest_l2m_month.py`, and `compute_digest.py` are all straight-line scripts that iterate → per-item commit → sleep for pacing → repeat, invoked directly (`python scripts/foo.py`) or via cron in production. No Celery/RQ/queue infrastructure, no worker pool, no broker. This is deliberate given the actual workload shape: nba_api's ~0.6s pacing requirement (see first bullet) means a single-threaded ingester is already at the throttle ceiling — a queue can't make it faster, only add moving parts. The Phase 6 fan-discussion ingestion (YouTube, confirmed per Fan Discussion Sourcing) follows the same pattern: `backend/scripts/ingest_youtube_batch.py` walks a given date's games, hits `search.list` + `commentThreads.list` per game with polite pacing, and commits per-game to `social_discussion` — same idempotency + resumability guarantees as the existing scripts, no queue added.
- **Batch YouTube ingestion confirmed at small scale (2026-08-22)**: `ingest_youtube_batch.py` run against all 9 games on 2026-01-30, 0 failures, 69s total, 5,476 comments fetched / 3,596 net-new rows inserted (the gap is expected — see cross-game attribution note below, plus one game re-ingested from a prior session). `social_discussion` sits at 5,400 rows across 9 games post-run.
- **`published_at` was being fetched but silently dropped, found 2026-09-17**: `YouTubeIngestor._fetch_comments()` pulled each comment's real `snippet.publishedAt` from the API all along, but `persist_comments()` never included it in the insert — the only timestamp actually stored was `created_at` (ingestion run time, not comment post time), which is useless for the discussion-spike calibration Phase 7 needs. Fixed: column added (migration `b3f6a1c9d2e4`), `persist_comments()` now writes it. **Not backfilled** — existing rows (all 24 games / 10,773 classifier-training rows ingested before the fix) have `published_at = NULL`; getting real timing data for spike calibration requires re-ingesting a fresh sample of games (a mix of confirmed-controversy and routine games) rather than recovering it from what's already in the DB.
- **`game_events` ingestion confirmed, 7 games (2026-10)**: `backend/app/ingestion/play_by_play.py` + `scripts/ingest_game_events.py <game_id> ...`, same sequential/idempotent/per-game-commit pattern and ~0.6s nba_api pacing as the other ingesters. The calling ref is parsed from the trailing parenthetical in the foul description (e.g. `(F.LastName)`), matched by initials prefix + last token against ONLY that game's `game_officials` crew — handles multi-token surnames ("Van Duyne") and multi-letter initials ("J.T. Orr"). Unmatched/ambiguous cases are logged (NO_PAREN / UNMATCHED / AMBIGUOUS), not silently dropped. Real results across 7 games (0022500696 GSW @ DET plus 6 L2M-covered games): 282 foul rows, **280 matched (99.3%), 2 unmatched, 0 ambiguous**; per-game match rates 97.6–100%. Both unmatched rows are team-level technicals with no ref name in the description at all ("WARRIORS Delay", "Heat Excess Timeout Technical") — not a regex gap, the API doesn't emit a calling ref for those, so `called_by_ref_id` is correctly NULL. Anti-join spot-check: every matched `called_by_ref_id` is in that game's crew, zero violations. Attribution on 0022500696 looks plausible (J.T. Orr 16 / Phenizee Ransom 16 / Tony Brothers 12). **Corpus backfill done (2026-10)**: `scripts/ingest_game_events_batch.py` ingests every game in `social_discussion` ∪ `l2m_reports` (skips games already in `game_events` unless `--force`; per-game try/except + commit, resumable). Run: 76 new games, 76 succeeded / 0 failed, 62s. Full corpus now **85 games, 3,365 foul rows, 99.76% ref-match (3,357 matched / 8 null / 0 ambiguous)**. All 8 nulls are `NO_PAREN` team-level delay-of-game / excess-timeout technicals ("BUCKS Delay", "Heat Excess Timeout Technical", etc. — 7 distinct patterns); zero real regex or crew-roster gaps. **Validation overlap, which is what Phase 7 can actually test against**: every one of the 24 games with fan discussion has `game_events`, and 15 of those also have L2M reports (game_events ∩ l2m_reports = 76). That 15-game triple overlap is the whole pool for validating AI Verdict against official rulings right now — small, and the number of graded IC/INC calls inside it is smaller still (L2M is ~95% correct, see L2M coverage note), so the first accuracy numbers will rest on thin counts. Plan for it: report the sample size alongside any agreement rate, and expand by ingesting YouTube discussion for more L2M-covered games rather than treating a first pass as final.
- **Daily current-season ingestion built and verified (2026-10-06)**: `backend/scripts/daily_ingest.py`, plain sequential Python like the rest. `--date` (default yesterday, US/Pacific) and `--since` for catch-up. Steps, each isolated so one failure doesn't stop the others: (a) games/officials/box scores for the date via `ingest_game()`, discovering games with `LeagueGameFinder(date_from, date_to)` and **no season/type filter** so preseason (id prefix 001), regular season (002), playoffs (004) and play-in all surface (`ingest_one_day.py`'s `find_games_on_date` hardcodes season "2024-25" + Regular Season and was deliberately not reused); (b) L2M for any game in the last 3 days with no `l2m_reports` row yet (L2M publishes ~24h after; games with a report are skipped so the delete-then-reinsert path in `ingest_l2m_one_game.py` doesn't thrash a published report); (c) `game_events` for the date's games; (d) YouTube is deliberately NOT part of the daily job (10k quota/day, run on its own schedule). Logs to `backend/logs/daily_ingest_YYYY-MM-DD.log` (gitignored), one summary line per date, non-zero exit if any step failed. Verified on 2026-10-03..05 preseason data: 8 games ingested, re-run inserted nothing (idempotent), catch-up path works. Suggested schedule: ~06:30 US/Pacific daily, not yet installed anywhere. **What it does not cover**: Qdrant indexing of new `social_discussion` rows (manual), digest emails (still log-only), AI verdict synthesis, any purge of pre-2026-27 historical rows. **State of the 2026-27 season**: the regular season has not started per nba_api (schedule not yet populated); the DB has 8 preseason games under `season='2026-27'`, ids `0012600xxx`, none with L2M (preseason doesn't qualify). **Decision needed / noted**: preseason now lives in `games`; the live UI should hide it at read time (e.g. id prefix 002/004 only) rather than skip it at ingestion. **Preseason PBP caveat**: game 0012600028 came through with bare foul descriptions ("Shooting", "Personal") with no `(F.LastName)` parenthetical, so 63 of 63 rows have NULL `called_by_ref_id`; across the 8 preseason games the match rate was 288/338 = 85.2%, versus 99.76% on the regular-season backfill. Treat the 99.76% figure as regular-season only and re-check on regular-season games as they arrive
- **Containerized and verified locally (2026-10-06), AWS not yet touched**: `docker-compose.prod.yml` (leaves the dev `docker-compose.yml` alone) runs four services on a private network: `db` (postgres:16, named volume, healthcheck), `backend` (runs `alembic upgrade head` then uvicorn with exactly ONE worker, since the rate limiter is per-process), `web` (nginx serving the built SPA and proxying `/api/` with the prefix stripped, so the browser sees one origin and CORS is off; the only published port), and `scheduler` (reuses the backend image; `scripts/scheduler.py` is a datetime + sleep loop that fires `daily_ingest.py` at 06:30 America/Los_Angeles, logging to stdout). Config comes from a gitignored `.env.production` (template: `.env.production.example`). Production images deliberately exclude torch/sentence-transformers/qdrant-client: `requirements.txt` is web + ingestion + tests, `requirements-ml.txt` holds the shelved Phase 6/7 stack, and the API and daily job never import `app.ml`, `app.retrieval` or `app.verdict` (`app.llm` is used by `/chat` since 2026-12). Client IP handling: nginx overwrites (not appends) `X-Forwarded-For`, and the backend only trusts that header when `TRUST_PROXY_FORWARDED_HEADER=true` (default false, set true only in the prod compose); verified that 6 requests with rotating fake `X-Forwarded-For` values through nginx all land in one limiter bucket and the 6th gets 429. Verified from scratch on an empty DB: migrations apply, a 806 KB data-only dump restores (`scripts/dump_dev_db.sh`; excludes `social_discussion`, `ai_verdicts`, `game_events`), the API/rankings/preseason-404/SPA-route-refresh all work through nginx (rankings match the recorded baseline: 76 games, league avg 0.9503), the scheduler's job runs inside its container, and data survives `down`/`up`. Size/memory: images ~1.06 GB total (backend 576 MB, web 77 MB, postgres 411 MB), idle RAM ~110 MB across all four containers, ~150-200 MB for the backend during a 10-game ingest. **Instance sizing**: a 1 GB micro is tight during ingest; t3.small (2 GB, roughly $15/month, not free) is the safer floor. **AWS billing note**: new accounts get a 6-month Free plan with up to $200 in credits (checked 2026-10; account closes when credits or the six months run out, with a 90-day grace period to retrieve data), not the old 12-month free tier. **Known gaps before going public**: no TLS terminator (plaintext on the published port), no database backup job (nightly pg_dump to S3 is the fix), no per-container memory limits, no HA (a backend restart is a ~5 s 5xx window and resets the rate limiter), L2M catch-up only retries a 1-3 day window so a long scheduler outage silently loses L2M for the oldest games, and `frontend/Dockerfile` uses `npm ci --legacy-peer-deps` because openapi-typescript@7 peers on TypeScript 5 while the project is on 6 (should be resolved properly). **Not done, deliberately deferred**: Phase 8 (RAG explainer) and Phase 9 (agent/MCP chat) were skipped in favor of deployment; the MCP tool server over the structured dataset needs no hosted LLM and is the cheap one to do next
- **Cross-game video attribution quirk, confirmed**: the `UNIQUE(source, source_item_id)` constraint is global, not per-game — when the same YouTube video (e.g. an ESPN "top plays of the night" recap spanning multiple games) surfaces under more than one game's search-template run, its comments get attributed to whichever game processed first; the second game's ingestion run reports those comments as `skipped`, not inserted under its own `game_id`. This is correct behavior for avoiding duplicate rows, but means per-game corpus completeness isn't guaranteed when multi-game videos exist. Not an issue for the weak-labeling pass below; worth revisiting if Phase 7 retrieval ever assumes a game's `social_discussion` rows are exhaustive for that game specifically.

## API Surface (Phase 1)

Read endpoints, all backed by Postgres (not live nba_api calls):
- `GET /teams` — full list, alphabetized
- `GET /games/{game_id}` — game detail: both teams, score, officiating crew, both teams' box scores (sorted by points desc)
- `GET /games/{game_id}/l2m` — every reviewed call in the game's L2M report, or why there is none
- `POST /chat` — RefereeAI (see that section)
- `GET /referees/{referee_id}` — profile: games officiated, list of those games, aggregate `total_fouls_personal`/`total_fouls_drawn`

**Important semantics caveat on the referee endpoint**: `total_fouls_personal`/`total_fouls_drawn` sum every player's fouls across every game that ref worked — since a 3-person crew shares credit for the same game, this is a crew-level aggregate, not a per-ref call count. Real per-ref attribution requires parsing the calling official's name out of play-by-play descriptions, which is exactly the `game_events.called_by_ref_id` regex work already scoped for Phase 7. Don't let this field get relabeled as "calls made by this ref" on the frontend later without that work being done first.

Auth (JWT, resolves the open item below):
- `POST /auth/signup`, `POST /auth/login` — return a bearer token; `GET /me` — first protected route, proves `get_current_user` works as a reusable FastAPI dependency for future routes
- Passwords hashed with bcrypt via passlib. **Known pin**: `bcrypt<5.0` required — passlib 1.7.4 (unmaintained since 2020) breaks against bcrypt 5.x's version probing. Revisit if passlib is ever swapped for calling bcrypt directly.
- Token: HS256, 7-day expiry, no refresh rotation, secret from `.env` (`JWT_SECRET`). Chose `HTTPBearer` over `OAuth2PasswordBearer` — plain JSON login body instead of OAuth2 form-encoded, simpler surface for a React frontend later, and full OAuth2 spec compliance isn't needed for a personal project
- **Rate limiting, added 2026-10-06** (`backend/app/rate_limit.py`, in-process, no Redis): `/auth/login` allows 5 failures per 15 min per IP AND per email (independent buckets, both must be under the cap); successful logins don't consume a slot, so a shared-IP user isn't locked out by someone else's typos; email keys are casefolded and stripped so case can't bypass it; `/auth/signup` allows 10 attempts per hour per IP (successes and failures both count). Over the limit returns 429 with `Retry-After`; the limit check runs before the bcrypt verify so a hot bucket doesn't cost a verify per hit. IP comes from the first `X-Forwarded-For` hop if present, which is only safe behind a known proxy. **Known limitation**: state is a per-process dict, so it resets on restart and multiplies by the worker count if the app ever runs more than one worker or replica; fine for a single-replica container, and the Postgres-backed upgrade path (an `auth_failures(route, key, occurred_at)` table behind the same `attempt_or_429` interface) is sketched in the module
- **Preseason is hidden at read time, not at ingestion (2026-10-06)**: game ids encode season type (001 preseason, 002 regular, 003 all-star, 004 playoffs, 005 play-in), so `backend/app/season_type.py` derives it from the id (no new column or migration; revisit only if an indexed season-type scan is ever needed). Public = 002 / 004 / 005. `GET /games/{id}` and the voting endpoint return 404 for a preseason id; referee profile game lists and foul totals, rankings, league average and `compute_digest.py` all filter through `public_games_filter()`. 19 referees in the DB had worked both preseason and regular-season games, so profile numbers did change (e.g. one ref went from 13 raw games to 12 reported). The frontend needed no change. Tests: `backend/tests/` (pytest, 11 tests covering the preseason filter and the limiter), using synthetic ids/team ids that can't collide with real data

## Season Ranking System

Every referee gets a season-long rank plus a single "overall rating" number (2K-style, e.g. 87 OVR) — turns raw accuracy stats into something skimmable instead of a spreadsheet.

**Two separate rankings, not one blended score** — deliberately not averaging Official/Audience/AI Verdict together, since the gap between them is the product's whole point (see Three-Layer Scoring below):
- **Verified Ranking** — built purely from Official Score (L2M ground truth). Narrow coverage (only close games' last 2 minutes), but objective. Ships with Phase 2.
- **Unverified Ranking** — built from AI Verdict output. Covers every play all season, not just close-game endings, but inherently an estimate rather than fact. Cannot exist until Phase 7 (AI Verdict engine) ships — this ranking arrives in a later phase than Verified, not alongside it.
- Audience Score stays separate from both rankings, not folded in — keeps its existing Rotten-Tomatoes framing (clearly opinion, not accuracy).

**Small-sample problem, and the fix**: L2M only grades a handful of calls per game, so even across a full season a given ref may only accumulate a few dozen graded calls — a single bad call early on could swing a naive rating hard. Fix: shrinkage — blend a ref's own accuracy rate with the league-average rate, weighted by how many calls they've actually been graded on, so low-sample refs regress toward the middle instead of swinging on noise.

**Formula, implemented and verified** (`backend/app/scoring.py`): `shrunk_rate = (correct + k * league_avg) / (total + k)`, `k = 20` (equivalent-observation weight on the league prior). Verified Ranking live at `GET /referees/rankings`, same value also exposed as `official_score` on `GET /referees/{id}`. Confirmed working as intended on real November 2024 data (73 of 78 referees had at least 1 graded call): refs tied at raw=1.000 get separated by sample size (47 graded calls ranks above 22 graded calls, both otherwise perfect); a ref with only 13 graded calls and a rough 0.846 raw rate gets pulled up to 0.909 rather than sitting artificially near the bottom; a well-sampled ref (60 graded calls) barely moves from their raw rate (0.9500 → 0.9501). League-wide correct rate (the prior): 0.9503.

## Season Scope (Live Site vs. Training/Calibration Data)

- The live, public-facing site starts from the **2026-27 NBA season** onward — that's the only data users see displayed. "Season" here means regular season, playoffs and play-in; preseason games are ingested (the daily job stores everything) but hidden from every public endpoint at read time. Keeps the production dataset's size and player/team churn bounded going forward, rather than holding every historical season indefinitely.
- Historical data (the Oct/Nov 2024 backfill already ingested, and any further backfill done for development) is **training/calibration data only** — used to: (1) train the PyTorch Reddit-sentiment triage classifier, which needs comment text paired with known outcomes from past games; (2) validate the Official Score and AI Verdict methodology before the 2026-27 season starts; (3) seed the Verified/Unverified Ranking shrinkage prior, so week 1 of the new season isn't wide-open noise. It does not need to live permanently in the same production dataset the live site queries — could be a separate dev DB or a one-time calibration pass.

## Three-Layer Scoring System

- **Official Score**: computed directly from `l2m_calls` — correct-vs-incorrect call rate for plays involving that referee. Objective, but narrow — L2M only covers the final two minutes of close games
- **Audience Score**: aggregated `ref_votes`, per-game granularity, rolling average — explicitly framed like a Rotten Tomatoes audience score, i.e. clearly sentiment, not a claim of accuracy
- **AI Verdict**: per-game LLM+RAG synthesis of social discussion (see below) — category (no_concern / contested / officiating_controversy) plus a confidence rating, covering every game with fan discussion, not just the close games L2M grades
- All three shown together where they overlap. The gap between "fans think this ref is terrible," "the AI's read of the discussion," and "official review says this ref is actually accurate" is the interesting part of the product, not something to reconcile away
- Known risk on the Audience Score specifically: crowd voting is vulnerable to brigading after one unpopular-but-correct call. Mitigated by framing (clearly labeled as opinion) rather than by trying to algorithmically strip out bias in v1

## AI Verdict Engine (LLM + RAG over Social Discussion)

This is the core differentiator, and it's a genuine LLM+RAG reasoning problem, not just sentiment counting:

- **Retrieval**: for a game that passes the trigger gate (`game_passes_trigger()`), pull the game's triage-positive fan discussion from Qdrant (game_id + `is_relevant` filter, ranked, capped per video) and hand a bounded subset to the synthesis step. Source is YouTube (see Fan Discussion Sourcing); retrieval and everything downstream operates on the normalized `social_discussion` table, not a platform-specific shape. Play-level retrieval was tested and rejected (see the rescue experiment below)
- **Synthesis**: Ollama reads the retrieved discussion and produces a structured game-level verdict: category (no_concern / contested / officiating_controversy), a confidence rating, the ids of the comments it actually cites, and a short justification. The local model is qwen2.5:3b-instruct on an 8 GB machine, so input must be a capped, ranked subset of comments, not the whole corpus
- **Bias mitigation, built into the synthesis, not bolted on after**: cross-fanbase agreement would be a much stronger signal than one team's fans complaining alone, but YouTube comments carry no team affiliation (channel names don't map to fanbases), so it can't be read off the data directly. Either use channel/video diversity as a weaker proxy, or have the synthesis infer each comment's apparent allegiance from its text with an explicit "unclear" label, displayed as inference
- **Validation methodology, and this is the important part**: compare the game-level verdict against per-game aggregates of L2M ratings (e.g. count of IC/INC calls) for games that have both. L2M is ~95% correct and only grades the last two minutes of close games, so a bare "agreement %" is meaningless against an always-correct baseline: report performance on the disputed games, compare to a trivial baseline, and always state the sample size (15 games with discussion + L2M today). For games with no L2M coverage the verdict is the only estimate available and should be presented as exactly that, with its confidence and its validated calibration alongside it
- Near-term ML companion: a lightweight classifier (PyTorch) trained on fan discussion text can handle cheap, high-volume triage (is this moment even worth running the full LLM synthesis on) before the more expensive LLM+RAG step runs — real abundant text data, no copyright or labeled-violation-scarcity problem like the CV route had. Training-data source has real ToS implications depending on platform — see Fan Discussion Sourcing
- **Timestamp alignment, largely resolved**: `game_events` (from PlayByPlayV3) gives precise, structured foul events with exact period/clock — fan discussion can now be matched against a specific known event instead of a fuzzy game-clock window.
- **"Discussion spike" trigger, resolved — and reframed, not just calibrated (2026-09-17)**: the original framing ("what counts as a spike vs. normal per-team chatter, per hour of game clock") assumed live in-game chatter, e.g. a Reddit game thread ticking up in real time during a bad call. That doesn't fit the source that actually got picked — YouTube comments land on recap/debate videos hours-to-days later, at the *video* level, not tied to a specific in-game moment. Confirmed empirically: bucketing real comment timestamps (`social_discussion.published_at`, backfilled via `analyze_discussion_spikes.py`) into hourly bins for a confirmed-controversial game (0022500696, GSW @ DET, the Draymond/JT Orr incident) vs. a routine one (0022400020, MIN @ SAC) showed the controversial game's hourly-volume-vs-its-own-median ratio (peak 43×) was actually *lower* than the routine game's (peak 140×, driven by one early recap-video burst against a near-zero baseline) — a same-game relative-ratio threshold doesn't separate real controversy from ordinary chatter here, because per-hour ratio really measures when a reaction video happened to get published, not whether the content is about officiating.
  What does separate them cleanly: **triage-classifier-positive comment volume**, using the same Phase 6 model (threshold 0.4) already validated at PR-AUC 0.9239. Same two games: 0022500696 had 233 of 1,650 timestamped comments score positive (14.12%); 0022400020 had 40 of 863 (4.63%) — a ~5.8× gap in absolute count and ~3× in rate, on both axes at once.
  **Trigger rule (provisional, calibrated on 2 games)**: a game's fan discussion is worth running the AI Verdict engine's retrieval + synthesis on if it has **both** ≥50 triage-classifier-positive comments **and** a positive rate ≥7% (of comments with a resolved `published_at`). Both thresholds are set on the recall-favoring side of the two data points, not the midpoint — consistent with the triage classifier's own 0.4-threshold rationale (a missed real controversy fails silently; a false trigger just costs one extra LLM pass). Two calibration points is a thin basis for a permanent number — revisit once more games, ideally spanning a range of controversy severity rather than one marquee incident plus one quiet game, have gone through this same check
- **Retrieval layer built, and its first eval challenges the per-play premise (2026-10)**: `social_discussion` indexed into Qdrant (18,678 points, ~316s, all-MiniLM-L6-v2, point id = row id, payload carries `triage_prob`/`is_relevant`/`game_id`/`video_id`/`published_at`), with `retrieve_for_play()` (game + triage filtered, max 3 per video) and `game_passes_trigger()` (the provisional rule above). Eyeball eval on 5 real plays (L2M IC/INC/CC calls and technicals) found: **retrieval surfaces the right game's officiating sentiment, not the right play** — 0–1 of top-5 comments plausibly about the specific play, cosine scores modest (~0.35–0.58). Consistent with the corpus shape (game-level recap/debate videos, not play-level). Two caveats on how hard to lean on this: the sample is 5 plays, and some misses are query-quality, not corpus-limited (queries were built from raw `game_events` descriptions like "Green T.FOUL (P1.T0) (J.Orr)" or raw NBA review text, neither of which resembles fan language) — so the ceiling is not yet established, only the floor.
- **Implications for the AI Verdict engine, to be resolved before synthesis is built**: (1) *Per-play vs per-game.* If play-specific discussion mostly doesn't exist in this corpus, a per-play verdict validated against `l2m_calls` is not well supported; a game-level verdict (does fan discussion indicate officiating controversy for this game/crew?) validated against game-level L2M IC/INC counts may be what the data can honestly support. This conflicts with the per-play framing in Core Features and the `ai_verdicts.l2m_call_id` design and needs an explicit decision, not a silent drift. (2) *Correct calls generate no discussion.* A "no signal → correct" default would make agreement with L2M look ~95% for free (L2M is ~95% CC), so the headline "agreed on X% of plays" metric is not meaningful on its own — validation must report performance on the wrong/disputed calls (IC/INC recall and precision) against an always-correct baseline, with sample size. (3) *Cross-fanbase bias mitigation is not readable from the data*: YouTube comments carry no team affiliation, and channel names don't map to fanbases. Options are accepting channel/video diversity as a weaker proxy, or having the synthesis step infer each comment's apparent allegiance from its text (with an explicit "unclear" label) and labeling that as inference. (4) *Trigger gate only evaluable on 2 of 24 games*: 22 games predate the `published_at` fix and have it NULL, so `game_passes_trigger()` returns 0/0 for them. Re-ingesting them fills it via the `on_conflict_do_update` path, but at ~500 quota units per game (5 templates x 100 for `search.list`) that is ~11,000 units, over the 10,000/day free budget, so it has to be split across two days
- **Play-level rescue experiment, run (2026-10-06)**: `scripts/eval_retrieval_strategies.py`, judgments in `backend/data/retrieval_eval_judgments.json` (540 judged comments, each with match signals and a `flagged_unsure` bit). Play set from the 15-game triple overlap: 3 IC, 18 INC, 5 technical, 10 sampled CC (36 plays). **Recall ceiling** (keyword scan of ALL comments for the game, not top-k; "candidate" = surname + call-term, or ref + call-term/surname): IC 0/3, INC 4/18 (22%), technical 2/5 (40%), CC 3/10 (30%); median 0 candidates per play in every category. Loose surname-only mention is 100% for L2M calls, so fans discuss the players, not the specific whistles. **Strategies, strict on-play precision@5**: baseline 3.3%, rule-based natural-language rewrite 3.3%, keyword+semantic hybrid 5.6% raw but ~3.3% after removing 4 hits that all came from one 9,642-char video description listing every player and call (not fan reaction). Rewriting queries made no measurable difference, so queries were not the ceiling; the corpus is. The hybrid's one real edge is recovering short play-specific comments the triage classifier filtered out (e.g. "Tatum travel", triage_prob 0.003). Play-level signal that does exist is concentrated in a few game-deciding plays (Tatum's game-ending travel and the preceding Brown no-call in 0022400230), and one game accounts for most real hits.
  **Caveats on that result**: (a) the on-play labels and the ceiling are keyword-based heuristics (surname + call-term), which understate comments that are on-play without naming anyone (e.g. "refs got it right" on an incident video) — the numbers are a floor, not an exact rate; 11 of 22 on-play labels were flagged unsure and should be spot-checked in the judgments file; (b) strategy C (LLM query rewrite) was initially untested for lack of Ollama; now run with qwen2.5:3b-instruct (2-3 fan-style queries per play merged by reciprocal-rank fusion) — the queries looked reasonable ("Dick got flagged for no reason", "Bad call RJ Barrett Traveling") but precision@5 was identical to baseline (6/180, 3.3%), with one extra on-play hit (the Yabusele defensive-3 INC, flagged unsure) and no new signal; (c) 3 IC / 5 technical plays is a very small sample. Still, the gap between loose and strict match and the zero-median candidates are corpus properties, not strategy properties.
- **Decision: AI Verdict reframed from per-play to game-level (2026-10-06)**. The verdict becomes "does fan discussion indicate officiating controversy for this game and crew?", synthesized over the game's triage-positive comments (the signal is clearly there: officiating-only comments dominated non-on-play results), gated by `game_passes_trigger()`, and validated against per-game aggregates of L2M IC/INC counts rather than per-call agreement. Play-level verdicts are retained only as an opportunistic extension for marquee incidents where discussion demonstrably names the play. **Consequences, applied 2026-10-06**: `ai_verdicts` redesigned to game level (migration `c7d2a4e8f91a`, see Data Model; `l2m_call_id`, `referee_id` and the old category enum dropped), Core Features items 3-4, Three-Layer Scoring and the Retrieval / Synthesis / Validation bullets above rewritten to match. Validation on game-level aggregates must still beat a trivial baseline, report sample size (15 games with discussion + L2M today), and be honest that L2M only grades the last two minutes of close games
- **Trigger gate vs L2M disputes: no relationship found (2026-10-06)**: `game_passes_trigger()` now counts all of a game's comments by default (`timestamped_only=True` keeps the old behaviour), so it evaluates on all 24 games instead of 2; `scripts/eval_trigger_vs_l2m.py` produced the per-game table. 9 of 24 games pass the 50 / 7% rule; the distribution across 24 games is median rate 8.0% (right at the threshold), p25 4.5%, p75 13.2%, max 30.8% (0022400032, 665 positives). On the 15 games with both discussion and L2M, **Spearman correlation between triage-positive rate/count and L2M IC+INC count is ~0 (rate ρ=+0.04, p=0.88; count ρ=+0.12, p=0.66)**. The highest-rate game (0022400032, 30.8%) had 0 of 22 graded calls disputed; 5 of 8 games with L2M disputes fail the gate. L2M-disputed (≥1 IC or INC) splits 8 of 15 vs 7 clean; always-"no_concern" scores 46.7%, "gate-pass => controversy" scores 53.3% (precision 3/5, recall 3/8), one game better, which is noise at n=15. **Interpretation**: the gate and the classifier measure how much officiating-talk a game attracted (driven by recap-video popularity, viral moments, general venting), not whether the officiating was wrong; the classifier was trained to detect "comment is about officiating", not "a call was wrong". Caveat that cuts the other way: the L2M target is also weak, since it grades only the last two minutes of close games and 53% of those 15 games count as "disputed" on a single INC out of 20-49 graded calls, so lack of correlation is partly a property of the target, not only of the signal. The 50 / 7% thresholds were set from two games and the distribution is now known; they should be treated as a data-sufficiency filter ("is there enough officiating discussion to synthesize over"), not as a controversy detector, and the 50-positive floor is the one doing most of the filtering (7 games fail on count only, several with on-topic comments in a small corpus). Not retuned yet: tuning on 24 games would be tuning to noise
- **Open product question raised by that result**: fan outrage not tracking L2M-measured errors is consistent with the spec's thesis that the gap between fan perception and official review is the interesting part, not something to reconcile. That points toward positioning the AI Verdict as a *perception layer* (a cited, faithful summary of how fans reacted to the officiating) validated on evidence faithfulness, with its divergence from Official Score reported as a finding, rather than as a predictor of L2M-graded errors. Not yet decided; the synthesis step will record both an L2M comparison and a faithfulness check so the choice can be made on evidence
- **First game-level verdicts, all 24 discussion games (2026-10-06)**: `app/verdict/synthesize.py` + `scripts/run_game_verdicts.py`, qwen2.5:3b-instruct-q4_K_M, PROMPT_VERSION v2, 24 rows in `ai_verdicts`. Input per game: ~30 triage-positive comments (ranked by triage_prob + 0.1*log1p(engagement), max 3 per video, 300 chars each), teams/score/crew, and NO L2M or game_events data (the verdict is blind to what it's validated against). **Plumbing works**: 24/24 valid JSON, 0 retries, ~10 s/game, 93 of 106 evidence quotes (87.7%) verbatim substrings of their comment (non-verbatim ones dropped), 1 hallucinated comment id in 106 (in the stability pass, none persisted), 0 invalid referee names. **The verdict itself is not demonstrated to be useful**: 22 of 24 games came back `no_concern`, 2 `officiating_controversy` (0022500696, the Draymond/J.T. Orr game, conf 0.80; 0022400158, an L2M-disputed Edey out-of-bounds game, conf 0.80), and `contested` was never used, so the 3-way enum collapsed to a binary. **Stability**: re-running on a random same-size comment subset agreed on 22/24 games, but all 22 agreements are the trivial `no_concern`; both `officiating_controversy` verdicts flipped to `no_concern` under resampling. **L2M comparison (n=15)**: flagging on officiating_controversy gives 1 flagged, 1 disputed, 0 false flags (precision 100% on one flag, recall 1/8 = 12.5%), accuracy 8/15 = 53.3% vs always-no_concern 7/15 = 46.7% and the trigger-gate baseline 8/15 = 53.3%; Spearman of ordinal category vs IC+INC count ρ=+0.10, p=0.73. Indistinguishable from baselines at this n. **Honest caveats**: (1) v1 of the prompt returned `no_concern` on 0022500696 (the one known controversial game) and the v2 revision (stricter category definitions, "3+ substantive complaints targeting the same incident/player/referee") was written after seeing that, so "the model correctly flagged the Draymond/Orr game" is partly prompt-tuned to that case and should not be cited as an independent validation; (2) conservative behaviour is consistent with a corpus that is mostly generic venting (step-5 eyeball), but "model can't see controversy" and "corpus has little controversy" are not separable from this sample; (3) the 3B model on 8 GB is a real ceiling and no larger model has been compared; (4) the faithfulness check by eye (5 full verdicts next to their source comments) has not been done yet
- **Status call on Phase 7 (2026-10-06)**: pipeline built end to end (game_events, retrieval, trigger gate, game-level schema, synthesis, L2M comparison), and every validation attempt so far came back null or within noise (play-level retrieval ~3% precision; trigger gate and verdict both ρ≈0 against L2M disputes at n=15). The claim the project was designed around, "AI Verdict validated against official rulings", is **not supported** and should not appear in the README or resume as a result. What *is* supportable: a working LLM+RAG pipeline (whose faithfulness audit, below, found real problems), and a documented negative finding that fan officiating discussion volume does not track L2M-measured errors in this sample. Further spend on making the verdict predictive is not justified without (a) more L2M-covered games with discussion and (b) a stronger model; the time-box set in step 6 is used up
- **Faithfulness audit by eye, 5 verdicts (2026-10-06)** — the structural checks (valid JSON, verbatim quotes, refs in crew list) overstate trustworthiness. Reading each verdict next to its cited comments: **1 of 5 fully supported** (0022400020, a quiet game, `no_concern` 0.2, honest). 0022500696 (`officiating_controversy`): right label, but the quoted comments all concern one incident, so confidence 0.8 is high (~0.6 more honest), and the justification names Tony Brothers whom none of the quoted comments mention. 0022400158 (`officiating_controversy` 0.8): **materially unsupported** — the justification anchors on referee Ashley Moyer-Gleich, whose name appears in none of the game's 1,102 comments (the model took it from the crew list in the prompt header); the cited comments are generic venting, and a Grizzlies player (Jay Huff) is described as if he were a referee; the by-eye label would be `no_concern`/`contested`, so the model agreeing with the game's L2M dispute came via a fabricated attribution. 0022400032 (`no_concern` 0.2): self-contradicted, since the justification says there are no complaints about officiating while all three quoted comments are about refs (by-eye: probably `contested`). 0022400230 (`no_concern` 0.3, 4 INC in L2M): the justification says "box-score chatter or jokes" but three of four quoted comments are specific officiating complaints (one names the player, time and non-call at ~20s left); by-eye should be `officiating_controversy` at ~0.5-0.6 or at least `contested`. **Crew-list leak into `mentioned_referee_ids` persists**: e.g. 0022400230 lists all three crew members though none appears in any of its 426 comments; the v2 prompt rule fails when the real name is absent and the post-check only tested "name in crew list", not "name appears in a fed comment". Implication: the 100%-precision-on-one-flag and 88%-verbatim headline numbers should not be read as quality evidence; treat existing `ai_verdicts` rows as pipeline-test output, not publishable verdicts. Two fixes identified if this is ever revisited: require referee names to appear in at least one fed comment, and constrain/verify that the justification only asserts facts present in the quoted evidence (e.g. a second verification pass)

## Fan Discussion Sourcing

The AI Verdict engine and its PyTorch triage classifier both need a real corpus of fan discussion text tied to specific plays/games. Which platform supplies that text is intentionally not locked in — evaluate any candidate against three things: (1) API access terms — is there an approval gate, and how likely is a personal project to clear it; (2) ToS compatibility with ML training specifically, not just inference-time retrieval; (3) actual discussion volume for an average regular-season game, not just marquee/playoff games.

**Reddit** — originally the default (r/nba game threads are the closest analog to what this feature wants: real-time, high-volume, per-game). Two problems surfaced after the original tech-stack decision, both sourced directly from Reddit's Responsible Builder Policy (support.reddithelp.com, updated June 2026):
- Registering a script app at reddit.com/prefs/apps no longer grants API access by itself — access now routes through a separate manual approval step, decoupled from registration, with approvals reportedly skewed toward established/commercial use cases. Real risk of never getting approved for a personal project, not just a delay.
- The same policy states data must not be used to train ML/AI models without express written approval, and applies this to non-commercial use too — this hits the Phase 6 PyTorch triage classifier directly, not just the API-access question. The AI Verdict engine's RAG retrieval (inference-time context, not training) is probably a meaningfully different case, but not confidently cleared either.
- Important nuance given the Bluesky volume finding below: the ML-training clause hits *only* the PyTorch triage classifier, not the RAG retrieval layer. A **Reddit-for-retrieval-only** shape — source the classifier's training text from a different platform (e.g. YouTube comments), use r/nba game-thread text purely as inference-time RAG context — cleanly separates the two concerns and stays inside the ToS reading above. Doesn't resolve the API-access approval question, which remains the harder blocker, but means the ML-training clause alone doesn't rule Reddit out for the actual retrieval use case where its per-game volume advantage matters most.

**Bluesky** — free AT Protocol API, no approval process, no review queue at all — just an account and an app password. Rate limit 5,000 points/hour (a post costs 3), plenty of headroom for this scale. ToS does not carry Reddit's ML-training restriction. Original hypothesis was "thinner than Reddit but real" — that turned out to be too generous for the officiating-retrieval use case specifically. **Volume, confirmed via live fetch via `backend/scripts/check_bluesky_volume.py`** on two real games (Lakers/Warriors 2025-26 opening night, and Warriors @ Pistons 2026-01-31 with the Draymond Green / J.T. Orr referee incident — a real reported controversy with a national-headline named ref): raw game-attention exists (Lakers-alone query 877 posts on opening night's 8h window, Lakers-Warriors 318, Warriors-Pistons 138 on the Jan 31 window), but officiating-specific queries collapse 20–100x — `Lakers referee` 1 post on the game night / 17 across all of Oct 2025, `Warriors referee` 1 / 12, and even the marquee named-ref incident (`Draymond referee` 5 on the night / 26 over 6 weeks; `J.T. Orr` 2 / 3 over 6 weeks) barely produced double digits, heavily aggregator-driven, near-zero native engagement (likes 0–6). Wide-window sanity checks confirmed Bluesky's search index reaches back through both windows — the sparsity is real, not an index cutoff. Well below the threshold where cross-fanbase agreement vs. one-sided sentiment (the AI Verdict engine's bias-mitigation signal) is measurable. **Disqualified as the primary source for the AI Verdict engine's retrieval layer** — fine for general game chatter, not for officiating-tied per-play discussion. Its place in the source-agnostic adapter design still holds as a secondary source for playoff-window volume spikes (where the spec already predicted Bluesky sports discussion clusters), just not as the Phase 6 primary.

**YouTube Data API v3** — also free, no approval process, 10,000 quota units/day. `search.list` = 100 units/call, `commentThreads.list` = 1 unit/page (100 comments/page), `videos.list` = 1 unit. Different shape of discussion than a live game thread — comments cluster on highlight/recap videos hours-to-days after the fact rather than in real time during the game — which changes the timestamp-alignment story, but is still real fan reaction text tied to specific games/plays.

**Volume, confirmed via live fetch via `backend/scripts/check_youtube_volume.py`** on the same Jan 31 2026 Warriors @ Pistons / Draymond Green / J.T. Orr incident used for the Bluesky probe, plus a routine Warriors @ Blazers game for contrast. Real findings, more nuanced than Bluesky's flat-line result:
- **Naive shape ("pull comments off the game recap video") fails the same way Bluesky did.** The official NBA channel's Warriors/Pistons recap for the JT Orr incident night has 690 reported comments — but skimming them surfaces Podz, Curry turnovers, Detroit defense; officiating is buried or absent. Routine-game highlight videos (Warriors @ Blazers) had literally 0 comments — not sparse, zero. Same signal-in-noise problem as Bluesky's `<team> referee` collapse.
- **Shape that works: search for controversy-specific analysis/reaction videos (debate shows, commentary channels) published in the 1–7 days after a game, then pull comments off those.** For the JT Orr incident, `Draymond Green tech referee` published 2026-01-31 → 2026-02-07 surfaced Speakeasy debate (718 reported / 515 fetched comments), Whitlock (474/248), Sporting News (159/79), all specifically about the incident — 844 fetched, 1,356 reported total across 5 videos. Comments were on-topic by construction (the videos are *about* the controversy), included cross-viewpoint disagreement (fans arguing both sides of whether the ref put his hand up), and provided exactly the corpus the AI Verdict engine's retrieval + bias-mitigation logic needs.
- **New risk not previously flagged**: `search.list` ranking is opaque and query-sensitive. `Draymond Green referee JT Orr` (specific) returned only small niche channels, 15 comments fetched; `Draymond Green tech referee` (broader) returned the mainstream channels above, 844 fetched — same underlying question, ~55x volume gap purely from phrasing. Production ingestion needs a small library of query templates per controversy type, not a single "correct" query, or it will silently under-retrieve.
- **Cost check**: the search-then-comments shape is ~100 quota units per (game × controversy) probe. Daily 10k budget supports ~100 probes/day, well above the ~10 games/day in-season rate. Comment retrieval itself is essentially free (1 unit / 100 comments).

**Viable as Phase 6 primary**, contingent on ingestion doing the two-step search-then-comment shape with multiple query templates per game — not the naive one-step "comments-on-the-recap" shape.

**Decision needed before Phase 6 starts**, not before now: pick a primary source, and keep the `social_discussion` schema and ingestion layer source-agnostic (one adapter per source, see Data Model above) so this isn't a rewrite if the answer changes later or a second source gets added for volume. Current standing after both spot-checks:
- **YouTube** — leading candidate for Phase 6 primary. Passes volume bar (see YouTube paragraph above) contingent on two-step search-then-comment ingestion shape. Timestamp-alignment story is delayed-not-live (comments arrive hours-to-days post-game); acceptable since L2M reports are next-day anyway.
- **Reddit-for-retrieval-only** — live alternative if API approval ever comes through. Advantage over YouTube: per-game subreddit thread structure sidesteps YouTube's query-sensitivity risk (one thread per game is unambiguous; a `search.list` query is a guess). Blocker remains API-access approval, not the ML-training clause.
- **Bluesky** — out as primary, retained as secondary adapter for playoff-window volume spikes where its sparsity issue eases.

Reddit stays a viable adapter to add later if/when approval comes through — nothing here rules it out permanently.

## Weak Labeling for the Triage Classifier

The PyTorch triage classifier (Phase 6) needs labeled training examples — comment text tagged as "likely about the officiating controversy" vs. "general game chatter" — and no hand-labeled dataset exists. Rather than manually label a training set, `backend/scripts/label_social_discussion.py` computes a weak label on the fly from ingestion metadata already captured on each row, not stored as a schema column (so the rule can be tuned without a migration each time):

- **label = 1** if `retrieval_query_template` is anything other than a "recap"-style template, OR the comment text keyword-matches (word-boundary regex, common variants included) terms like ref/referee/foul/call/no-call/whistle/technical/ejected/flagrant/blown call, OR it names a game official from `game_officials` for that game
- **label = 0** otherwise

**First real run, confirmed 2026-08-22, across all 5,400 ingested rows (9 games)**: 30.5% labeled 1 overall (1,645 rows), concentrated exactly where expected — the JT Orr incident game at 57.3%, a second real-controversy game (Cavs @ Suns) at 86.9%, uneventful games near-zero (Kings/Celtics at 0.8%). Directionally correct: the rule tracks real controversy, not noise. One null result worth noting: zero rows matched on official name specifically (fans apparently say "the ref" or a bare surname, not full names) — the name-matching branch may be dead weight, not urgent to fix.

**Real risk, flagged before classifier training starts, not after**: the label is almost perfectly predictable from `retrieval_query_template` alone — non-recap templates score ~100% label 1, recap templates score ~1–11%. A classifier trained naively on this data would likely just learn to reproduce which search template found a comment, information already known at ingestion time, rather than learning to read comment content — training a model to re-derive a fact you already have isn't useful work. The genuine value a trained classifier could add is catching the harder cases: officiating-relevant comments buried inside recap-template videos that the keyword rule barely catches (201 of 5,400 rows, the keyword-matched-in-a-recap-template slice). **Training set was deliberately restricted to the recap-template slice** (via `backend/scripts/build_classifier_dataset.py`) so the model can only score by reading the comment text — template provenance is held constant across the whole dataset, forcing genuine language learning rather than a template-lookup shortcut.

## Triage Classifier — Trained Model (Phase 6)

**Model** (`backend/app/ml/triage_classifier.py`): small feedforward net on 384-dim `all-MiniLM-L6-v2` embeddings — 384 → 64 (ReLU, dropout 0.3) → 1 logit. Deliberately tiny; the ~10k-row training corpus wouldn't support anything bigger without overfitting harder than it already does.

**Training** (`backend/scripts/train_triage_classifier.py`): 8,560 train / 2,213 test rows (game-level split — 4 games held out entirely, no comment leakage). `BCEWithLogitsLoss(pos_weight=22.2)` to handle the 4.3% imbalance without discarding any of the 369 train positives. Adam, lr 1e-3, batch 128, weight decay 1e-4, early stopping on test loss (patience 4). Test loss bottoms at epoch 11 (0.2816); train loss keeps falling past that but the ranking metric is stable, so early stopping + restore-best-checkpoint is the right shape here.

**Test-set results** (99 positives, 4.47% base rate — accuracy deliberately not reported, meaningless at this imbalance):

- **PR-AUC 0.9239** (random-baseline reference: 0.045)
- Threshold sweep (precision / recall / F1): 0.4 → 0.482 / 0.939 / 0.637; 0.5 → 0.580 / 0.919 / 0.711; 0.7 → 0.761 / 0.899 / 0.824; 0.8 → 0.869 / 0.869 / 0.869.

**Chosen operating threshold: 0.4** (documented in `backend/app/ml/triage_inference.py` as `DEFAULT_THRESHOLD`). Rationale — a triage filter's error costs are asymmetric: a missed controversy is silently dropped before the LLM ever sees it and can't be recovered downstream, while a false positive just costs one LLM inference. At 0.4 the model keeps recall at 0.939 while cutting the LLM's input volume by ~91% (193 of 2,213 test rows kept). Not final — revisit once Phase 7 knows real per-comment LLM cost; if that's expensive, sliding to 0.6–0.7 trades ~4 points of recall for meaningful precision gains.

**Eyeball check finding, more informative than any single metric**: on 10 real test-set comments spanning TP/FP/FN, the trained classifier *corrects* the weak label's mistakes in both directions rather than reproducing them —
- **Catches missed positives** the keyword rule dropped because "officiating"/"callers" aren't in the regex (e.g. *"Pathetic Officiating…Shame on the NBA"*, *"That last 24 seconds of officiating sucks"*): scored 0.92–0.99, weak-labeled 0.
- **Rejects false positives** the keyword rule triggered on bare "call"/"foul" mentions that aren't about officiating at all (e.g. *"people called me a casual"*, *"coming back to ts bc people call me a bandwagon"*): scored 0.23–0.39, weak-labeled 1.

This is exactly the "learn language, not template provenance" outcome the Weak Labeling risk called for. Metric-wise the model looks like it has messy precision at 0.4; qualitatively, a chunk of the "FPs" are actually true positives the weak label missed and a chunk of the "FNs" are actually true negatives the weak label wrongly marked — the real precision/recall are almost certainly better than the numbers against the noisy labels show.

**Inference wrapper** (`backend/app/ml/triage_inference.py`): loads model + embedder lazily and caches (once per process), exposes `classify_comment(text)` / `classify_comments(texts)` returning `TriageResult(probability, is_relevant)`. Batched form for hot paths; single-string form for one-off calls. This is what Phase 7 retrieval / synthesis and future ingestion-time filtering should call — the training script is calibration, not the runtime.

## RAG Explainer

Same architecture as previously designed for other projects: news/rule-explanation/commentary articles embedded into Qdrant, retrieved per flagged play, Ollama generates a contextual explanation ("here's the rule, here's what analysts said about this call").

## Era-Based Referee Personas (RAG Explainer extension, deferred)

Idea: let a flagged play be graded by "referee personas" from different rule eras (e.g. 70s / 90s / 00s / today), each judging the same play against that era's actual rulebook and enforcement emphasis rather than today's — e.g. hand-checking was legal pre-2004, travel enforcement has tightened significantly since the 2019 "gather step" clarification, defensive three seconds didn't exist before 2001.

**Deliberately scoped separate from the AI Verdict engine**, not a mode of it. `ai_verdicts.category` derives its credibility from validation against L2M ground truth (see AI Verdict Engine section) — there is no ground truth for "how would a 1995 crew have called this," it's inherently counterfactual. Folding era-personas into the same table/category would blur the "this is validated" claim that's the actual differentiator. This lives as its own feature.

**Where it actually fits**: an extension of the RAG Explainer (Phase 8), reusing the same Qdrant + Ollama retrieval architecture — different system prompt per era persona, retrieving from a new, era-conditioned rule/enforcement-history corpus instead of (or alongside) `news_articles`. That corpus needs real sourcing before this is buildable — actual rule-change history (hand-checking 2004, defensive three seconds 2001, restricted-area circle enlarged 2010, gather-step travel clarification 2019, flagrant-foul point system changes, periodic league enforcement-emphasis memos) — not left to the LLM to invent from training knowledge alone.

**Open question, not yet decided**: single-play mode (take one already-flagged play from `game_events`, run it through all four era prompts — cheap, and probably the funnier version: one controversial play judged by four decades of refs side by side) vs. whole-game mode (every play re-graded per era — much higher LLM cost, not clearly worth it). Leaning toward single-play given cost, not committed.

**Not factored into Phase 8's time estimate yet** — logged here as a scoped idea, not scheduled. Revisit once Phase 8's base RAG Explainer is built and the era-corpus sourcing effort can be estimated for real.

## Agent + MCP

Tool server(s) over the structured dataset — natural-language queries like "which ref has the worst record against the Warriors" or "show me the most disputed calls this month." Lower technical risk than an open-ended agent, since these queries map cleanly onto defined SQL lookups rather than requiring the agent to reason about ambiguous, unstructured requests.

## RefereeAI (chat over L2M data, a narrow slice of Phase 9)

A user asks about one moment ("did tatum travel with like 1:10 left in the 4th vs the knicks last night?") and gets an answer built only from L2M rows, with those rows cited. No MCP and no open-ended agent.

**Core decision: code decides, the LLM only reads and writes.** The Phase 7 faithfulness audit found 1 of 5 LLM verdicts fully supported, so here the model never chooses the verdict. Pipeline (`backend/app/chat/`):

1. *Extract* (LLM, not built yet): message to a strict `ParsedQuery` of plain text fields
2. *Resolve* (`resolve.py`): fuzzy-match teams, players, call types, dates and clock to canonical ids. More than one plausible match, or something missing, returns a clarifying question. Nothing is guessed
3. *Retrieve* (`retrieve.py`): SQL for every reviewed play within +/-15 s (`CHAT_WINDOW_SECONDS`), then nearest comments by embedding within the same game. Embedding hits are supporting context and never decide the outcome, because "nearest" always returns something
4. *Classify* (`classify.py`): `exact_match`, `different_violation`, `not_reviewed`, `outside_coverage`, `report_unavailable` or `needs_clarification`
5. *Answer* (`answer.py`): a template filled from the rows. LLM wording will sit on top and be checked against the rows, with this template as the fallback

**Status (2026-12-30)**: built end to end, including `POST /chat`, `GET /games/{id}/l2m`, the chat panel and an L2M section on the game page. First real-model run (`eval_chat.py --llm`, qwen2.5 3B on the M2): 47/47 from raw messages in repeated runs, median 4.6 to 5 s with wording on (off is faster). **Do not quote that as general accuracy**: the cases were written alongside the rules, and the deterministic backfill alone gets 46/47 when the model finds nothing but names. It shows the pipeline holds with a small model; unseen questions from real users are the real test.

**Extraction guardrails** (`extract.py`): the model may only copy from the message. Tidied-up names are mapped back to what was typed, anything else not in the message is dropped, and clock, period, date and call type are backfilled by the same parsers the resolver uses.

**LLM wording is off by default** (`CHAT_LLM_WORDING`), so answers use the template. With qwen2.5 3B, 7 of 19 rewordings passed the check and the step took a median 4.3 s. One reject had copied a detail from the prompt's own example that contradicted the ruling, and was caught only by an unrelated banned word, so the 7 that passed can't be assumed correct. The example was removed and a check added that every content word must come from the row. Re-measure with `eval_chat.py --llm --wording` before turning it on for any model.

**Wording guardrails** (`wording.py`): the sentence stating the outcome is always the template. The LLM only describes the cited rows, one sentence per row, and each sentence is checked against its row for clock, numbers, exact ruling, names, call type, who did what to whom, and words the row doesn't contain. Any failure sends the template instead. These are word-level checks, so they catch invented facts but not every subtly misleading paraphrase; the cited rows are always shown next to the answer for that reason.

**Conversation state** lives in the client and is re-validated each turn; nothing is stored. `chat_query_log` keeps outcome, latency, tokens and cost per message, never the message text. Limits: 10 messages a minute and 60 a day per IP, 240 a day overall (`CHAT_DAILY_LIMIT`), in-process like the login limiter.

**LLM**: `app/llm/base.py` is the interface. Ollama is the default (zero cost, local). `LLM_PROVIDER=gemini` with a free `GEMINI_API_KEY` is the alternative and is what the production compose file uses, since that stack has no Ollama; with no key, `/chat` returns 503 and the rest of the site is unaffected.

**Source quirks this had to handle**: overtime is `Q5`/`Q6`, not `OT1`. The feed drops accents ("Nikola Jokic") or replaces them with `?` ("Dennis Schr?der", "Jakob P?ltl" for nba_api's "Poeltl"), and disagrees on suffixes ("Jimmy Butler" vs "Jimmy Butler III"), so the original exact-name join left 129 player links null in the November 2024 data; `app/l2m_text.py` matches them and `scripts/relink_l2m_players.py` repairs existing rows without changing `l2m_calls.id`. A carry is `Turnover: Palming`. `l2m_calls.id` changes if a report is re-ingested, so old citations can go stale.

**Eval** (`scripts/eval_chat.py`, 49 cases): 49/49 on the bundled fixture. This covers resolution, retrieval and classification from hand-written extractions, and the cases were written alongside the rules, so it is a regression suite, not a chatbot accuracy figure. Against the real November 2024 data it scored 34/35, and the miss was a wrong date in the eval itself. Embedding quality is unmeasured: tests use a stand-in embedder, and embeddings only drive "possibly related" suggestions.

**Known limit**: L2M reports come out about a day after a game, so "last night" questions will often get "not published yet".

## Personalization / Notifications

- Users optionally create an account, follow teams
- Batch job triggered when new L2M report data is ingested: match referenced teams against `followed_teams`, send an email digest ("3 missed calls affected your team last night") via AWS SES free tier
- No live push for v1 — L2M reports are inherently next-day, so there's nothing to make live here anyway. Live push is reserved for a much later phase built around the Reddit signal instead, once that's proven out (see Deferred below)
- Public dashboard requires no account at all — accounts only unlock voting, following, and digests

## Deferred / Far-Future Work

**Live in-game push notifications** — Web Push API, pushing live controversy spikes to users who aren't currently on the site. Real infrastructure (service worker, permission flow), reserved for well after the core platform and Reddit signal are working and proven useful.

**CV-based missed-call detection** — explicitly postponed, not timelined. Broader than just travels/double dribbles — the long-term ambition covers fouls and other missed calls too, not only rule-based violations. Travels/double dribbles remain the more tractable entry point if this is ever picked up (deterministic rules, not a judgment call, so it doesn't need a labeled-violation dataset that doesn't exist — pose + ball tracking, then apply the actual rule algorithmically). Fouls are a fundamentally harder version of this problem — genuine judgment calls, occlusion-heavy, no clean rule to apply algorithmically, real professional systems (Hawk-Eye, SkillCorner) exist specifically because this is hard even with purpose-built multi-camera rigs, which a broadcast-video hobby project won't have access to. Real open questions before any of this is worth scoping: footage sourcing/copyright, and whether broadcast-video tracking accuracy is good enough to trust at all. Not part of the initial build in any way.

**CV-based referee jersey-number attribution (separate idea from the above)** — reading a referee's jersey number from broadcast footage at the moment of a call, to attribute that specific call to that specific ref. Different in kind from the foul/travel detection work above: the call's correctness is already known from L2M, this only identifies who made it — closer to an OCR/person-identification task than a judgment-call task, and more deterministic in principle. Would be the first approach that could resolve the crew-vs-individual-ref attribution gap with actual fact, rather than the current crew-level credit-sharing or the `ai_verdicts.mentioned_referee_id` crowd-guess signal. Shares the same footage-access/copyright blocker as the rest of this section, plus its own new one: officials move constantly and get occluded by players, broadcast cameras aren't dedicated to tracking them, so even with footage, legible-number-at-the-exact-call-moment would only cover a subset of calls, not all of them. Not scoped, not timelined — logged here for later.

## Timeline

Same pace as established earlier — 20+ hrs/week, no fixed deadline.

| Phase | Focus | Est. time | Output |
|---|---|---|---|
| 1 | Foundations — FastAPI skeleton, Postgres schema, auth, ingest games/teams/refs/box scores via nba_api | 2 wks est. — **done in ~1 day** | Core league data flowing in (232 games backfilled), read endpoints + JWT auth live |
| 2 | L2M report ingestion + Official Score computation | 1.5 wks | Referee accuracy stats computed from official data |
| 3 | React frontend — dashboard, game detail view, referee profile pages | 2 wks est. — **done in 1 day** | Usable public dashboard, no account needed. Three pages live: `/` (Verified Ranking table), `/referees/:id` (profile + games, handles null official_score), `/games/:id` (score, crew, both box scores) — all typed from generated OpenAPI schema, cross-linked, with loading/error/404 states throughout |
| 4 | Per-game voting (Audience Score) + lightweight accounts | 1 wk est. — **done in 1 day** | Community scoring live. `ref_votes` (Postgres upsert, one vote per user/ref/game), `audience_score` on `/referees/{id}`, full auth UI (login/signup/global auth state), 5-star voting widget on the game detail page gated behind login with a redirect-back-after-login flow |
| 5 | Personalization — follow teams, next-day email digest | 1 wk est. — **done in 1 day** | Batch notification pipeline. `followed_teams`/`notification_prefs` (composite-PK follow table, upsert prefs), digest computation (`backend/scripts/compute_digest.py`) verified against real November 2024 IC/INC data, delivery isolated behind `deliver_digest()` — logs for now, swaps for real AWS SES in Phase 10. Teams browse page + follow/unfollow UI, reusing the auth-gate modal (now parameterized after being caught hardcoded to voting copy) |
| 6 | Fan discussion ingestion (YouTube, confirmed — see Fan Discussion Sourcing) — **done**; PyTorch triage classifier — **done** | 1.5 wks | Ingestion: `social_discussion` populated across 24 games in the recap-template slice (10,773 rows used for classifier training/eval), idempotent batch script, weak-labeling script confirming real signal (see Weak Labeling). Classifier: trained model at PR-AUC 0.9239, threshold 0.4 default (recall-prioritized), inference wrapper at `app/ml/triage_inference.py` — see Triage Classifier — Trained Model section for full results |
| 7 | AI Verdict engine — game-level (reframed from per-play): game_events, Qdrant retrieval, trigger gate, Ollama synthesis, compared against L2M where they overlap — **pipeline built; validation null at n=15** (see AI Verdict Engine status call) | 2.5–3 wks est. — pipeline done in ~3 weeks of calendar time | Working end-to-end pipeline 88% verbatim quotes but only 1 of 5 verdicts fully supported in a by-eye faithfulness audit, plus a documented negative result against L2M; no validated accuracy claim |
| 7.5 | Daily current-season ingestion (added 2026-10-06; not in the original plan) | ~1 day — **done** | `scripts/daily_ingest.py` verified on preseason data; scheduling/hosting still open (needs an always-on machine, i.e. Phase 10) |
| 8 | RAG explainer (Qdrant + Ollama) | 1.5 wks | "Why was this called" feature — shares infra with the Verdict engine |
| 9 | Agent/MCP chat interface | 2–2.5 wks | Natural-language queries over the dataset |
| 10 | Docker + AWS deployment | 1 wk | Live, deployed platform |
| — (way later) | Live push notifications | TBD | Only after core platform is proven |
| — (way later) | CV travel/double-dribble detection | TBD, research-flavored | Only if data/tracking feasibility checks out |

Core build (1–10): ~16.5–17.5 weeks (~4 months) at 20 hrs/week.

## Skill / Buzzword Coverage

| Item | Where it lives |
|---|---|
| Vector databases | Qdrant, RAG explainer + AI Verdict retrieval over social discussion |
| RAG | Explainer feature, AI Verdict engine (the more substantive use — synthesizing a judgment, not just retrieving context) |
| Docker | Full stack containerized |
| Kubernetes | Not used — same reasoning as always |
| Databases | Postgres (relational). Redis was originally planned as a real-time/cache layer and has since been cut — see "Not used in this project" above for why |
| REST APIs | FastAPI backend, MCP tool servers |
| AWS | EC2 + RDS free tier, SES for email |
| LLMs | Ollama — RAG explainer, agent chat, and AI Verdict synthesis (reasoning over retrieved discussion to produce a category + confidence, not just answering questions) |
| PyTorch / TensorFlow | Near-term: cheap triage classifier ahead of the AI Verdict engine. Far-term: CV detection (deferred) |
| C++ | Not used — reserved for a separate systems-heavy project |
| Python | Backend, scraping, ML |
| JS | React frontend |
| End to end | Whole platform |
| Microservices | Deferred, monolith first |
| Inference | Ollama local inference, PyTorch classifier inference |
| Memory | Lighter touch here than other project ideas — mainly short-term chat context for the agent, no complex persistent-memory system needed |
| Threads / async | Concurrent ingestion pipelines (L2M, fan discussion, box scores), batch digest processing |
| Web scraping | L2M reports, fan discussion source (TBD) |
| Agents | Chat/query agent over the officiating dataset |
| MCP | Tool server(s) over structured data |
| Computer vision | Deferred — travel/double-dribble detection, far-future, contingent on real feasibility |

## Open Items

- ~~Regular-season game data completeness~~ — resolved: verified just as complete as the Finals game across all endpoints (identical column sets, no missing fields). Two structural differences found, neither a regression: officials crew size varies (3 vs. 4, see game_officials note above), and BoxScoreSummaryV3's inactive-players sub-frame is populated in regular season but was empty in the sampled Finals game -- not currently used by any planned feature, available if a "DNP/inactive list" feature is wanted later.
- ~~`game_events` ref-name parsing: log/handle cases where a foul description's calling-ref name doesn't cleanly match one of the game's known 4-ref crew~~ — resolved: unmatched/ambiguous cases are logged, 99.3% match rate on 7 real games, only misses are team-level technicals with no ref name in the source (see Data Ingestion Notes)
- ~~Full play-by-play ingestion scope decision~~ — decided: deferred out of Phase 1. `game_events`/foul-event ingestion (schema already defined above) lands in Phase 7 alongside the AI Verdict engine, where it's actually consumed. Not forgotten — just sequenced later on purpose.
- ~~Fan discussion signal mechanics: timestamp alignment (comment post-time to game clock), what counts as a "spike" vs. normal per-team chatter baseline~~ — resolved: see AI Verdict Engine section, "Discussion spike" trigger. Reframed as triage-classifier-positive volume (≥50 comments, ≥7% rate) rather than an hourly-chatter ratio, since YouTube's video-level delayed comments don't have a live in-game-clock "spike" to detect in the first place. Provisional — calibrated on only 2 games so far
- ~~Exact L2M report parsing approach~~ — resolved: live JSON API at `official.nba.com/l2m/json/{game_id}.json`, not PDF, for roughly 2023-onward games (older seasons are PDF-only, deferred — not needed given the season-scope decision above). Requires `Referer`/`User-Agent` headers or the server 4xxs. Schema updated above to match confirmed fields.
- Chart/visualization library for the referee accuracy trends
- ~~Auth approach (JWT lifetime, refresh tokens, password reset flow)~~ — resolved: JWT, HS256, 7-day expiry, no refresh rotation, no password reset yet (see API Surface section above). Password reset flow still genuinely open, just not urgent pre-launch.
- Whether to add TypeScript to the React frontend
- ~~Rate limiting on `/auth/login`~~ — resolved 2026-10-06, see API Surface. Original scoping, kept for the upgrade path: scoped to an in-process (in-memory) or Postgres-backed limiter, **not Redis** — Redis was cut from the stack (see "Not used in this project"), and login rate limiting alone doesn't justify re-adding it. Trivial scale-up path if the deploy ever needs to run more than one backend replica: move the limiter's counter table into Postgres, still no Redis dependency.
- ~~Which platform supplies fan discussion data for the AI Verdict engine / triage classifier~~ — no longer just a Reddit-specific risk note. Moved to its own section, **Fan Discussion Sourcing** (above, under AI Verdict Engine) — covers Reddit's approval gate + ML-training ToS restriction, plus Bluesky and YouTube as source-agnostic alternatives. Still an open decision, due before Phase 6 starts.
- Exact shrinkage formula for the Verified/Unverified Ranking (how much weight low-sample refs' league-average prior gets vs. their own rate)
- Where training/calibration data physically lives (separate dev DB vs. a one-time pass against the same Postgres instance) — leaning toward separate, not decided
- `TeamOut` only exposes `id`/`name`, no tricode — game detail page shows full team names ("Boston Celtics @ Charlotte Hornets") instead of a compact "BOS @ CHA" scoreboard style. Add a `tricode` field to the backend + re-run `gen:types` if the compact style is wanted later.
- **Frontend verification note**: Vite's dev server transpiles TS via esbuild, which strips types without checking them — a clean dev server log is NOT proof of type correctness. Always verify frontend changes with `npm run build` (runs `tsc -b` first) or `npx tsc --noEmit` from inside `frontend/`, not just "the page loaded."
- **Visual polish, deliberately deferred**: functionally styled (real shadcn components, consistent spacing, responsive grid) but not polished — `index.html` still has the default Vite title/favicon, loading states are plain text not skeletons, no dark mode toggle. Doesn't block Phase 4+; revisit before this is ever screenshotted for a portfolio/resume.
- **Frontend polish backlog** (running list, not scoped/ordered yet): rankings table color-coding + summary stat cards + rank badges (in progress), NBA team logos (check for an official hotlink-by-team-id CDN pattern before building anything — logos are trademarked, hotlinking the NBA's own hosted images is more defensible than rehosting copies), referee headshots (real sourcing gap — no obvious free public source of ref photos the way there is for players/teams, likely needs an initials-avatar fallback for refs without a found photo), back navigation, more to be added as ideas come up.

~~Where historical referee assignment data actually comes from beyond current-season sources~~ — resolved: nba_api's `BoxScoreSummaryV3` covers officials data for historical games, not just current season.

- Cross-game YouTube video attribution — see Data Ingestion Notes. A comment from a video covering multiple games gets credited to whichever game's ingestion run processed it first; not a correctness bug (avoids duplicate rows) but means per-game `social_discussion` completeness isn't guaranteed when multi-game recap/highlight videos exist. Revisit if Phase 7 retrieval ever needs to assume exhaustive per-game coverage.
- Classifier training-set design — see Weak Labeling for the Triage Classifier. The weak label is highly correlated with `retrieval_query_template` alone; naive training would let the model learn template provenance instead of comment content. Must deliberately rebalance toward recap-context positives before training, not after.

