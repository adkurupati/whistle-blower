import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String, unique=True, nullable=False, index=True)
    hashed_password: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Team(Base):
    __tablename__ = "teams"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String, nullable=False)


class Player(Base):
    __tablename__ = "players"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String, nullable=False)


class Referee(Base):
    __tablename__ = "referees"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String, nullable=False)


class Game(Base):
    __tablename__ = "games"

    # VARCHAR to preserve zero-padding and the season-type prefix (e.g. "0042500405")
    id: Mapped[str] = mapped_column(String, primary_key=True)
    date: Mapped[datetime.date] = mapped_column(Date, nullable=False)
    home_team_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("teams.id"), nullable=False
    )
    away_team_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("teams.id"), nullable=False
    )
    season: Mapped[str] = mapped_column(String, nullable=False)
    home_score: Mapped[int | None] = mapped_column(Integer)
    away_score: Mapped[int | None] = mapped_column(Integer)


class GameOfficial(Base):
    __tablename__ = "game_officials"

    # No role column: BoxScoreSummaryV3.officials[].assignment is empty in
    # every response we've seen, so crew-chief/referee/umpire isn't reliably
    # derivable from this data source. Crew size varies (3 in regular season,
    # 4 in Finals when an alternate is listed) — no CHECK constraint on count.
    game_id: Mapped[str] = mapped_column(
        String, ForeignKey("games.id"), primary_key=True
    )
    referee_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("referees.id"), primary_key=True
    )


class PlayerGameStats(Base):
    __tablename__ = "player_game_stats"

    game_id: Mapped[str] = mapped_column(
        String, ForeignKey("games.id"), primary_key=True
    )
    player_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("players.id"), primary_key=True
    )
    team_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("teams.id"), nullable=False
    )

    minutes: Mapped[str | None] = mapped_column(String)
    points: Mapped[int | None] = mapped_column(Integer)
    rebounds_offensive: Mapped[int | None] = mapped_column(Integer)
    rebounds_defensive: Mapped[int | None] = mapped_column(Integer)
    rebounds_total: Mapped[int | None] = mapped_column(Integer)
    assists: Mapped[int | None] = mapped_column(Integer)
    steals: Mapped[int | None] = mapped_column(Integer)
    blocks: Mapped[int | None] = mapped_column(Integer)
    turnovers: Mapped[int | None] = mapped_column(Integer)

    # Committed (BoxScoreTraditionalV3.foulsPersonal) and drawn
    # (BoxScoreMiscV3.foulsDrawn) — two separate endpoints, joined on
    # (gameId, personId) at ingest time.
    fouls_personal: Mapped[int | None] = mapped_column(Integer)
    fouls_drawn: Mapped[int | None] = mapped_column(Integer)

    field_goals_made: Mapped[int | None] = mapped_column(Integer)
    field_goals_attempted: Mapped[int | None] = mapped_column(Integer)
    three_pointers_made: Mapped[int | None] = mapped_column(Integer)
    three_pointers_attempted: Mapped[int | None] = mapped_column(Integer)
    free_throws_made: Mapped[int | None] = mapped_column(Integer)
    free_throws_attempted: Mapped[int | None] = mapped_column(Integer)
    plus_minus: Mapped[int | None] = mapped_column(Integer)


class L2MReport(Base):
    __tablename__ = "l2m_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    game_id: Mapped[str] = mapped_column(
        String, ForeignKey("games.id"), nullable=False, unique=True
    )
    home_score: Mapped[int | None] = mapped_column(Integer)
    away_score: Mapped[int | None] = mapped_column(Integer)
    # The L2M endpoint doesn't expose a real publish timestamp; we set this
    # to the fetch time at ingest and treat it as "known-published by this time."
    published_at: Mapped[datetime.datetime | None] = mapped_column(DateTime(timezone=True))


class L2MCall(Base):
    __tablename__ = "l2m_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    l2m_report_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("l2m_reports.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    period: Mapped[str] = mapped_column(String, nullable=False)      # "Q4"; overtime is "Q5", "Q6", ...
    pc_time: Mapped[str] = mapped_column(String, nullable=False)     # "02:00.0" or "01:35"
    # pc_time as a number, so a clock window can be a range query. Null only
    # if the source ever sends a clock we can't parse.
    seconds_remaining: Mapped[float | None] = mapped_column(Float)
    call_type: Mapped[str] = mapped_column(String, nullable=False)   # "Foul: Personal"
    call_rating: Mapped[str | None] = mapped_column(String)          # CC / CNC / IC / INC / null

    # Raw strings preserved even when name→id resolution fails (DP can be a team name).
    committing_player_name: Mapped[str] = mapped_column(String, nullable=False)
    disadvantaged_player_name: Mapped[str] = mapped_column(String, nullable=False)
    committing_player_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("players.id")
    )
    disadvantaged_player_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("players.id")
    )

    pos_team_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("teams.id"), nullable=False
    )
    team_id_in_favor: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("teams.id")
    )

    nba_comment: Mapped[str] = mapped_column(Text, nullable=False)
    video_link_id: Mapped[str | None] = mapped_column(String)


class L2MCheck(Base):
    """Last time we asked the NBA for a game's L2M report, and what came back.
    Without this, "no l2m_reports row" can't be told apart from "never asked",
    and RefereeAI would have to guess which one it is."""

    __tablename__ = "l2m_checks"
    __table_args__ = (
        CheckConstraint(
            "outcome IN ('report', 'no_report')", name="ck_l2m_checks_outcome"
        ),
    )

    game_id: Mapped[str] = mapped_column(
        String, ForeignKey("games.id"), primary_key=True
    )
    last_checked_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    outcome: Mapped[str] = mapped_column(String, nullable=False)


class L2MCallEmbedding(Base):
    """Derived data, rebuilt by scripts/embed_l2m_calls.py. Separate from
    l2m_calls so the raw table stays raw; the cascade means re-ingesting a
    report drops its stale vectors. No ANN index: every search is filtered to
    one game (~17 rows), where a scan is exact and instant."""

    __tablename__ = "l2m_call_embeddings"

    l2m_call_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("l2m_calls.id", ondelete="CASCADE"), primary_key=True
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(384), nullable=False)
    model_name: Mapped[str] = mapped_column(String, nullable=False)


class ChatQueryLog(Base):
    """One row per RefereeAI message: speed, cost and outcome. The message
    itself is deliberately not stored; /chat is open to anonymous users."""

    __tablename__ = "chat_query_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
    outcome: Mapped[str] = mapped_column(String, nullable=False)   # or "llm_error"
    reason: Mapped[str | None] = mapped_column(String)
    provider: Mapped[str] = mapped_column(String, nullable=False)
    model: Mapped[str] = mapped_column(String, nullable=False)
    # template / llm / rejected / failed; see app/chat/service.py Usage.
    wording: Mapped[str] = mapped_column(String, nullable=False)
    wording_problem: Mapped[str | None] = mapped_column(String)
    extract_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    answer_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    word_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    total_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False)


class RefVote(Base):
    __tablename__ = "ref_votes"
    __table_args__ = (
        UniqueConstraint("user_id", "referee_id", "game_id", name="uq_ref_votes_user_ref_game"),
        CheckConstraint("rating_value BETWEEN 1 AND 5", name="ck_ref_votes_rating_range"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=False
    )
    referee_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("referees.id"), nullable=False
    )
    game_id: Mapped[str] = mapped_column(
        String, ForeignKey("games.id"), nullable=False
    )
    rating_value: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class FollowedTeam(Base):
    __tablename__ = "followed_teams"

    # Composite PK — user_id + team_id — is itself the uniqueness guarantee
    # the spec asked for, so no separate id column or extra unique index.
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), primary_key=True
    )
    team_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("teams.id"), primary_key=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class NotificationPref(Base):
    __tablename__ = "notification_prefs"

    # One row per user, so user_id IS the primary key.
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), primary_key=True
    )
    digest_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="true"
    )
    # Set manually on PATCH — Postgres has no cross-tool server_onupdate,
    # and pg_insert's ON CONFLICT DO UPDATE won't fire SQLAlchemy's onupdate.
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class GameEvent(Base):
    __tablename__ = "game_events"
    __table_args__ = (
        # Idempotent re-ingestion: (game_id, action_number) uniquely identifies
        # a PlayByPlayV3 row. ON CONFLICT (game_id, action_number) DO NOTHING
        # is the ingester's dedup mechanism.
        UniqueConstraint("game_id", "action_number", name="uq_game_events_game_action"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    game_id: Mapped[str] = mapped_column(
        String, ForeignKey("games.id"), nullable=False, index=True
    )
    # PlayByPlayV3's within-game ordinal. Combined with game_id, uniquely
    # identifies an event.
    action_number: Mapped[int] = mapped_column(Integer, nullable=False)
    period: Mapped[int] = mapped_column(Integer, nullable=False)
    # ISO-8601 duration string from the API (e.g. "PT08M14.00S"). Stored raw;
    # downstream code that needs seconds-remaining can parse at read time.
    clock: Mapped[str] = mapped_column(String, nullable=False)
    # Raw NBA team/person ids as returned by PlayByPlayV3. No FK on either:
    # person_id can reference a coach (technical fouls) or other non-player
    # personId that won't exist in `players`, and team_id is 0 on neutral
    # events. Stored as-is; downstream joins are responsible for handling
    # misses. called_by_ref_id below IS the FK — it's the ref-attributed
    # value we care about.
    team_id: Mapped[int | None] = mapped_column(BigInteger)
    person_id: Mapped[int | None] = mapped_column(BigInteger)
    action_type: Mapped[str] = mapped_column(String, nullable=False)
    sub_type: Mapped[str | None] = mapped_column(String)
    # Resolved by regex-parsing the ref name out of `description` and
    # disambiguating against the game's own `game_officials` crew. NULL when
    # the parse fails or is ambiguous — those cases are logged, not swallowed
    # (see Open Items / `game_events` ref-name parsing in the spec).
    called_by_ref_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("referees.id")
    )
    description: Mapped[str] = mapped_column(Text, nullable=False)


class SocialDiscussion(Base):
    __tablename__ = "social_discussion"
    __table_args__ = (
        # Idempotent re-ingestion: (source, source_item_id) uniquely identifies
        # a YouTube comment / Bluesky post / Reddit comment across sources.
        # ON CONFLICT (source, source_item_id) DO NOTHING is the ingester's
        # dedup mechanism.
        UniqueConstraint("source", "source_item_id", name="uq_social_discussion_source_item"),
    )

    # Autoincrement PK doubles as the discussion snippet id used to key the
    # per-row embedding stored in Qdrant.
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    game_id: Mapped[str] = mapped_column(
        String, ForeignKey("games.id"), nullable=False, index=True
    )
    # Free-form game-clock notation (e.g. "Q4 2:34") when the ingester can
    # attribute the comment to a specific play; null when the comment is tied
    # to a broader window (recap video / game-day thread) instead.
    approx_game_clock: Mapped[str | None] = mapped_column(String)
    comment_text: Mapped[str] = mapped_column(Text, nullable=False)
    # Platform this row came from: "youtube" / "reddit" / "bluesky".
    source: Mapped[str] = mapped_column(String, nullable=False, index=True)
    # Generic "which subreddit / community / video this came from" — YouTube
    # video id, subreddit name, etc. Nullable because some sources may not
    # have a natural channel concept.
    source_channel: Mapped[str | None] = mapped_column(String)
    # Platform-native id of the comment/post itself (YouTube commentId,
    # Bluesky post uri, Reddit t1_xxxxx). Not in the spec's original field
    # list — added to define the unique constraint above. Ingestion
    # bookkeeping, not downstream feature data.
    source_item_id: Mapped[str] = mapped_column(String, nullable=False)
    # YouTube-specific container of the comment (the video itself, distinct
    # from source_channel which stores the uploading channel's name).
    # Nullable so Bluesky/Reddit adapters can leave it empty.
    video_id: Mapped[str | None] = mapped_column(String)
    # Which rendered search query surfaced this row during ingestion —
    # calibration signal for template performance (some templates surface
    # 55x more relevant videos than others, per the check_youtube_volume
    # spot-check). Nullable so non-search-based adapters can leave it empty.
    retrieval_query_template: Mapped[str | None] = mapped_column(String)
    # The comment's actual post time, per the source platform (YouTube's
    # commentThreads.list `snippet.publishedAt`). Distinct from `created_at`
    # below, which is when OUR ingestion run wrote the row -- that's ingestion
    # bookkeeping, not fan-behavior signal. This field was fetched by the
    # YouTube adapter from day one but silently dropped in persist_comments()
    # instead of being stored -- discovered while scoping discussion-spike
    # calibration for Phase 7, which needs real comment timing and can't get
    # it from `created_at`. Nullable: rows ingested before this fix, and any
    # future adapter that genuinely has no post-time concept, leave it null.
    published_at: Mapped[datetime.datetime | None] = mapped_column(DateTime(timezone=True))
    # The retrieval window this row was ingested for. Both nullable because
    # not every adapter has a meaningful window (e.g. postgame recap videos
    # aren't bound to a specific game-time slice).
    window_start: Mapped[datetime.datetime | None] = mapped_column(DateTime(timezone=True))
    window_end: Mapped[datetime.datetime | None] = mapped_column(DateTime(timezone=True))
    # Raw counts (upvotes/likes/hearts) as returned by the source. Per-source
    # normalization, if needed, happens at read time — kept raw in storage.
    engagement_score: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


# Postgres enum for the game-level verdict category. Named enum so the DB
# constrains writes; downstream code treats it as a plain string. If more
# labels are ever added, do it via a migration (ALTER TYPE ... ADD VALUE)
# rather than widening the Python type.
VerdictCategoryEnum = Enum(
    "no_concern",
    "contested",
    "officiating_controversy",
    name="verdict_category",
)


class AiVerdict(Base):
    """Game-level AI Verdict. Reframed from per-play after the 2026-10-06
    rescue experiment showed play-specific discussion mostly doesn't exist in
    the YouTube corpus (recall ceiling 0-40% per category, strict precision@5
    ~3% across every retrieval strategy). The verdict synthesizes over the
    game's triage-positive comments and is validated against per-game L2M
    IC/INC aggregates, computed at read time from l2m_calls — not stored.

    `referee_id` and `l2m_call_id` from the original per-play design are
    gone. Per-ref attribution still lives in the fan-inference-only
    `mentioned_referee_ids` array below, labeled as inference, not fact,
    per the spec's existing rule for that signal.
    """

    __tablename__ = "ai_verdicts"
    __table_args__ = (
        # One verdict per (game, model, prompt_version) — lets different
        # prompt revisions coexist for A/B comparison without clobbering,
        # and makes re-runs with the same prompt idempotent.
        UniqueConstraint(
            "game_id", "model_name", "prompt_version",
            name="uq_ai_verdicts_game_model_prompt",
        ),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_ai_verdicts_confidence_range",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    game_id: Mapped[str] = mapped_column(
        String, ForeignKey("games.id"), nullable=False, index=True
    )
    category: Mapped[str] = mapped_column(VerdictCategoryEnum, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    justification_text: Mapped[str] = mapped_column(Text, nullable=False)

    # social_discussion.id values the justification actually cites — the
    # frontend can hydrate these back into comment text at read time, and
    # audits can check the model wasn't hallucinating evidence.
    evidence_comment_ids: Mapped[list[int]] = mapped_column(
        ARRAY(Integer), nullable=False, server_default="{}"
    )

    # Snapshot of the trigger-gate counts at verdict time. Lets us tell
    # later whether a verdict was synthesized over 50 comments or 500
    # without re-running the trigger on a corpus that has since grown.
    n_comments_considered: Mapped[int] = mapped_column(Integer, nullable=False)
    n_triage_positive: Mapped[int] = mapped_column(Integer, nullable=False)
    positive_rate: Mapped[float] = mapped_column(Float, nullable=False)

    # Fan inference only — a comment named this ref. NEVER ground-truth
    # attribution, per the spec's rule for mentioned_referee_id. The array
    # form (vs. the spec's current scalar) reflects that a game-level
    # verdict can plausibly name multiple refs; frontend must label this
    # as inferred, kept separate from Official Score.
    mentioned_referee_ids: Mapped[list[int] | None] = mapped_column(
        ARRAY(BigInteger)
    )

    model_name: Mapped[str] = mapped_column(String, nullable=False)
    prompt_version: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
