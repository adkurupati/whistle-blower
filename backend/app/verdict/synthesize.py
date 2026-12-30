"""
Game-level verdict synthesis — pipeline test, not polished prod.

Flow for one game:
  1. select_comments(): pull triage-positive rows from Qdrant payload, join
     to Postgres for the text, rank by a blend of triage_prob + log(engagement),
     cap at MAX_COMMENTS (default 30) with max 3 per video_id, truncate to
     TRUNCATE_CHARS (default 300). Each comment is labeled by its
     social_discussion.id so the model can cite it.
  2. build_context(): team names, final score + margin, crew names. No L2M,
     no game_events, no ground truth of any kind — the verdict must be blind
     to what we validate against.
  3. build_prompt() + Ollama (format=json). One retry if JSON parse fails.
  4. validate_output(): drop evidence_comment_ids not in the fed set,
     verify each quote is a verbatim substring (case/whitespace normalized),
     resolve mentioned referees against the crew list only. Return counts
     of invalid items alongside the cleaned payload.

Idempotent persistence via UNIQUE(game_id, model_name, prompt_version). A
re-run with the same prompt version overwrites by (game, model, prompt).
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from typing import Optional

from qdrant_client.http import models as qm
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.config import settings
from app.llm.ollama_client import OllamaError, generate, parse_json
from app.models import (
    AiVerdict, Game, GameOfficial, Referee, SocialDiscussion, Team,
)
from app.retrieval.qdrant import COLLECTION, get_client


PROMPT_VERSION = "v2"
MAX_COMMENTS = 30
MAX_PER_VIDEO = 3
TRUNCATE_CHARS = 300
# Blend of triage_prob (0-1) and a log-scaled engagement score. Engagement
# is per-game-noisy (median non-zero is 2, max is in the thousands) so log1p
# flattens the long tail; the 0.1 multiplier keeps triage_prob dominant.
ENGAGEMENT_WEIGHT = 0.1


# ---------- data classes ----------

@dataclass(frozen=True)
class ScoredComment:
    id: int
    text: str                 # already truncated to TRUNCATE_CHARS
    full_text: str            # untouched for verbatim-quote checking
    video_id: Optional[str]
    source_channel: Optional[str]
    triage_prob: float
    engagement_score: Optional[int]
    rank_score: float


@dataclass(frozen=True)
class GameContext:
    game_id: str
    home_team: str
    away_team: str
    home_score: Optional[int]
    away_score: Optional[int]
    crew: tuple[str, ...]


@dataclass
class ValidationReport:
    hallucinated_ids: int
    verbatim_quotes: int
    non_verbatim_quotes: int
    invalid_referees: int        # names LLM returned that aren't in the crew
    resolved_referee_ids: list[int]
    kept_evidence: list[dict]    # [{comment_id, quote}, ...] after cleaning


@dataclass
class SynthesisResult:
    game_id: str
    model_name: str
    prompt_version: str
    raw_output: str
    parsed: dict
    retried: bool
    json_valid: bool
    validation: ValidationReport
    n_comments_considered: int   # total triage-positive available in Qdrant
    n_comments_used: int         # how many we actually passed to the LLM
    positive_rate: float
    seconds: float
    comments_used: list[ScoredComment]


# ---------- comment selection ----------

def _fetch_triage_positive_payloads(game_id: str) -> list[dict]:
    """Scroll all is_relevant=True rows for a game and return raw payloads
    (with Qdrant point id injected as `id`)."""
    client = get_client()
    offset = None
    out: list[dict] = []
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            scroll_filter=qm.Filter(must=[
                qm.FieldCondition(key="game_id",
                                  match=qm.MatchValue(value=game_id)),
                qm.FieldCondition(key="is_relevant",
                                  match=qm.MatchValue(value=True)),
            ]),
            with_payload=True,
            with_vectors=False,
            limit=1024,
            offset=offset,
        )
        for p in points:
            payload = dict(p.payload or {})
            payload["id"] = int(p.id)
            out.append(payload)
        if offset is None:
            break
    return out


def _rank_score(triage_prob: float, engagement_score: Optional[int]) -> float:
    eng = math.log1p(engagement_score or 0)
    return float(triage_prob) + ENGAGEMENT_WEIGHT * eng


def select_comments(
    session: Session,
    game_id: str,
    *,
    cap: int = MAX_COMMENTS,
    max_per_video: int = MAX_PER_VIDEO,
    randomize: bool = False,
    seed: Optional[int] = None,
) -> tuple[list[ScoredComment], int]:
    """Return (comments_to_feed, n_triage_positive_total).

    Default behaviour: rank by blended score, enforce the per-video cap, cut
    at `cap`. With randomize=True, shuffle the triage-positive pool first and
    then enforce the per-video cap in that random order — produces a different
    subset for the stability check without changing the hard caps.
    """
    payloads = _fetch_triage_positive_payloads(game_id)
    n_total = len(payloads)
    if not payloads:
        return [], 0

    # Hydrate comment text from Postgres for just these ids.
    ids = [p["id"] for p in payloads]
    text_by_id = dict(session.execute(
        select(SocialDiscussion.id, SocialDiscussion.comment_text)
        .where(SocialDiscussion.id.in_(ids))
    ).all())

    scored: list[ScoredComment] = []
    for p in payloads:
        full = text_by_id.get(p["id"], "")
        if not full:
            continue
        trunc = full if len(full) <= TRUNCATE_CHARS else (
            full[:TRUNCATE_CHARS].rstrip() + "…"
        )
        scored.append(ScoredComment(
            id=p["id"],
            text=trunc,
            full_text=full,
            video_id=p.get("video_id"),
            source_channel=p.get("source_channel"),
            triage_prob=float(p.get("triage_prob", 0.0)),
            engagement_score=p.get("engagement_score"),
            rank_score=_rank_score(float(p.get("triage_prob", 0.0)),
                                   p.get("engagement_score")),
        ))

    if randomize:
        rng = random.Random(seed)
        rng.shuffle(scored)
    else:
        scored.sort(key=lambda c: -c.rank_score)

    picked: list[ScoredComment] = []
    per_video: dict[Optional[str], int] = {}
    for c in scored:
        if per_video.get(c.video_id, 0) >= max_per_video:
            continue
        per_video[c.video_id] = per_video.get(c.video_id, 0) + 1
        picked.append(c)
        if len(picked) >= cap:
            break
    return picked, n_total


# ---------- game context ----------

def build_context(session: Session, game_id: str) -> GameContext:
    game = session.execute(
        select(Game).where(Game.id == game_id)
    ).scalar_one()
    home = session.execute(
        select(Team.name).where(Team.id == game.home_team_id)
    ).scalar_one()
    away = session.execute(
        select(Team.name).where(Team.id == game.away_team_id)
    ).scalar_one()
    crew = tuple(session.execute(
        select(Referee.name)
        .join(GameOfficial, GameOfficial.referee_id == Referee.id)
        .where(GameOfficial.game_id == game_id)
        .order_by(Referee.name)
    ).scalars().all())
    return GameContext(
        game_id=game_id,
        home_team=home,
        away_team=away,
        home_score=game.home_score,
        away_score=game.away_score,
        crew=crew,
    )


# ---------- prompt ----------

_PROMPT_TEMPLATE = """You are judging whether fan discussion of an NBA game shows real officiating controversy. Base your judgment ONLY on the comments below — not on prior knowledge, not on anything else.

GAME
- {away_team} @ {home_team}
- Final score: {away_team} {away_score} — {home_team} {home_score} (margin {margin})
- Referee crew (for reference only, do NOT assume these names appear in the comments): {crew}

CATEGORIES
- "no_concern": little or no real complaint about the officiating in these comments. Mostly box-score chatter, player takes, or jokes unrelated to the whistles.
- "contested": fans disagree about calls, or complaints are mild/scattered/mostly jokes without a shared target. Includes "the refs sucked" venting that doesn't point at a specific incident.
- "officiating_controversy": multiple comments complain specifically about the same incident, player, or referee, OR there is a strongly-felt, concrete complaint named by several commenters. A single named referee or named play with 3+ substantive complaints is enough; it does not need to dominate the whole comment set.

Prefer LOWER confidence when evidence is thin, generic, or small in volume. BUT: when several comments clearly describe the same specific incident (e.g. same player, same play, same referee named), do not shy away from "officiating_controversy" — that is exactly what the label is for. Call it what it is.

COMMENTS ({n_comments} total; the number in brackets is the comment id)
{comments}

Respond with ONE JSON object, no prose outside it, matching exactly:
{{
  "category": "no_concern" | "contested" | "officiating_controversy",
  "confidence": 0.0 to 1.0,
  "justification": "2-4 sentences, cite comments by their ideas (not the id numbers)",
  "evidence": [
    {{"comment_id": <int from the ids above>, "quote": "<short VERBATIM excerpt from that comment>"}}
  ],
  "mentioned_referees": ["<referee name>", ...]
}}

Keep "evidence" to AT MOST 5 entries — pick the most representative ones, not every supporting comment. Each quote should be at most ~140 characters.

Hard rules — follow exactly or the output is invalid:
1. Only use comment_ids that appear above.
2. Each "quote" MUST be a short substring that appears verbatim in that specific comment's text.
3. For "mentioned_referees": include a referee's name ONLY IF that name is written inside at least one of the comments above. Do NOT include a referee just because they are in the crew list. If no comment names any referee, return []. This is strict — adding names from the crew list without comment evidence is a failure.
"""


def build_prompt(ctx: GameContext, comments: list[ScoredComment]) -> str:
    def _fmt_comment(c: ScoredComment) -> str:
        # Replace newlines so the comment stays one logical line in the prompt.
        single_line = c.text.replace("\r", " ").replace("\n", " ")
        return f"[{c.id}] {single_line}"

    margin_val: str
    if ctx.home_score is not None and ctx.away_score is not None:
        margin_val = str(abs(ctx.home_score - ctx.away_score))
    else:
        margin_val = "unknown"

    return _PROMPT_TEMPLATE.format(
        away_team=ctx.away_team,
        home_team=ctx.home_team,
        away_score=ctx.away_score if ctx.away_score is not None else "?",
        home_score=ctx.home_score if ctx.home_score is not None else "?",
        margin=margin_val,
        crew=", ".join(ctx.crew) if ctx.crew else "(unknown)",
        n_comments=len(comments),
        comments="\n".join(_fmt_comment(c) for c in comments),
    )


# ---------- output validation ----------

_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", s.lower()).strip()


def validate_output(
    parsed: dict,
    comments: list[ScoredComment],
    crew_names: tuple[str, ...],
) -> tuple[ValidationReport, list[str]]:
    """Return (report, kept_crew_names). Caller resolves names → ids."""
    by_id = {c.id: c for c in comments}
    crew_by_norm = {_norm(name): name for name in crew_names}

    hallucinated = 0
    verbatim_ok = 0
    non_verbatim = 0
    kept_evidence: list[dict] = []

    raw_evidence = parsed.get("evidence") or []
    if not isinstance(raw_evidence, list):
        raw_evidence = []
    for item in raw_evidence:
        if not isinstance(item, dict):
            continue
        cid = item.get("comment_id")
        quote = item.get("quote", "")
        if not isinstance(cid, int) or cid not in by_id:
            hallucinated += 1
            continue
        if not isinstance(quote, str) or not quote.strip():
            non_verbatim += 1
            continue
        if _norm(quote) in _norm(by_id[cid].full_text):
            verbatim_ok += 1
            kept_evidence.append({"comment_id": cid, "quote": quote})
        else:
            non_verbatim += 1

    invalid_refs = 0
    kept_crew_names: list[str] = []
    seen: set[str] = set()
    for name in (parsed.get("mentioned_referees") or []):
        if not isinstance(name, str):
            invalid_refs += 1
            continue
        canon = crew_by_norm.get(_norm(name))
        if canon is None:
            invalid_refs += 1
        elif canon not in seen:
            seen.add(canon)
            kept_crew_names.append(canon)

    report = ValidationReport(
        hallucinated_ids=hallucinated,
        verbatim_quotes=verbatim_ok,
        non_verbatim_quotes=non_verbatim,
        invalid_referees=invalid_refs,
        resolved_referee_ids=[],  # filled in by caller
        kept_evidence=kept_evidence,
    )
    return report, kept_crew_names


def _resolve_crew_names_to_ids(
    session: Session, game_id: str, names: list[str]
) -> list[int]:
    if not names:
        return []
    rows = session.execute(
        select(Referee.id, Referee.name)
        .join(GameOfficial, GameOfficial.referee_id == Referee.id)
        .where(GameOfficial.game_id == game_id)
    ).all()
    by_name = {name: rid for rid, name in rows}
    return [by_name[n] for n in names if n in by_name]


# ---------- the call ----------

def _coerce_category(raw) -> str:
    """Snap the model's category to one of the three canonical values."""
    if not isinstance(raw, str):
        return "no_concern"
    s = raw.strip().lower().replace(" ", "_").replace("-", "_")
    if s in ("no_concern", "contested", "officiating_controversy"):
        return s
    # Loose aliases observed in model drift.
    if "controversy" in s or "wrong" in s:
        return "officiating_controversy"
    if "contested" in s or "disputed" in s:
        return "contested"
    return "no_concern"


def _coerce_confidence(raw) -> float:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, v))


def synthesize_verdict(
    session: Session,
    game_id: str,
    *,
    randomize: bool = False,
    seed: Optional[int] = None,
    model_name: Optional[str] = None,
    prompt_version: str = PROMPT_VERSION,
) -> SynthesisResult:
    """Build + send + validate. Does NOT write to the DB — caller decides."""
    import time
    model_name = model_name or settings.ollama_model

    comments, n_pos = select_comments(
        session, game_id, randomize=randomize, seed=seed
    )
    ctx = build_context(session, game_id)
    prompt = build_prompt(ctx, comments)

    # Fetch denominator for positive_rate — just count the game's Qdrant rows.
    client = get_client()
    n_total = client.count(
        collection_name=COLLECTION,
        count_filter=qm.Filter(must=[
            qm.FieldCondition(key="game_id",
                              match=qm.MatchValue(value=game_id))
        ]),
        exact=True,
    ).count
    positive_rate = n_pos / n_total if n_total else 0.0

    t0 = time.time()
    retried = False
    parsed: dict = {}
    raw_text = ""
    json_valid = False
    try:
        resp = generate(prompt, want_json=True, num_predict=1000,
                        temperature=0.2, timeout=240)
        raw_text = resp.text
        parsed = parse_json(raw_text)
        json_valid = isinstance(parsed, dict)
    except OllamaError:
        retried = True
        try:
            resp = generate(prompt, want_json=True, num_predict=1000,
                            temperature=0.2, timeout=240)
            raw_text = resp.text
            parsed = parse_json(raw_text)
            json_valid = isinstance(parsed, dict)
        except OllamaError:
            parsed = {}
            json_valid = False
    seconds = time.time() - t0

    if not json_valid:
        parsed = {}

    validation, kept_crew_names = validate_output(parsed, comments, ctx.crew)
    validation.resolved_referee_ids = _resolve_crew_names_to_ids(
        session, game_id, kept_crew_names
    )

    return SynthesisResult(
        game_id=game_id,
        model_name=model_name,
        prompt_version=prompt_version,
        raw_output=raw_text,
        parsed=parsed,
        retried=retried,
        json_valid=json_valid,
        validation=validation,
        n_comments_considered=n_pos,
        n_comments_used=len(comments),
        positive_rate=positive_rate,
        seconds=seconds,
        comments_used=comments,
    )


# ---------- persistence ----------

def persist_verdict(session: Session, result: SynthesisResult) -> AiVerdict:
    """Idempotent upsert on (game_id, model_name, prompt_version)."""
    category = _coerce_category(result.parsed.get("category"))
    confidence = _coerce_confidence(result.parsed.get("confidence"))
    justification = str(result.parsed.get("justification") or "").strip()
    if not justification:
        # Must be NOT NULL; fall back to a terse marker on failed JSON so we
        # can still write SOMETHING for the row and audit later.
        justification = "(model produced no valid justification)"

    evidence_ids = [e["comment_id"] for e in result.validation.kept_evidence]

    stmt = (
        pg_insert(AiVerdict)
        .values(
            game_id=result.game_id,
            category=category,
            confidence=confidence,
            justification_text=justification,
            evidence_comment_ids=evidence_ids,
            n_comments_considered=result.n_comments_considered,
            n_triage_positive=result.n_comments_considered,  # same by definition here
            positive_rate=result.positive_rate,
            mentioned_referee_ids=(
                result.validation.resolved_referee_ids or None
            ),
            model_name=result.model_name,
            prompt_version=result.prompt_version,
        )
        .on_conflict_do_update(
            index_elements=["game_id", "model_name", "prompt_version"],
            set_={
                "category": category,
                "confidence": confidence,
                "justification_text": justification,
                "evidence_comment_ids": evidence_ids,
                "n_comments_considered": result.n_comments_considered,
                "n_triage_positive": result.n_comments_considered,
                "positive_rate": result.positive_rate,
                "mentioned_referee_ids": (
                    result.validation.resolved_referee_ids or None
                ),
            },
        )
        .returning(AiVerdict.id)
    )
    new_id = session.execute(stmt).scalar_one()
    return session.execute(
        select(AiVerdict).where(AiVerdict.id == new_id)
    ).scalar_one()


def stability_payload(result: SynthesisResult) -> dict:
    """Shape used for the sidecar JSON — second-pass results don't get
    written to the ai_verdicts table."""
    return {
        "game_id": result.game_id,
        "model_name": result.model_name,
        "prompt_version": result.prompt_version,
        "json_valid": result.json_valid,
        "retried": result.retried,
        "seconds": round(result.seconds, 2),
        "n_comments_considered": result.n_comments_considered,
        "n_comments_used": result.n_comments_used,
        "positive_rate": result.positive_rate,
        "category": _coerce_category(result.parsed.get("category")),
        "confidence": _coerce_confidence(result.parsed.get("confidence")),
        "justification": str(result.parsed.get("justification") or ""),
        "evidence_kept": result.validation.kept_evidence,
        "mentioned_referee_ids": result.validation.resolved_referee_ids,
        "validation": {
            "hallucinated_ids": result.validation.hallucinated_ids,
            "verbatim_quotes": result.validation.verbatim_quotes,
            "non_verbatim_quotes": result.validation.non_verbatim_quotes,
            "invalid_referees": result.validation.invalid_referees,
        },
    }
