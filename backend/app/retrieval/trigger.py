"""
Game-level trigger gate — "is this game worth running the AI Verdict engine on?"

A game passes if it has BOTH:
  - at least MIN_POSITIVE_COMMENTS triage-classifier-positive comments, AND
  - a positive rate of at least MIN_POSITIVE_RATE

Reads positives from the Qdrant payload (`is_relevant` was stamped at index
time with the same triage classifier used elsewhere), so the gate stays
consistent with retrieval: whatever Qdrant considers relevant is what gets
counted here.

Default denominator is ALL of a game's comments. The old `published_at IS
NOT NULL` filter is still available behind `timestamped_only=True`, but it
was a hangover from the spike-calibration work and shouldn't be the default
for a game-level gate — 22 of 24 ingested games predate the published_at
column and would otherwise evaluate to 0/0 under the timestamped-only path.

Both thresholds were calibrated on only two games (0022500696 confirmed-
controversy Draymond/JT-Orr, 0022400020 routine MIN@SAC) and sit on the
recall-favoring side of the two data points, same tradeoff as the triage
classifier's 0.4 threshold — a missed real controversy fails silently; a
false trigger just costs one extra LLM pass. Expect these to move once more
games go through it.
"""

from __future__ import annotations

from dataclasses import dataclass

from qdrant_client.http import models as qm

from app.retrieval.qdrant import COLLECTION, get_client


MIN_POSITIVE_COMMENTS = 50
MIN_POSITIVE_RATE = 0.07


@dataclass(frozen=True)
class TriggerResult:
    game_id: str
    total: int           # denominator used (all comments, or timestamped only)
    positives: int       # triage-classifier-positive subset of `total`
    rate: float          # positives / total (0 if denom is 0)
    passes: bool
    timestamped_only: bool  # whether `total` was the published_at-filtered subset

    def __str__(self) -> str:
        tag = "ts" if self.timestamped_only else "all"
        return (f"{self.game_id}  pos={self.positives:>4}  "
                f"total={self.total:>4} ({tag})  "
                f"rate={self.rate*100:5.2f}%  "
                f"{'PASS' if self.passes else 'FAIL'}")


def _count(client, must_filters: list) -> int:
    return client.count(
        collection_name=COLLECTION,
        count_filter=qm.Filter(must=must_filters),
        exact=True,
    ).count


def _not_null_published_at() -> qm.Filter:
    # Qdrant has no direct IS NOT NULL on a payload field; it does have an
    # IsNullCondition, so "not null" is "must_not: is_null". Keep this helper
    # near the two spots that need the timestamped-only variant so the trick
    # is contained.
    return qm.Filter(must_not=[
        qm.IsNullCondition(is_null=qm.PayloadField(key="published_at"))
    ])


def game_passes_trigger(
    game_id: str,
    min_positive: int = MIN_POSITIVE_COMMENTS,
    min_rate: float = MIN_POSITIVE_RATE,
    timestamped_only: bool = False,
) -> TriggerResult:
    """Check the trigger rule for one game. Returns counts + rate + decision.

    Set `timestamped_only=True` to restrict both the numerator and
    denominator to comments with a resolved `published_at` (the old
    spike-calibration behaviour).
    """
    client = get_client()
    game_filter = [qm.FieldCondition(key="game_id",
                                     match=qm.MatchValue(value=game_id))]

    if timestamped_only:
        # Both counts restricted to published_at IS NOT NULL. Nest the
        # not-null constraint as an inner filter under must so the top-level
        # filter stays a flat list the _count helper understands.
        ts_scope = [qm.Filter(must=game_filter, must_not=[
            qm.IsNullCondition(is_null=qm.PayloadField(key="published_at"))
        ])]
        total = client.count(
            collection_name=COLLECTION,
            count_filter=ts_scope[0],
            exact=True,
        ).count
        positives = client.count(
            collection_name=COLLECTION,
            count_filter=qm.Filter(
                must=game_filter + [qm.FieldCondition(
                    key="is_relevant", match=qm.MatchValue(value=True)
                )],
                must_not=[qm.IsNullCondition(
                    is_null=qm.PayloadField(key="published_at")
                )],
            ),
            exact=True,
        ).count
    else:
        total = _count(client, game_filter)
        positives = _count(client, game_filter + [
            qm.FieldCondition(key="is_relevant",
                              match=qm.MatchValue(value=True)),
        ])

    rate = positives / total if total else 0.0
    passes = positives >= min_positive and rate >= min_rate
    return TriggerResult(
        game_id=game_id,
        total=total,
        positives=positives,
        rate=rate,
        passes=passes,
        timestamped_only=timestamped_only,
    )
