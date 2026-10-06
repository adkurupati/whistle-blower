"""
Phase 7 step 5 — cheap, no-LLM baseline for the game-level verdict.

Prints:

1. Per-game table over ALL 24 discussion games (new all-comments trigger):
   n_comments, n_triage_positive, positive_rate, PASS/FAIL, and L2M columns
   (report presence, graded calls, IC, INC, IC+INC, IC+INC share).

2. For the 15 games that have both discussion and an L2M report:
   - Spearman correlations: positive_rate vs IC+INC, n_positive vs IC+INC,
     each vs IC+INC share. n=15, reported with the honest caveat.
   - Rank side-by-side.
   - "L2M-disputed" = any IC or INC. 2x2 gate_pass x disputed. Always-no_concern
     baseline accuracy.

3. Surprises: high-rate games with 0 disputes, zero-rate games with disputes.
   For each flagged game, print 5 top triage-positive comment snippets.

4. Threshold sanity: does the current 50 / 7% rule look sensible across the
   24-game positive-rate distribution?

Run from backend/:
    python scripts/eval_trigger_vs_l2m.py
"""

from __future__ import annotations

import sys
import textwrap
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.stats import spearmanr
from sqlalchemy import distinct, func, select

from app.db import SessionLocal
from app.models import L2MCall, L2MReport, SocialDiscussion
from app.retrieval.qdrant import COLLECTION, get_client
from app.retrieval.trigger import (
    MIN_POSITIVE_COMMENTS, MIN_POSITIVE_RATE, game_passes_trigger,
)


SURPRISE_TOPK = 5


@dataclass
class GameRow:
    game_id: str
    n_comments: int
    n_positive: int
    positive_rate: float
    passes: bool
    l2m_report: bool
    l2m_graded: int        # calls with non-null rating
    ic: int
    inc: int
    l2m_disputed: bool     # ic + inc >= 1

    @property
    def dispute_total(self) -> int:
        return self.ic + self.inc

    @property
    def dispute_share(self) -> float:
        return (self.dispute_total / self.l2m_graded) if self.l2m_graded else 0.0


def collect_games(session) -> list[GameRow]:
    discussion_games = sorted(session.execute(
        select(distinct(SocialDiscussion.game_id))
    ).scalars())

    rows: list[GameRow] = []
    for gid in discussion_games:
        tr = game_passes_trigger(gid)

        rep = session.execute(
            select(L2MReport).where(L2MReport.game_id == gid)
        ).scalar_one_or_none()

        if rep is None:
            rows.append(GameRow(
                game_id=gid, n_comments=tr.total, n_positive=tr.positives,
                positive_rate=tr.rate, passes=tr.passes,
                l2m_report=False, l2m_graded=0, ic=0, inc=0,
                l2m_disputed=False,
            ))
            continue

        counts = dict(session.execute(
            select(L2MCall.call_rating, func.count(L2MCall.id))
            .where(L2MCall.l2m_report_id == rep.id)
            .group_by(L2MCall.call_rating)
        ).all())
        graded = sum(v for k, v in counts.items() if k is not None)
        ic = counts.get("IC", 0)
        inc = counts.get("INC", 0)
        rows.append(GameRow(
            game_id=gid, n_comments=tr.total, n_positive=tr.positives,
            positive_rate=tr.rate, passes=tr.passes,
            l2m_report=True, l2m_graded=graded, ic=ic, inc=inc,
            l2m_disputed=(ic + inc) >= 1,
        ))

    rows.sort(key=lambda r: -r.positive_rate)
    return rows


def print_per_game_table(rows: list[GameRow]) -> None:
    print(f"\n--- per-game trigger (new behaviour: all comments) + L2M ---")
    print(f"gate thresholds: >={MIN_POSITIVE_COMMENTS} positives AND "
          f">={MIN_POSITIVE_RATE*100:g}% rate\n")
    hdr = (f"{'game_id':<12} {'n':>5} {'pos':>4} {'rate':>7}  {'gate':>4}  "
           f"{'l2m?':>4}  {'grd':>4} {'IC':>3} {'INC':>3} "
           f"{'disp':>4} {'disp%':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        gate = "PASS" if r.passes else "FAIL"
        l2m = "yes" if r.l2m_report else "NO"
        if r.l2m_report:
            print(f"{r.game_id:<12} {r.n_comments:>5} {r.n_positive:>4} "
                  f"{r.positive_rate*100:6.2f}%  {gate:>4}  {l2m:>4}  "
                  f"{r.l2m_graded:>4} {r.ic:>3} {r.inc:>3} "
                  f"{r.dispute_total:>4} {r.dispute_share*100:5.1f}%")
        else:
            print(f"{r.game_id:<12} {r.n_comments:>5} {r.n_positive:>4} "
                  f"{r.positive_rate*100:6.2f}%  {gate:>4}  {l2m:>4}  "
                  f"{'-':>4} {'-':>3} {'-':>3} {'-':>4} {'-':>6}")


def print_correlations(rows_15: list[GameRow]) -> None:
    print("\n--- Spearman correlation (15-game overlap) ---")
    print(f"  Sample size n=15 — any correlation here is suggestive, not "
          f"confirmatory. p-values from scipy spearmanr.")
    pr = [r.positive_rate for r in rows_15]
    pos = [r.n_positive for r in rows_15]
    disp_count = [r.dispute_total for r in rows_15]
    disp_share = [r.dispute_share for r in rows_15]

    def report(name: str, x, y):
        res = spearmanr(x, y)
        print(f"  {name:<42}  rho={res.statistic:+.3f}  p={res.pvalue:.3f}")

    report("positive_rate   vs IC+INC count", pr, disp_count)
    report("n_positive      vs IC+INC count", pos, disp_count)
    report("positive_rate   vs IC+INC share of graded", pr, disp_share)
    report("n_positive      vs IC+INC share of graded", pos, disp_share)

    # Side-by-side rank ordering
    def rank(xs):  # 1-indexed, 1 = largest
        order = sorted(range(len(xs)), key=lambda i: -xs[i])
        r = [0] * len(xs)
        for rk, i in enumerate(order, 1):
            r[i] = rk
        return r

    rr_pos_rate = rank(pr)
    rr_npos = rank(pos)
    rr_disp = rank(disp_count)
    rr_share = rank(disp_share)
    print("\n  rank side-by-side (1 = highest):")
    print(f"  {'game_id':<12} {'rate_rk':>8} {'npos_rk':>8} "
          f"{'disp_rk':>8} {'share_rk':>9}  (disp count / share)")
    for r, rk_rate, rk_pos, rk_d, rk_s in zip(
        rows_15, rr_pos_rate, rr_npos, rr_disp, rr_share
    ):
        print(f"  {r.game_id:<12} {rk_rate:>8} {rk_pos:>8} "
              f"{rk_d:>8} {rk_s:>9}  "
              f"({r.dispute_total}/{r.l2m_graded}, {r.dispute_share*100:.1f}%)")


def print_baseline(rows_15: list[GameRow]) -> None:
    disputed = [r for r in rows_15 if r.l2m_disputed]
    clean = [r for r in rows_15 if not r.l2m_disputed]
    print("\n--- L2M-disputed baseline (15-game overlap) ---")
    print(f"  'L2M-disputed' = at least one IC or INC in the graded calls.")
    print(f"  disputed games: {len(disputed)}  of 15  "
          f"({len(disputed)/15*100:.1f}%)")
    print(f"  clean games:    {len(clean)}  of 15  "
          f"({len(clean)/15*100:.1f}%)")

    # 2x2 confusion of gate_pass vs disputed
    print("\n  2x2  (rows=gate, cols=L2M-disputed):")
    print(f"            disputed   clean")
    pass_d = sum(1 for r in disputed if r.passes)
    pass_c = sum(1 for r in clean if r.passes)
    fail_d = sum(1 for r in disputed if not r.passes)
    fail_c = sum(1 for r in clean if not r.passes)
    print(f"    PASS   {pass_d:>8}  {pass_c:>6}")
    print(f"    FAIL   {fail_d:>8}  {fail_c:>6}")

    # Baselines
    print("\n  baselines, as game-level labels against L2M-disputed:")
    # always "no_concern"
    always_nc_right = len(clean)
    print(f"    always 'no_concern'       → correct on "
          f"{always_nc_right}/{15} = {always_nc_right/15*100:.1f}%")
    # gate-pass → officiating_controversy, else no_concern
    gate_right = pass_d + fail_c
    print(f"    gate-pass as controversy  → correct on "
          f"{gate_right}/{15} = {gate_right/15*100:.1f}%  "
          f"(precision on PASS: "
          f"{pass_d}/{pass_d+pass_c} = "
          f"{(pass_d/(pass_d+pass_c)*100) if (pass_d+pass_c) else 0:.1f}%, "
          f"recall of disputed: "
          f"{pass_d}/{len(disputed)} = "
          f"{(pass_d/len(disputed)*100) if disputed else 0:.1f}%)")
    print(f"\n  These are the bar the LLM verdict has to beat, not a win on "
          f"their own.")


def top_positive_comments(session, game_id: str, k: int = SURPRISE_TOPK
                          ) -> list[tuple[int, str]]:
    """Return (sd_id, comment_text) for the game's k highest-triage-prob
    comments (payload is in Qdrant; text is in Postgres)."""
    client = get_client()
    from qdrant_client.http import models as qm
    points, _ = client.scroll(
        collection_name=COLLECTION,
        scroll_filter=qm.Filter(must=[
            qm.FieldCondition(key="game_id",
                              match=qm.MatchValue(value=game_id)),
            qm.FieldCondition(key="is_relevant",
                              match=qm.MatchValue(value=True)),
        ]),
        with_payload=True,
        with_vectors=False,
        limit=10000,
    )
    scored = sorted(
        points, key=lambda p: -float(p.payload.get("triage_prob", 0.0))
    )[:k]
    if not scored:
        return []
    ids = [int(p.id) for p in scored]
    rows = dict(session.execute(
        select(SocialDiscussion.id, SocialDiscussion.comment_text)
        .where(SocialDiscussion.id.in_(ids))
    ).all())
    return [(int(p.id), rows.get(int(p.id), "")) for p in scored]


def print_surprises(session, rows_15: list[GameRow]) -> None:
    # High positive_rate, zero disputes
    high_rate_zero_disputes = [
        r for r in rows_15 if r.passes and r.dispute_total == 0
    ]
    # Zero positives (or FAIL gate) but has disputes
    disputed_fail = [r for r in rows_15 if r.l2m_disputed and not r.passes]

    print("\n--- surprises ---")
    print(f"\n  gate PASS but L2M graded 0 disputes "
          f"({len(high_rate_zero_disputes)} games):")
    for r in high_rate_zero_disputes:
        print(f"    {r.game_id}  rate={r.positive_rate*100:.2f}%  "
              f"pos={r.n_positive}  l2m_graded={r.l2m_graded} IC={r.ic} INC={r.inc}")
        for sd_id, text in top_positive_comments(session, r.game_id):
            snippet = textwrap.shorten(text.replace("\n", " "), 140,
                                       placeholder="…")
            print(f"      [{sd_id}] {snippet!r}")

    print(f"\n  gate FAIL but L2M has disputes "
          f"({len(disputed_fail)} games):")
    for r in disputed_fail:
        print(f"    {r.game_id}  rate={r.positive_rate*100:.2f}%  "
              f"pos={r.n_positive}  l2m_graded={r.l2m_graded} IC={r.ic} INC={r.inc}")
        tops = top_positive_comments(session, r.game_id)
        if not tops:
            print(f"      (no triage-positive comments found)")
        for sd_id, text in tops:
            snippet = textwrap.shorten(text.replace("\n", " "), 140,
                                       placeholder="…")
            print(f"      [{sd_id}] {snippet!r}")


def print_threshold_sanity(rows: list[GameRow]) -> None:
    rates = sorted((r.positive_rate for r in rows), reverse=True)
    pos = sorted((r.n_positive for r in rows), reverse=True)
    print("\n--- threshold sanity (24 games, new all-comments mode) ---")
    print(f"  positive_rate percentiles (sorted desc):")
    for pct, idx in [("max", 0), ("p75", len(rates) // 4),
                     ("median", len(rates) // 2),
                     ("p25", (3 * len(rates)) // 4), ("min", -1)]:
        print(f"    {pct:>6}  {rates[idx]*100:5.2f}%")
    print(f"  n_positive percentiles:")
    for pct, idx in [("max", 0), ("p75", len(pos) // 4),
                     ("median", len(pos) // 2),
                     ("p25", (3 * len(pos)) // 4), ("min", -1)]:
        print(f"    {pct:>6}  {pos[idx]}")

    passed = [r for r in rows if r.passes]
    rate_fail_only = [
        r for r in rows if r.n_positive >= MIN_POSITIVE_COMMENTS
        and r.positive_rate < MIN_POSITIVE_RATE
    ]
    count_fail_only = [
        r for r in rows if r.n_positive < MIN_POSITIVE_COMMENTS
        and r.positive_rate >= MIN_POSITIVE_RATE
    ]
    print(f"\n  with current 50 / 7%:")
    print(f"    pass:                 {len(passed)}/24")
    print(f"    fail on rate only:    {len(rate_fail_only)}/24  "
          f"(enough volume, but rate < 7%)")
    print(f"    fail on count only:   {len(count_fail_only)}/24  "
          f"(rate >= 7%, but < 50 positives)")


def main() -> int:
    with SessionLocal() as session:
        rows = collect_games(session)
        print_per_game_table(rows)

        rows_15 = [r for r in rows if r.l2m_report]
        if len(rows_15) != 15:
            print(f"\nNOTE: expected 15 discussion+L2M games, got "
                  f"{len(rows_15)}. Reporting what we have.")

        print_correlations(rows_15)
        print_baseline(rows_15)
        print_surprises(session, rows_15)
        print_threshold_sanity(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
