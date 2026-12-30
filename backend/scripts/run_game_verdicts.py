"""
Phase 7 step 6 — run game-level verdict synthesis across all 24 discussion
games (no gate; we want to see behaviour on thin games too), then run a
stability pass with a different comment subset and compare.

Primary pass: ranked top-N comments → ai_verdicts (per-game commit).
Stability pass: random sample of the same cap size (fixed seed per game) →
sidecar JSON only, no DB write.

Then prints:
  - JSON-valid / retry / hallucination / verbatim-quote rates, avg sec/game
  - verdict table: game_id, category, confidence, gate pass, n_pos/rate,
    IC/INC/disputed for games with L2M
  - stability: % games where both passes produced the same category
  - L2M comparison on the 15 overlap games (two flagging rules, baselines,
    plus Spearman of the ordinal category against IC+INC count)

Run from backend/:
    python scripts/run_game_verdicts.py
    python scripts/run_game_verdicts.py --limit 3   # smoke, no DB writes
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scipy.stats import spearmanr
from sqlalchemy import distinct, func, select

from app.config import settings
from app.db import SessionLocal
from app.models import AiVerdict, L2MCall, L2MReport, SocialDiscussion
from app.retrieval.trigger import game_passes_trigger
from app.verdict.synthesize import (
    PROMPT_VERSION,
    _coerce_category,
    _coerce_confidence,
    persist_verdict,
    stability_payload,
    synthesize_verdict,
)


CATEGORY_ORDINAL = {"no_concern": 0, "contested": 1, "officiating_controversy": 2}


@dataclass
class GameRun:
    game_id: str
    primary_cat: str
    primary_conf: float
    primary_json_valid: bool
    primary_retried: bool
    primary_seconds: float
    primary_verbatim: int
    primary_non_verbatim: int
    primary_hallucinated: int
    primary_invalid_refs: int
    stability_cat: str
    stability_json_valid: bool
    n_pos: int
    n_total: int
    positive_rate: float
    gate_pass: bool
    l2m_report: bool
    ic: int
    inc: int


def _l2m_counts(session, game_id: str) -> tuple[bool, int, int, int]:
    rep = session.execute(
        select(L2MReport).where(L2MReport.game_id == game_id)
    ).scalar_one_or_none()
    if rep is None:
        return False, 0, 0, 0
    counts = dict(session.execute(
        select(L2MCall.call_rating, func.count(L2MCall.id))
        .where(L2MCall.l2m_report_id == rep.id)
        .group_by(L2MCall.call_rating)
    ).all())
    graded = sum(v for k, v in counts.items() if k is not None)
    return True, graded, counts.get("IC", 0), counts.get("INC", 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke-test: only process N games, DO NOT write to DB")
    ap.add_argument("--sidecar", default="data/game_verdicts_stability.json",
                    help="path for the stability-pass sidecar JSON "
                         "(relative to backend/)")
    args = ap.parse_args()

    sidecar_path = Path(__file__).resolve().parent.parent / args.sidecar
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)

    with SessionLocal() as session:
        discussion_games = sorted(session.execute(
            select(distinct(SocialDiscussion.game_id))
        ).scalars())

    if args.limit is not None:
        discussion_games = discussion_games[: args.limit]

    print(f"Model: {settings.ollama_model}  PROMPT_VERSION={PROMPT_VERSION}")
    print(f"Processing {len(discussion_games)} games "
          f"({'smoke, no DB writes' if args.limit else 'persisting to ai_verdicts'})")

    runs: list[GameRun] = []
    stability_rows: list[dict] = []
    t_start = time.time()

    for i, gid in enumerate(discussion_games, 1):
        with SessionLocal() as session:
            try:
                primary = synthesize_verdict(session, gid)
            except Exception as e:  # noqa: BLE001
                print(f"  ! primary failed for {gid}: {type(e).__name__}: {e}",
                      flush=True)
                continue

            # Persist primary (unless smoke mode)
            if args.limit is None:
                try:
                    persist_verdict(session, primary)
                    session.commit()
                except Exception as e:  # noqa: BLE001
                    session.rollback()
                    print(f"  ! persist failed for {gid}: {type(e).__name__}: {e}",
                          flush=True)

            # Stability pass — random sample of the same cap, fixed seed per
            # game so re-running the script gives the same stability result.
            seed = sum(ord(c) for c in gid)
            try:
                stability = synthesize_verdict(
                    session, gid, randomize=True, seed=seed
                )
            except Exception as e:  # noqa: BLE001
                print(f"  ! stability failed for {gid}: {type(e).__name__}: {e}",
                      flush=True)
                stability = None

            tr = game_passes_trigger(gid)
            has_l2m, graded, ic, inc = _l2m_counts(session, gid)

            stability_cat = (
                _coerce_category(stability.parsed.get("category"))
                if stability and stability.json_valid else "no_concern"
            )
            stability_json_valid = bool(stability and stability.json_valid)

            if stability is not None:
                stability_rows.append({
                    "game_id": gid,
                    "primary": stability_payload(primary),
                    "stability": stability_payload(stability),
                })

            run = GameRun(
                game_id=gid,
                primary_cat=_coerce_category(primary.parsed.get("category"))
                            if primary.json_valid else "no_concern",
                primary_conf=_coerce_confidence(primary.parsed.get("confidence"))
                             if primary.json_valid else 0.0,
                primary_json_valid=primary.json_valid,
                primary_retried=primary.retried,
                primary_seconds=primary.seconds,
                primary_verbatim=primary.validation.verbatim_quotes,
                primary_non_verbatim=primary.validation.non_verbatim_quotes,
                primary_hallucinated=primary.validation.hallucinated_ids,
                primary_invalid_refs=primary.validation.invalid_referees,
                stability_cat=stability_cat,
                stability_json_valid=stability_json_valid,
                n_pos=tr.positives,
                n_total=tr.total,
                positive_rate=tr.rate,
                gate_pass=tr.passes,
                l2m_report=has_l2m,
                ic=ic,
                inc=inc,
            )
            runs.append(run)
            print(f"[{i:>2}/{len(discussion_games)}] {gid}  "
                  f"cat={run.primary_cat:<23} conf={run.primary_conf:.2f}  "
                  f"json={run.primary_json_valid}  s={run.primary_seconds:.1f}  "
                  f"stab={run.stability_cat}", flush=True)

    # Sidecar
    sidecar_path.write_text(json.dumps({
        "model_name": settings.ollama_model,
        "prompt_version": PROMPT_VERSION,
        "pairs": stability_rows,
    }, indent=2))
    print(f"\nwrote stability sidecar to {sidecar_path} "
          f"({len(stability_rows)} pairs)")

    elapsed = time.time() - t_start
    report(runs, elapsed)
    return 0


def report(runs: list[GameRun], elapsed: float) -> None:
    n = len(runs)
    if n == 0:
        print("no runs; nothing to report")
        return

    json_valid = sum(1 for r in runs if r.primary_json_valid)
    retried = sum(1 for r in runs if r.primary_retried)
    total_evidence = sum(r.primary_verbatim + r.primary_non_verbatim
                         + r.primary_hallucinated for r in runs)
    total_verbatim = sum(r.primary_verbatim for r in runs)
    total_hallucinated = sum(r.primary_hallucinated for r in runs)
    total_invalid_refs = sum(r.primary_invalid_refs for r in runs)
    avg_sec = sum(r.primary_seconds for r in runs) / n

    print(f"\n--- quality metrics (n={n}) ---")
    print(f"  JSON-valid:            {json_valid}/{n} ({json_valid/n*100:.1f}%)")
    print(f"  Retried (1x):          {retried}/{n} ({retried/n*100:.1f}%)")
    print(f"  Avg seconds/game:      {avg_sec:.2f}  "
          f"(wall total {elapsed:.1f}s)")
    print(f"  Evidence items total:  {total_evidence}")
    print(f"  Verbatim quotes:       {total_verbatim}/{total_evidence} "
          f"({(total_verbatim/total_evidence*100) if total_evidence else 0:.1f}%)")
    print(f"  Hallucinated ids:      {total_hallucinated}/{total_evidence} "
          f"({(total_hallucinated/total_evidence*100) if total_evidence else 0:.1f}%)")
    print(f"  Invalid ref names:     {total_invalid_refs}")

    print(f"\n--- verdict table (sorted by rate desc) ---")
    print(f"  {'game_id':<12} {'category':<24} {'conf':>5}  {'gate':>4}  "
          f"{'n_pos':>5} {'rate':>6}  "
          f"{'L2M':>4} {'IC':>3} {'INC':>3} {'disp':>4}")
    for r in sorted(runs, key=lambda r: -r.positive_rate):
        if r.l2m_report:
            l2m_cols = f"{'yes':>4} {r.ic:>3} {r.inc:>3} {r.ic + r.inc:>4}"
        else:
            l2m_cols = f"{'NO':>4} {'-':>3} {'-':>3} {'-':>4}"
        gate = "PASS" if r.gate_pass else "FAIL"
        print(f"  {r.game_id:<12} {r.primary_cat:<24} {r.primary_conf:5.2f}  "
              f"{gate:>4}  {r.n_pos:>5} {r.positive_rate*100:5.1f}%  "
              f"{l2m_cols}")

    # Stability
    print(f"\n--- stability (primary vs randomized subset) ---")
    stab_agree = sum(1 for r in runs if r.primary_cat == r.stability_cat
                     and r.primary_json_valid and r.stability_json_valid)
    both_valid = sum(1 for r in runs
                     if r.primary_json_valid and r.stability_json_valid)
    print(f"  both passes JSON-valid: {both_valid}/{n}")
    print(f"  category agreement:     {stab_agree}/{both_valid} "
          f"({(stab_agree/both_valid*100) if both_valid else 0:.1f}%)")
    flipped = [r for r in runs
               if r.primary_json_valid and r.stability_json_valid
               and r.primary_cat != r.stability_cat]
    if flipped:
        print(f"  games that flipped category:")
        for r in flipped:
            print(f"    {r.game_id}: primary={r.primary_cat}  "
                  f"stability={r.stability_cat}")
    else:
        print(f"  no flips.")

    # L2M comparison on the 15 overlap games
    l2m_runs = [r for r in runs if r.l2m_report]
    if not l2m_runs:
        return
    disputed = [r for r in l2m_runs if (r.ic + r.inc) >= 1]
    clean = [r for r in l2m_runs if (r.ic + r.inc) == 0]
    print(f"\n--- L2M comparison (overlap n={len(l2m_runs)}) ---")
    print(f"  disputed: {len(disputed)}  clean: {len(clean)}")

    def confusion(flag_fn, label: str):
        pass_d = sum(1 for r in disputed if flag_fn(r))
        pass_c = sum(1 for r in clean if flag_fn(r))
        fail_d = sum(1 for r in disputed if not flag_fn(r))
        fail_c = sum(1 for r in clean if not flag_fn(r))
        acc = (pass_d + fail_c) / len(l2m_runs)
        precision = pass_d / (pass_d + pass_c) if (pass_d + pass_c) else 0.0
        recall = pass_d / len(disputed) if disputed else 0.0
        print(f"\n  {label}")
        print(f"             disputed   clean")
        print(f"    flagged   {pass_d:>6}  {pass_c:>6}")
        print(f"    quiet     {fail_d:>6}  {fail_c:>6}")
        print(f"    acc={acc*100:.1f}%  prec_on_flag={precision*100:.1f}%  "
              f"recall_disputed={recall*100:.1f}%")

    confusion(
        lambda r: r.primary_cat in ("officiating_controversy", "contested"),
        'verdict ∈ {contested, officiating_controversy} as "flagged"'
    )
    confusion(
        lambda r: r.primary_cat == "officiating_controversy",
        'verdict == officiating_controversy as "flagged"'
    )
    confusion(lambda r: r.gate_pass, "trigger-gate PASS as reference baseline")

    always_nc = sum(1 for r in l2m_runs if (r.ic + r.inc) == 0)
    print(f"\n  always-'no_concern' baseline accuracy: "
          f"{always_nc}/{len(l2m_runs)} = {always_nc/len(l2m_runs)*100:.1f}%")

    # Spearman of ordinal category vs IC+INC count
    ords = [CATEGORY_ORDINAL[r.primary_cat] for r in l2m_runs]
    disputes = [r.ic + r.inc for r in l2m_runs]
    res = spearmanr(ords, disputes)
    print(f"\n  Spearman(category_ordinal vs IC+INC count): "
          f"rho={res.statistic:+.3f}  p={res.pvalue:.3f}  (n={len(l2m_runs)})")
    print(f"  (reminder: n=15, under-powered; sign-only.)")


if __name__ == "__main__":
    sys.exit(main())
