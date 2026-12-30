"""
RefereeAI eval: accuracy per category over tests/eval/chat_cases.json.

A case passes only if the outcome is right AND the cited rows are exactly the
expected ones: the right label for the wrong play is still a wrong answer.

Runs from gold extractions for now, so it measures resolution, retrieval and
classification. Read the result as "the rules do what they should on these
cases", not as end-to-end chatbot accuracy: the cases and the rules were
written together, and LLM extraction isn't included yet.

Run from backend/:
    python scripts/eval_chat.py            # bundled fixture, rolled back after
    python scripts/eval_chat.py --live     # your ingested data, read-only
"""

import argparse
import datetime
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.chat.schemas import ChatAnswer, Choices, ParsedQuery
from app.chat.service import answer_query
from app.db import SessionLocal, engine
from app.models import L2MCall
from tests.eval.seed import fixture_session, load_cases


def run_case(session: Session, case: dict) -> tuple[ChatAnswer, list[str]]:
    """Return the answer and what's wrong with it (empty = pass)."""
    answer = answer_query(
        session, ParsedQuery(**case["query"]),
        today=datetime.date.fromisoformat(case["today"]),
        choices=Choices(**case.get("choices", {})),
    )
    expect, problems = case["expect"], []
    if answer.outcome != expect["outcome"]:
        problems.append(f"outcome {answer.outcome}/{answer.reason}, "
                        f"wanted {expect['outcome']}")
    elif expect.get("reason", answer.reason) != answer.reason:
        problems.append(f"reason {answer.reason}, wanted {expect['reason']}")
    ids = [c.l2m_call_id for c in answer.citations]
    raw = session.execute(
        select(L2MCall.period, L2MCall.pc_time).where(L2MCall.id.in_(ids))
    ).all()
    cited = {f"{answer.game_id} {p} {t}" for p, t in raw}
    if cited != set(expect["calls"]):
        problems.append(f"cited {sorted(cited)}, wanted {sorted(expect['calls'])}")
    if "options" in expect and len(answer.options) != expect["options"]:
        problems.append(f"{len(answer.options)} options, wanted {expect['options']}")
    return answer, problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every answer")
    args = ap.parse_args()

    cases = [c for c in load_cases() if not (args.live and c.get("fixture_only"))]
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    ms: list[float] = []
    with (SessionLocal() if args.live else fixture_session(engine)) as session:
        for case in cases:
            t0 = time.perf_counter()
            answer, problems = run_case(session, case)
            ms.append((time.perf_counter() - t0) * 1000)
            tally[case["category"]][0] += not problems
            tally[case["category"]][1] += 1
            if problems or args.verbose:
                print(f"{'FAIL' if problems else 'ok  '} {case['id']}: {case['message']}")
                for p in problems:
                    print(f"       {p}")
                print(f"       -> {answer.text}\n")

    print(f"{'category':<22} pass")
    for cat, (ok, n) in sorted(tally.items()):
        print(f"{cat:<22} {ok}/{n}  {ok / n:.0%}")
    ok, n = (sum(v[i] for v in tally.values()) for i in (0, 1))
    print(f"{'all':<22} {ok}/{n}  {ok / n:.0%}")
    print(f"latency ms: median {sorted(ms)[len(ms) // 2]:.0f}, max {max(ms):.0f}")
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
