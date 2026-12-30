"""
RefereeAI eval: accuracy per category over tests/eval/chat_cases.json.

A case passes only if the outcome is right AND the cited rows are exactly the
expected ones: the right label for the wrong play is still a wrong answer.

By default it runs from gold extractions, so it measures resolution,
retrieval and classification without a model. Read that as "the rules do what
they should on these cases": the cases and the rules were written together.

--llm starts from the raw message with the configured provider, and adds
latency, tokens, cost and how often the LLM's wording passed verification.
That is the number that says something about the chatbot.

Run from backend/:
    python scripts/eval_chat.py            # bundled fixture, rolled back after
    python scripts/eval_chat.py --live     # your ingested data, read-only
    python scripts/eval_chat.py --llm      # real model on the raw messages
    python scripts/eval_chat.py --llm --wording    # and its rewording
"""

import argparse
import datetime
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.chat.schemas import ChatAnswer, ChatIn, Choices, ParsedQuery
from app.chat.service import Usage, answer_query, chat
from app.config import settings
from app.db import SessionLocal, engine
from app.llm.base import LLMError, LLMProvider, cost_usd, get_provider
from app.models import L2MCall
from tests.eval.seed import fixture_session, load_cases


def run_case(
    session: Session, case: dict, provider: LLMProvider | None = None,
) -> tuple[ChatAnswer, list[str], Usage | None]:
    """Return the answer, what's wrong with it (empty = pass), and LLM usage."""
    today, usage = datetime.date.fromisoformat(case["today"]), None
    if provider is None:
        answer = answer_query(session, ParsedQuery(**case["query"]), today=today,
                              choices=Choices(**case.get("choices", {})))
    else:
        answer, usage = chat(session, provider, ChatIn(message=case["message"]),
                             today=today)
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
    return answer, problems, usage


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every answer")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--wording", action="store_true",
                    help="with --llm: also test LLM wording, whatever the setting")
    args = ap.parse_args()
    if args.wording:
        settings.chat_llm_wording = True

    provider = get_provider() if args.llm else None
    # Cases that start from a tapped option have no message to extract from.
    cases = [c for c in load_cases() if not (args.live and c.get("fixture_only"))
             and not (args.llm and "choices" in c)]
    usages: list[Usage] = []
    if provider:
        print(f"provider {provider.name}, model {provider.model}\n")
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    ms: list[float] = []
    with (SessionLocal() if args.live else fixture_session(engine)) as session:
        for case in cases:
            t0 = time.perf_counter()
            try:
                answer, problems, usage = run_case(session, case, provider)
            except LLMError as e:
                answer, problems, usage = None, [f"LLM error: {e}"], None
            if usage:
                usages.append(usage)
            ms.append((time.perf_counter() - t0) * 1000)
            tally[case["category"]][0] += not problems
            tally[case["category"]][1] += 1
            if problems or args.verbose:
                print(f"{'FAIL' if problems else 'ok  '} {case['id']}: {case['message']}")
                for p in problems:
                    print(f"       {p}")
                if provider and answer:
                    print(f"       read as {answer.state.query.model_dump(exclude_none=True)}")
                print(f"       -> {answer.text if answer else '(no answer)'}\n")

    print(f"{'category':<22} pass")
    for cat, (ok, n) in sorted(tally.items()):
        print(f"{cat:<22} {ok}/{n}  {ok / n:.0%}")
    ok, n = (sum(v[i] for v in tally.values()) for i in (0, 1))
    print(f"{'all':<22} {ok}/{n}  {ok / n:.0%}")
    print(f"latency ms: median {sorted(ms)[len(ms) // 2]:.0f}, max {max(ms):.0f}")
    if usages:
        tried = [u for u in usages if u.wording != "template"]
        tin, tout = (sum(getattr(u, f) for u in usages)
                     for f in ("input_tokens", "output_tokens"))
        print(f"tokens per question: {tin / len(usages):.0f} in, {tout / len(usages):.0f} out; "
              f"total cost ${cost_usd(tin, tout):.4f}")
    if usages and tried:
        print(f"LLM wording used: {sum(u.wording == 'llm' for u in tried)}/{len(tried)}; "
              f"rejected because of: "
              f"{dict(Counter(u.wording_problem for u in tried if u.wording_problem)) or 'nothing'}")
        for u in [u for u in tried if u.rejected_text][:6]:
            print(f"  {u.wording_problem}: {u.rejected_text[:300]}")
        word_ms = sorted(u.word_ms for u in tried) or [0]
        print(f"wording step, median ms: {word_ms[len(word_ms) // 2]}")
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
