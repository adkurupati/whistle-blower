"""End to end minus the LLM, on real Postgres inside a rolled-back schema."""

from __future__ import annotations

import datetime

import pytest
from sqlalchemy import func, select, text

from app.chat.schemas import Choices, ParsedQuery
from app.chat.resolve import resolve
from app.chat.retrieve import retrieve
from app.chat.service import answer_query
from app.db import engine
from app.models import L2MCall, L2MCallEmbedding, L2MReport
from scripts.embed_l2m_calls import embed_missing
from scripts.eval_chat import run_case
from tests.eval.seed import SCHEMA_PREFIX, HashEmbedder, fixture_session, load_cases

TODAY = datetime.date(2024, 12, 3)


@pytest.fixture(scope="module")
def seeded():
    with fixture_session(engine) as session:
        yield session


@pytest.mark.parametrize("case", load_cases(), ids=lambda c: c["id"])
def test_eval_case(seeded, case):
    _, problems, _ = run_case(seeded, case)
    assert not problems, problems


def _ask(session, **query):
    return answer_query(session, ParsedQuery(**query), today=TODAY)


def test_wrong_game_is_not_autocorrected_to_a_similar_player(seeded):
    # Batum played in this game; Tatum didn't.
    a = _ask(seeded, player="tatum", opponent="clippers", game_date="nov 29",
             period="4th", game_clock="1:10", call_type="travel")
    assert a.outcome == "needs_clarification"
    assert "Batum" not in a.text


def test_not_reviewed_says_it_is_not_proof(seeded):
    a = _ask(seeded, player="herro", opponent="pistons", game_date="nov 12",
             period="4th", game_clock="0:45", call_type="travel")
    assert a.outcome == "not_reviewed"
    assert "doesn't mean it didn't happen" in a.text


def test_ungraded_play_gets_no_verdict(seeded):
    a = _ask(seeded, player="anunoby", opponent="celtics", game_date="last night",
             period="4th", game_clock="0:12", call_type="foul")
    assert a.citations[0].ruling == "reviewed but not graded"
    assert "correct" not in a.text


def test_the_other_side_of_a_travel_did_not_travel(seeded):
    # Tatum's double dribble lists "Knicks" as the other side; a Knicks
    # player asking about it must not be told they did it.
    a = _ask(seeded, player="brunson", opponent="celtics", game_date="last night",
             period="4th", game_clock="1:08", call_type="double dribble")
    assert a.outcome == "different_violation"
    assert a.reason == "other_players"


def test_citation_is_readable(seeded):
    a = _ask(seeded, player="poltl", opponent="boston", game_date="11/16/24",
             period="4th", game_clock="0:26", call_type="3 seconds")
    c = a.citations[0]
    assert c.committing == "Jakob Poeltl"
    assert c.link == f"/games/0022400230#call-{c.l2m_call_id}"


@pytest.mark.parametrize("choices", [
    Choices(game_id="0012499005"),        # preseason: hidden everywhere
    Choices(game_id="nope"),
    Choices(player_id=424242),
])
def test_bad_client_choices_are_refused(seeded, choices):
    a = answer_query(
        seeded, ParsedQuery(player="tatum", opponent="knicks", game_date="last night",
                            game_clock="1:10", period="4th", call_type="travel"),
        today=TODAY, choices=choices)
    assert a.outcome == "needs_clarification"
    assert not a.citations


def test_embeddings_retrieve_within_the_game_only(seeded):
    emb = HashEmbedder()
    total = seeded.scalar(select(func.count()).select_from(L2MCall))
    assert embed_missing(seeded, emb) == total
    assert embed_missing(seeded, emb) == 0  # idempotent

    q = resolve(seeded, ParsedQuery(player="tatum", opponent="knicks",
                                    game_date="last night", period="4th",
                                    game_clock="1:10", call_type="travel"), today=TODAY)
    hits = retrieve(seeded, q, pad=15, embedder=emb).semantic
    assert hits[0].call_type == "Turnover: Traveling"
    game_ids = set(seeded.scalars(
        select(L2MReport.game_id).join(L2MCall, L2MCall.l2m_report_id == L2MReport.id)
        .where(L2MCall.id.in_([h.id for h in hits]))))
    assert game_ids == {"0022499001"}


def test_reingesting_a_report_drops_its_vectors(seeded):
    with seeded.begin_nested() as sp:
        embed_missing(seeded, HashEmbedder())
        before = seeded.scalar(select(func.count()).select_from(L2MCallEmbedding))
        report = seeded.scalar(select(L2MReport).where(L2MReport.game_id == "0022400044"))
        seeded.delete(report)
        seeded.flush()
        after = seeded.scalar(select(func.count()).select_from(L2MCallEmbedding))
        assert before - after == 17
        sp.rollback()


def test_fixture_leaves_nothing_behind():
    with fixture_session(engine):
        pass
    with engine.connect() as conn:
        # The module fixture's own schema is uncommitted, so invisible here.
        assert not conn.scalar(text(
            "SELECT count(*) FROM information_schema.schemata WHERE schema_name LIKE :s"
        ), {"s": SCHEMA_PREFIX + "%"})
