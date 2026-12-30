"""
The LLM boundary with a scripted model: what gets through extraction, what
wording gets rejected, multi-turn, both adapters, and the HTTP endpoint.
None of this says how good a real model is; scripts/eval_chat.py --llm does.
"""

from __future__ import annotations

import datetime
import io
import json
import urllib.error

import pytest
from sqlalchemy import func, select

import app.main as main
from app.chat.extract import ground, spot_player
from app.chat.schemas import ChatIn, ChatState, CitedCall, Choices, ParsedQuery
from app.chat.service import chat
from app.chat.wording import check
from app.config import settings
from app.db import engine, get_db
from app.llm import gemini, ollama_client
from app.llm.base import LLMError, LLMResult
from app.models import ChatQueryLog
from tests.eval.seed import HashEmbedder, fixture_session

TODAY = datetime.date(2024, 12, 3)
EXAMPLE = "did tatum travel with like 1:10 left in the 4th vs the knicks last night?"
EXAMPLE_FIELDS = dict(player="tatum", opponent="knicks", game_date="last night",
                      period="4th", game_clock="1:10 left", call_type="travel")


class Scripted:
    """Replies in order; an exception in the list is raised."""
    name, model = "scripted", "scripted-1"

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete_json(self, *, system, prompt, schema, max_tokens):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(reply, self.model, 100, 20)


@pytest.fixture(autouse=True)
def _wording_on(monkeypatch):
    """Off by default; these tests are about what happens when it's on."""
    monkeypatch.setattr(settings, "chat_llm_wording", True)


@pytest.fixture(scope="module")
def seeded():
    with fixture_session(engine) as session:
        yield session


# ---------- extraction ----------

def test_invented_fields_are_dropped():
    q = ground("did tatum travel at 1:10 in the 4th",
               {"player": "tatum", "team": "celtics", "opponent": "knicks",
                "game_date": "last night", "period": "4th", "game_clock": "1:10",
                "call_type": "travel"}, TODAY)
    assert (q.team, q.opponent, q.game_date) == (None, None, None)
    assert q.player == "tatum"


def test_missed_fields_are_backfilled_from_the_message():
    q = ground(EXAMPLE, {"player": "tatum", "opponent": "knicks"}, TODAY)
    from app.chat.clock import parse_moment
    from app.chat.dates import resolve_dates
    assert parse_moment(q.game_clock, q.period).seconds == 70
    assert parse_moment(q.game_clock, q.period).period == 4
    assert resolve_dates(q.game_date, TODAY) == [datetime.date(2024, 12, 2)]
    assert q.call_type == "travel"


@pytest.mark.parametrize("message, field, returned, kept", [
    ("did tatem travel", "player", "Jayson Tatum", "tatem"),
    ("JT walked", "player", "Jayson Tatum", "jt"),
    ("against the sixers", "opponent", "76ers", "sixers"),
    ("vs the knicks", "opponent", "New York Knicks", "knicks"),
    ("did he travel", "player", "LeBron James", None),
    ("did tatum travel", "opponent", "Lakers", None),
])
def test_tidied_names_map_back_to_what_was_typed(message, field, returned, kept):
    assert getattr(ground(message, {field: returned}, TODAY), field) == kept


def test_seconds_left_is_not_a_three_second_violation():
    q = ground("JT walked with 3 seconds left in overtime", {"call_type": "3 seconds"}, TODAY)
    assert q.call_type == "travel"
    q = ground("was poeltl 3 seconds in the paint", {"call_type": "3 seconds"}, TODAY)
    assert q.call_type == "3 seconds"


@pytest.mark.parametrize("message, found", [
    ("did gobert carry vs the clippers", "gobert"),
    ("jalen brunson traveled", "jalen brunson"),
    ("JT walked", "jt"),
    ("was that on gobert?", "gobert"),
    ("did he carry the ball at 1:10", None),
    ("was that a travel in the celtics knicks game", None),
    ("did they love that call", None),
])
def test_a_missed_player_is_spotted(message, found):
    names = ["Rudy Gobert", "Jalen Brunson", "Jayson Tatum", "LaMelo Ball", "Kevin Love"]
    assert spot_player(message, names) == found


@pytest.mark.parametrize("message, fields", [
    ("was that a travel?", {"call_type": "travel"}),
    ("did he travel vs the knicks?", {"opponent": "knicks?"}),
    ("travel by tatum?", {"player": "tatum"}),
])
def test_a_trailing_question_mark_loses_nothing(message, fields):
    q = ground(message, fields, TODAY).model_dump(exclude_none=True)
    for field, value in fields.items():
        assert q[field] == value.strip("?")
    assert q["call_type"] == "travel"


def test_a_date_is_not_a_quarter():
    q = ground("tatum travel vs the knicks nov 2nd", {"player": "tatum"}, TODAY)
    assert q.period is None


@pytest.mark.parametrize("data", [None, [], "x"])
def test_non_object_extraction_is_an_error(data):
    with pytest.raises(LLMError):
        ground("x", data, TODAY)


# ---------- wording check ----------

ROW = CitedCall(
    l2m_call_id=7, game_id="g", game_label="Boston Celtics @ New York Knicks",
    game_date=TODAY, period="Q4", clock="1:08", call_type="Turnover: Double Dribble",
    call_rating="INC", ruling="incorrect non-call", committing="Jayson Tatum",
    disadvantaged="Knicks", link="/x",
    comment="Tatum (BOS) regains his dribble after ending it with two hands on the ball.")
FOUL = ROW.model_copy(update=dict(
    l2m_call_id=8, clock="0:30", call_type="Foul: Personal", call_rating="CC",
    ruling="correct call", committing="Jalen Brunson", disadvantaged="Jaylen Brown",
    comment="Brunson (NYK) wraps up Brown (BOS) to stop the clock."))
UNGRADED = FOUL.model_copy(update=dict(call_rating=None, ruling="reviewed but not graded"))


def _s(text, entry=1):
    return {f"entry_{entry}": text}


def test_faithful_wording_passes():
    texts, problem = check(_s(
        "At 1:08 Tatum was reviewed for a double dribble after ending it with two hands "
        "on the ball, and it was ruled an incorrect non-call"), [ROW])
    assert problem is None
    assert texts[0].endswith(".")


@pytest.mark.parametrize("text, problem", [
    ("At 1:10 Tatum regained his dribble, an incorrect non-call.", "clock"),
    ("Tatum regained his dribble, an incorrect non-call.", "clock"),
    ("At 1:08 Tatum regained his dribble 2 times, an incorrect non-call.", "number"),
    ("At 1:08 Tatum regained his dribble, a correct non-call.", "ruling"),
    ("At 1:08 Tatum regained his dribble.", "ruling"),
    ("At 1:08 Tatum regained his dribble, not an incorrect non-call.", "ruling"),
    ("At 1:08 Tatum regained his dribble, a blown one and an incorrect non-call.", "judgment"),
    ("At 1:08 Tatum beat Hart off the dribble, an incorrect non-call.", "name"),
    ("At 1:08 Scott Foster let Tatum go, an incorrect non-call.", "name"),
    ("At 1:08 Tatum traveled, an incorrect non-call.", "call_type"),
    ("At 1:08 Tatum was reviewed, an incorrect non-call.", "vague"),
    ("At 1:08 Tatum had a double dribble but released the ball before his pivot "
     "foot touched the floor, an incorrect non-call.", "unsupported"),
])
def test_unsupported_wording_is_rejected(text, problem):
    assert check(_s(text), [ROW]) == ([], problem)


@pytest.mark.parametrize("text, problem", [
    ("At 0:30 Brunson fouled Brown to stop the clock, a correct call.", None),
    ("At 0:30 Brown wraps up Brunson to stop the clock, a correct call.", "roles"),
    ("At 0:30 Brunson was wrapped up by Brown, a correct call.", "roles"),
])
def test_roles_cannot_be_swapped(text, problem):
    assert check(_s(text), [FOUL])[1] == problem


def test_ungraded_row_cannot_gain_a_ruling():
    assert check(_s("At 0:30 Brunson wraps up Brown, a correct call."), [UNGRADED])[1] == "ruling"


@pytest.mark.parametrize("data, problem", [
    (None, "bad_shape"), ([], "bad_shape"), ({}, "missing_entry"),
    ({"entry_1": ""}, "missing_entry"), ({"entry_1": 5}, "missing_entry"),
    ({"entry_1": "x" * 501}, "too_long"),
])
def test_bad_structure_is_rejected(data, problem):
    assert check(data, [ROW, FOUL])[1] == problem


def test_every_row_must_be_described():
    good = _s("At 1:08 Tatum had a double dribble, an incorrect non-call.")
    assert check(good, [ROW])[1] is None
    assert check(good, [ROW, FOUL])[1] == "missing_entry"


# ---------- conversation ----------

def test_full_turn_uses_verified_wording(seeded):
    llm = Scripted(EXAMPLE_FIELDS, None)
    def reply(**kw):
        llm.prompts.append(kw["prompt"])
        if len(llm.prompts) == 1:
            return LLMResult(EXAMPLE_FIELDS, "m", 100, 20)
        assert "entry_1" in kw["schema"]["required"]
        return LLMResult(_s("At 1:08 Tatum had a double dribble, an incorrect non-call."), "m", 100, 20)
    llm.complete_json = reply
    out, usage = chat(seeded, llm, ChatIn(message=EXAMPLE), today=TODAY)
    assert out.outcome == "different_violation"
    assert "no travel involving Jayson Tatum" in out.text   # template lead
    assert "At 1:08 Tatum had a double dribble" in out.text
    assert usage.wording == "llm" and usage.input_tokens == 200


@pytest.mark.parametrize("second, state", [
    (_s("Tatum definitely traveled."), "rejected"), (LLMError("quota"), "failed"),
])
def test_bad_wording_falls_back_to_the_template(seeded, second, state):
    out, usage = chat(seeded, Scripted(EXAMPLE_FIELDS, second),
                      ChatIn(message=EXAMPLE), today=TODAY)
    assert usage.wording == state
    assert "definitely" not in out.text
    assert "ruled an incorrect non-call" in out.text


def test_wording_off_makes_one_llm_call(seeded, monkeypatch):
    monkeypatch.setattr(settings, "chat_llm_wording", False)
    llm = Scripted(EXAMPLE_FIELDS)
    out, usage = chat(seeded, llm, ChatIn(message=EXAMPLE), today=TODAY)
    assert len(llm.prompts) == 1 and usage.wording == "template"
    assert "Double Dribble at 1:08" in out.text


def test_clarify_then_tap_an_option(seeded):
    msg = "did tatum travel vs the knicks at 1:10 in the 4th"
    fields = {**EXAMPLE_FIELDS, "game_date": "", "game_clock": "1:10"}
    first, _ = chat(seeded, Scripted(fields), ChatIn(message=msg), today=TODAY)
    assert first.outcome == "needs_clarification" and first.state.awaiting_reply
    pick = next(o for o in first.options if "Dec 2" in o.label)
    # No extraction reply scripted: tapping an option must not need one.
    second, _ = chat(seeded, Scripted(LLMError("wording only")),
                     ChatIn(message=pick.label, state=first.state, choice=pick.choice),
                     today=TODAY)
    assert second.outcome == "different_violation"


def test_clarify_then_type_the_answer(seeded):
    fields = {**EXAMPLE_FIELDS, "game_date": "", "game_clock": "1:10"}
    first, _ = chat(seeded, Scripted(fields),
                    ChatIn(message="did tatum travel vs the knicks at 1:10 in the 4th"),
                    today=TODAY)
    llm = Scripted({"game_date": "dec 2"}, LLMError("x"))
    second, _ = chat(seeded, llm, ChatIn(message="dec 2", state=first.state), today=TODAY)
    assert second.outcome == "different_violation"
    assert "Which game do you mean?" in llm.prompts[0]


def test_follow_up_keeps_the_game_and_new_game_starts_over(seeded):
    first, _ = chat(seeded, Scripted(EXAMPLE_FIELDS, LLMError("x")),
                    ChatIn(message=EXAMPLE), today=TODAY)
    second, _ = chat(seeded, Scripted({"game_clock": "0:41"}, LLMError("x")),
                     ChatIn(message="what about at 0:41", state=first.state), today=TODAY)
    assert second.outcome == "exact_match" and second.game_id == first.game_id
    third, _ = chat(seeded, Scripted({"player": "gobert", "opponent": "clippers",
                                      "game_date": "nov 29"}),
                    ChatIn(message="gobert vs the clippers nov 29 carry", state=first.state),
                    today=TODAY)
    assert third.game_id == "0022400044"


CHIPOTLE = "what are the meat options at chipotle"


@pytest.mark.parametrize("fields", [
    {}, {"opponent": "chipotle"}, {"player": "meat options", "call_type": "options"},
])
def test_off_topic_does_not_repeat_the_last_answer(seeded, fields):
    first, _ = chat(seeded, Scripted(EXAMPLE_FIELDS, LLMError("x")),
                    ChatIn(message=EXAMPLE), today=TODAY)
    out, _ = chat(seeded, Scripted(fields),
                  ChatIn(message=CHIPOTLE, state=first.state), today=TODAY)
    assert out.reason == "off_topic" and not out.citations
    assert "Tatum (BOS)" not in out.text
    # The conversation is still there to come back to.
    after, _ = chat(seeded, Scripted({"game_clock": "0:41"}, LLMError("x")),
                    ChatIn(message="what about at 0:41", state=out.state), today=TODAY)
    assert after.outcome == "exact_match"


def test_off_topic_as_the_first_message(seeded):
    out, _ = chat(seeded, Scripted({}), ChatIn(message=CHIPOTLE), today=TODAY)
    assert out.reason == "off_topic"


def test_off_topic_reply_to_a_question_asks_it_again(seeded):
    first, _ = chat(seeded, Scripted({**EXAMPLE_FIELDS, "game_date": ""}),
                    ChatIn(message="did tatum travel vs the knicks at 1:10 in the 4th"),
                    today=TODAY)
    out, _ = chat(seeded, Scripted({}), ChatIn(message=CHIPOTLE, state=first.state),
                  today=TODAY)
    assert "Which game do you mean?" in out.text
    assert out.options == first.options and out.state.awaiting_reply


def test_vague_but_on_topic_is_not_brushed_off(seeded):
    out, _ = chat(seeded, Scripted({"call_type": "bad call"}),
                  ChatIn(message="was that a bad call"), today=TODAY)
    assert out.reason != "off_topic"


def test_related_plays_only_when_nothing_matched(seeded):
    from scripts.embed_l2m_calls import embed_missing
    embed_missing(seeded, HashEmbedder())
    out, _ = chat(seeded, Scripted(dict(player="gobert", opponent="clippers",
                                        game_date="nov 29", call_type="carry")),
                  ChatIn(message="did gobert carry vs the clippers nov 29"),
                  today=TODAY, embedder=HashEmbedder())
    assert out.outcome == "not_reviewed" and out.related
    assert not {c.l2m_call_id for c in out.related} & {c.l2m_call_id for c in out.citations}


# ---------- adapters ----------

class _Response(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def test_ollama_request(monkeypatch):
    sent = {}
    def urlopen(req, timeout):
        sent.update(json.loads(req.data))
        return _Response(json.dumps({"response": '{"a": "b"}', "model": "m",
                                     "prompt_eval_count": 11, "eval_count": 3}).encode())
    monkeypatch.setattr(ollama_client.urllib.request, "urlopen", urlopen)
    from app.llm.ollama import OllamaProvider
    r = OllamaProvider().complete_json(system="s", prompt="p", schema={"type": "object"}, max_tokens=5)
    assert (r.data, r.input_tokens, r.output_tokens) == ({"a": "b"}, 11, 3)
    assert sent["format"] == {"type": "object"}


def test_gemini_request_and_errors(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    seen = {}
    def ok(req, timeout):
        seen.update(url=req.full_url, headers=dict(req.header_items()), body=json.loads(req.data))
        return _Response(json.dumps({
            "candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2,
                              "thoughtsTokenCount": 4}}).encode())
    monkeypatch.setattr(gemini.urllib.request, "urlopen", ok)
    p = gemini.GeminiProvider()
    r = p.complete_json(system="s", prompt="p", schema={"type": "object"}, max_tokens=5)
    assert (r.data, r.input_tokens, r.output_tokens) == ({"a": 1}, 9, 6)
    assert "test-key" not in seen["url"]
    assert seen["headers"]["X-goog-api-key"] == "test-key"

    def quota(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "x", {}, io.BytesIO(b"quota"))
    monkeypatch.setattr(gemini.urllib.request, "urlopen", quota)
    with pytest.raises(LLMError, match="429"):
        p.complete_json(system="s", prompt="p", schema={}, max_tokens=5)
    # Blocked response: no candidates.
    monkeypatch.setattr(gemini.urllib.request, "urlopen", lambda req, timeout: _Response(b"{}"))
    with pytest.raises(LLMError):
        p.complete_json(system="s", prompt="p", schema={}, max_tokens=5)


def test_gemini_without_a_key(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", None)
    with pytest.raises(LLMError):
        gemini.GeminiProvider()


# ---------- HTTP ----------

@pytest.fixture
def api(client, seeded, monkeypatch):
    """/chat against the fixture data, with a scripted provider."""
    main.app.dependency_overrides[get_db] = lambda: seeded
    monkeypatch.setattr(main, "_chat_embedder", lambda: None)
    monkeypatch.setattr(main, "_user_today", lambda tz: TODAY)
    def use(*replies):
        monkeypatch.setattr(main, "get_provider", lambda: Scripted(*replies))
        return client
    yield use
    main.app.dependency_overrides.clear()


def test_post_chat_answers_and_logs(api, seeded):
    before = seeded.scalar(select(func.count()).select_from(ChatQueryLog))
    r = api(EXAMPLE_FIELDS, LLMError("x")).post("/chat", json={"message": EXAMPLE})
    assert r.status_code == 200, r.text
    assert r.json()["citations"][0]["clock"] == "1:08"
    row = seeded.scalars(select(ChatQueryLog).order_by(ChatQueryLog.id.desc())).first()
    assert seeded.scalar(select(func.count()).select_from(ChatQueryLog)) == before + 1
    assert (row.outcome, row.wording, row.input_tokens) == ("different_violation", "failed", 100)


def test_post_chat_llm_down_is_503(api):
    r = api(LLMError("connection refused at 10.0.0.1")).post("/chat", json={"message": "hi"})
    assert r.status_code == 503
    assert "10.0.0.1" not in r.text


@pytest.mark.parametrize("body", [
    {}, {"message": "   "}, {"message": "x" * 501}, {"message": "x", "sql": "1"},
    {"message": "x", "state": {"query": {"player": "x" * 200}}},
])
def test_post_chat_rejects_bad_input(api, body):
    assert api().post("/chat", json=body).status_code == 422


def test_post_chat_burst_limit(api):
    c = api(*[LLMError("x")] * 20)
    codes = [c.post("/chat", json={"message": "hi"}).status_code for _ in range(11)]
    assert codes == [503] * 10 + [429]


def test_forged_state_cannot_reach_hidden_games(api):
    state = ChatState(query=ParsedQuery(player="tatum", game_clock="1:10", period="4th"),
                      choices=Choices(game_id="0012499005"))
    r = api().post("/chat", json={"message": "x", "state": state.model_dump(),
                                  "choice": {"period": 4}})
    assert r.status_code == 200
    assert r.json()["outcome"] == "needs_clarification"


def test_get_game_l2m(api):
    c = api()
    body = c.get("/games/0022400044/l2m").json()
    assert body["status"] == "report" and len(body["calls"]) == 17
    assert body["calls"][0]["clock"] == "2:00"
    assert "&apos;" not in json.dumps(body)
    assert c.get("/games/0022499002/l2m").json() == {"status": "no_report", "calls": []}
    assert c.get("/games/0022499004/l2m").json() == {"status": "unknown", "calls": []}
    assert c.get("/games/0012499005/l2m").status_code == 404
    assert c.get("/games/nope/l2m").status_code == 404


def test_unknown_timezone_falls_back():
    assert isinstance(main._user_today("Not/AZone"), datetime.date)
    assert isinstance(main._user_today("../../etc/passwd"), datetime.date)
