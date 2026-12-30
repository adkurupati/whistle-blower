"""Entity matching: misspellings, nicknames, ambiguity, and refusing to guess."""

from __future__ import annotations

import pytest
from nba_api.stats.static import players as nba_players
from nba_api.stats.static import teams as nba_teams
from pydantic import ValidationError

from app.chat.aliases import (
    CALL_FAMILIES, PLAYER_NICKNAMES, TEAMS, family_matches,
)
from app.chat.resolve import match_call_type, match_players, match_teams
from app.chat.schemas import ParsedQuery
from app.l2m_text import fold, match_player_id, mentions

POOL = {
    1: "Jayson Tatum", 2: "Jaylen Brown", 3: "Jalen Brunson", 4: "Nikola Jokić",
    5: "Giannis Antetokounmpo", 6: "Jalen Williams", 7: "Jaylin Williams",
    8: "Shai Gilgeous-Alexander", 9: "Kevin Porter Jr.", 10: "Michael Porter Jr.",
    11: "De'Aaron Fox", 12: "Nicolas Batum", 13: "Stephen Curry", 14: "Seth Curry",
    15: "Karl-Anthony Towns", 16: "Luka Dončić",
}


@pytest.mark.parametrize("text, ids", [
    ("Jayson Tatum", [1]), ("tatum", [1]), ("tatem", [1]), ("JT", [1]),
    ("jason tatum", [1]), ("jokic", [4]), ("jokich", [4]), ("joker", [4]),
    ("doncic", [16]), ("luka", [16]), ("yannis", [5]), ("sga", [8]),
    ("gilgeous-alexander", [8]), ("deaaron fox", [11]), ("brunsen", [3]),
    ("steph", [13]), ("KAT", [15]), ("kevin porter", [9]),
    # Ambiguous: all of them come back, so the resolver has to ask.
    ("jb", [2, 3]), ("williams", [6, 7]), ("porter", [9, 10]), ("curry", [13, 14]),
    # Nobody.
    ("wembanyama", []), ("xq", []), ("", []),
])
def test_match_players(text, ids):
    assert sorted(match_players(text, POOL)) == ids


@pytest.mark.parametrize("text, codes", [
    ("celts", ["BOS"]), ("the Knicks", ["NYK"]), ("nicks", ["NYK"]),
    ("sixers", ["PHI"]), ("Boston Celtics", ["BOS"]), ("LA Clippers", ["LAC"]),
    ("okc", ["OKC"]), ("sacremento", ["SAC"]), ("blazers", ["POR"]),
    ("timberwolfs", ["MIN"]), ("dubs", ["GSW"]), ("LA", ["LAC", "LAL"]),
    ("flyers", []), ("", []),
])
def test_match_teams(text, codes):
    assert sorted(TEAMS[t].tricode for t in match_teams(text)) == codes


@pytest.mark.parametrize("text, key", [
    ("travelling", "traveling"), ("walked", "traveling"), ("travle", "traveling"),
    ("an obvious travel", "traveling"), ("carry", "palming"),
    ("double dribble", "double_dribble"), ("dubble dribble", "double_dribble"),
    ("moving screen", "offensive_foul"), ("defensive 3 seconds", "defensive_three"),
    ("shooting foul", "shooting_foul"), ("hacked", "foul"), ("goal tending", "goaltending"),
])
def test_match_call_type(text, key):
    family, understood = match_call_type(text)
    assert understood and family is not None and family.key == key


def test_generic_and_unknown_call_types():
    assert match_call_type("bad call") == (None, True)
    assert match_call_type(None) == (None, True)
    assert match_call_type("zorble") == (None, False)


# Every call_type string seen in real data on file, and the family that owns it.
@pytest.mark.parametrize("call_type, key", [
    ("Turnover: Traveling", "traveling"), ("Turnover: Palming", "palming"),
    ("Turnover: 3 Second Violation", "three_seconds"),
    ("Foul: Defense 3 Second", "defensive_three"),
    ("Turnover: Stepped out of Bounds", "out_of_bounds"),
    ("Turnover: Lost Ball Out of Bounds", "out_of_bounds"),
    ("Stoppage: Out-of-Bounds", "out_of_bounds"),
    ("Foul: Personal", "foul"), ("Foul: Shooting", "shooting_foul"),
    ("Foul: Offensive", "offensive_foul"), ("Foul: Loose Ball", "loose_ball_foul"),
    ("Foul: Technical", "technical"),
])
def test_families_cover_known_call_types(call_type, key):
    assert family_matches(next(f for f in CALL_FAMILIES if f.key == key), call_type)


def test_defensive_three_seconds_is_not_just_a_foul():
    foul = next(f for f in CALL_FAMILIES if f.key == "foul")
    assert not family_matches(foul, "Foul: Defense 3 Second")


def test_team_ids_match_the_nba():
    official = {t["id"]: (t["nickname"], t["abbreviation"]) for t in nba_teams.get_teams()}
    assert {i: (t.nickname, t.tricode) for i, t in TEAMS.items()} == official


def test_nicknames_point_at_real_players():
    real = {fold(p["full_name"]) for p in nba_players.get_players()}
    missing = {n for names in PLAYER_NICKNAMES.values() for n in names
               if fold(n) not in real}
    assert not missing


def test_l2m_lost_accents_still_link():
    # Raw spellings as they appear in the feed, names as nba_api has them.
    roster = {4: "Nikola Jokić", 16: "Luka Dončić", 20: "Jakob Poeltl",
              21: "Dennis Schröder", 22: "Vít Krejčí", 23: "Jimmy Butler III",
              24: "Brandon Boston", 25: "Joel Embiid"}
    for raw, pid in [("Nikola Jokic", 4), ("Luka Doncic", 16), ("Jakob P?ltl", 20),
                     ("Dennis Schr?der", 21), ("V?t Krejc?", 22), ("Jimmy Butler", 23),
                     ("Brandon Boston Jr.", 24), ("Joel Embiid", 25)]:
        assert match_player_id(raw, roster) == pid, raw
    assert match_player_id("Raptors", roster) is None
    assert match_player_id("", roster) is None


def test_l2m_name_matching_two_players_links_neither():
    assert match_player_id("Jal?n Williams", {1: "Jalen Williams", 2: "Jalin Williams"}) is None


def test_mentions_is_whole_word():
    assert mentions("Joki? (DEN) sets a screen", "jokic")
    assert mentions("P?ltl (TOR) is in the paint", "poeltl")
    assert mentions("Porter Jr.'s (LAC) arm", "porter")
    assert not mentions("Greenberg (LAC) screens", "green")


def test_parsed_query_rejects_extra_and_oversized_fields():
    with pytest.raises(ValidationError):
        ParsedQuery(player="Tatum", sql="drop table games")
    with pytest.raises(ValidationError):
        ParsedQuery(player="x" * 200)
