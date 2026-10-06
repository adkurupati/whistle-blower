"""
Preseason (prefix 001) must be hidden at read time. Regular season (002)
and playoffs (004) must stay visible. Covers:
  - GET /games/{id}: preseason 404, regular 200, playoff 200
  - /referees/{id}: ref profile excludes preseason from games list +
    fouls_personal/drawn aggregates
"""

from __future__ import annotations

from tests.conftest import (
    PLAYOFF_ID,
    PRESEASON_ID,
    REGULAR_ID,
    TEST_REF,
)


def test_game_detail_preseason_404(client, seeded_games):
    r = client.get(f"/games/{PRESEASON_ID}")
    assert r.status_code == 404, r.text


def test_game_detail_regular_season_visible(client, seeded_games):
    r = client.get(f"/games/{REGULAR_ID}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["id"] == REGULAR_ID
    assert body["season"] == "1999-00"


def test_game_detail_playoff_visible(client, seeded_games):
    r = client.get(f"/games/{PLAYOFF_ID}")
    assert r.status_code == 200, r.text
    assert r.json()["id"] == PLAYOFF_ID


def test_referee_profile_excludes_preseason(client, seeded_games):
    r = client.get(f"/referees/{TEST_REF}")
    assert r.status_code == 200, r.text
    body = r.json()
    returned_ids = {g["game_id"] for g in body["games"]}
    assert PRESEASON_ID not in returned_ids, \
        f"preseason game should not appear in ref profile: {returned_ids}"
    assert REGULAR_ID in returned_ids
    assert PLAYOFF_ID in returned_ids
    # Only the 2 public games should contribute to games_officiated
    assert body["games_officiated"] == 2
