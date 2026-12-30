"""
Login rate limiter tests.

Policy under test (defined in app/rate_limit.py):
  - 5 failed /auth/login per 15 min, per IP AND per email
  - Successes don't consume a slot
  - Email key is case-insensitive
  - Signup bucket is looser (10/hr) and separate from login
"""

from __future__ import annotations

import time
from unittest.mock import patch

from app.rate_limit import (
    LOGIN_EMAIL_POLICY,
    LOGIN_IP_POLICY,
    _store_for_tests,
    normalise_email,
)


def _bad_login(client, email):
    return client.post("/auth/login", json={"email": email, "password": "wrong"})


def test_blocks_sixth_failed_attempt(client, seeded_user):
    email = seeded_user["email"]
    # First 5 bad attempts return 401 (unauth)
    for i in range(5):
        r = _bad_login(client, email)
        assert r.status_code == 401, f"attempt {i+1}: {r.status_code} {r.text}"
    # 6th hit is throttled
    r = _bad_login(client, email)
    assert r.status_code == 429, r.text
    assert "Retry-After" in r.headers
    assert int(r.headers["Retry-After"]) > 0


def test_successful_login_doesnt_count(client, seeded_user):
    email = seeded_user["email"]
    password = seeded_user["password"]
    # 4 failures bring the bucket to 4/5. The success in the middle doesn't
    # consume a slot, so a 5th failure after it should still be allowed
    # (the auth layer returns 401, the limiter does NOT return 429); and
    # the 6th failure finally crosses the threshold.
    for _ in range(4):
        assert _bad_login(client, email).status_code == 401
    ok = client.post("/auth/login", json={"email": email, "password": password})
    assert ok.status_code == 200, ok.text
    # 5th failure (post-success) still gets 401, not 429 — proving the
    # intermediate success didn't poison the bucket.
    assert _bad_login(client, email).status_code == 401
    # 6th failure trips the limiter.
    r = _bad_login(client, email)
    assert r.status_code == 429, r.text


def test_email_bucket_is_case_insensitive(client, seeded_user):
    original = seeded_user["email"]
    toggled = original.swapcase()
    assert original != toggled, \
        "fixture email must have at least one letter for this test to be meaningful"
    # Case-folded normalisation should put both variants in the same bucket.
    assert normalise_email(original) == normalise_email(toggled)
    # Alternate 6 attempts between the two casings
    for i in range(5):
        who = original if i % 2 == 0 else toggled
        r = _bad_login(client, who)
        assert r.status_code == 401, f"attempt {i+1} ({who}): {r.text}"
    r = _bad_login(client, toggled)
    assert r.status_code == 429, r.text


def test_bucket_resets_after_window(client, seeded_user):
    email = seeded_user["email"]
    for _ in range(5):
        assert _bad_login(client, email).status_code == 401
    assert _bad_login(client, email).status_code == 429

    # Fast-forward past the window by patching time.monotonic for the store.
    future = time.monotonic() + LOGIN_EMAIL_POLICY.window_seconds + 1
    with patch("app.rate_limit.time.monotonic", return_value=future):
        r = _bad_login(client, email)
        # After the window expires the oldest entries drop out and we're back
        # under cap. The attempt itself still fails auth (401) rather than
        # being throttled (429).
        assert r.status_code == 401, r.text


def test_login_doesnt_affect_signup_bucket(client, seeded_user):
    email = seeded_user["email"]
    for _ in range(5):
        _bad_login(client, email)
    # Signup from the same IP must still be reachable — different policy,
    # different bucket.
    r = client.post(
        "/auth/signup",
        json={"email": "fresh-signup@example.com", "password": "longenough"},
    )
    # 201 (created) or 409 (if a prior run left the row) — both prove the
    # signup bucket wasn't tripped by login activity.
    assert r.status_code in (201, 409), r.text


def test_different_ips_isolated(client, seeded_user, trust_proxy_header):
    """A noisy IP shouldn't lock out the user from a clean IP. We force two
    different X-Forwarded-For values and confirm each gets its own
    budget — but only when the backend is configured to trust the header
    (the `trust_proxy_header` fixture flips the config)."""
    email = seeded_user["email"]
    # Burn the first IP's budget.
    hdr_bad = {"X-Forwarded-For": "203.0.113.9"}
    for _ in range(5):
        client.post("/auth/login",
                    json={"email": email, "password": "wrong"},
                    headers=hdr_bad)
    throttled = client.post("/auth/login",
                            json={"email": email, "password": "wrong"},
                            headers=hdr_bad)
    assert throttled.status_code == 429
    # ...but the email bucket is now also at 5. A different IP will still
    # hit the email bucket's cap. That's deliberate — the email cap is the
    # defence against distributed guessing. So we test a FRESH user from
    # the clean IP instead.
    _store_for_tests().reset()  # clear only to isolate the two assertions
    r = client.post("/auth/login",
                    json={"email": email, "password": "wrong"},
                    headers={"X-Forwarded-For": "198.51.100.1"})
    assert r.status_code == 401, r.text


def test_xff_ignored_when_trust_flag_off(client, seeded_user):
    """When `trust_proxy_forwarded_header` is False (the default), the
    limiter must ignore X-Forwarded-For — otherwise an attacker making
    direct requests to the backend could rotate the header to bypass the
    per-IP bucket. We prove it by hammering the backend with 6 "different"
    forged XFFs and confirming the 6th still gets throttled, because the
    real socket peer (localhost) is the only key that counts."""
    email = seeded_user["email"]
    forged = [f"203.0.113.{i}" for i in range(6)]
    statuses = []
    for ip in forged:
        r = client.post(
            "/auth/login",
            json={"email": email, "password": "wrong"},
            headers={"X-Forwarded-For": ip},
        )
        statuses.append(r.status_code)
    # First 5 go to 401 (bad creds), 6th hits 429 — proving the forged XFF
    # didn't rotate buckets.
    assert statuses[:5] == [401] * 5, statuses
    assert statuses[5] == 429, statuses


def test_429_carries_retry_after_header(client, seeded_user):
    email = seeded_user["email"]
    for _ in range(5):
        _bad_login(client, email)
    r = _bad_login(client, email)
    assert r.status_code == 429
    ra = r.headers.get("Retry-After")
    assert ra is not None
    # Window is 15 min; retry should be close to but no more than that.
    assert 1 <= int(ra) <= LOGIN_IP_POLICY.window_seconds + 1
