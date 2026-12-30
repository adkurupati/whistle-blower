"""
In-process rate limiter for auth endpoints.

Scope
-----
Login: 5 failed attempts per 15 minutes per IP AND 5 per 15 minutes per
email. Successful logins do not consume a slot; only authentication
failures (and the explicit limit check itself) count against the budget.
Signup: a looser bucket, 10 per hour per IP, to deter mass-signup abuse
without punishing legitimate repeat typos.

Returns a 429 with a `Retry-After` header (seconds until the oldest
failure in the window expires). The budget is per (route, key) so a
noisy signup client doesn't block logins and vice versa.

Known limitation, deliberately in-process
-----------------------------------------
State is a per-process Python dict. If the app is ever run with >1
worker (gunicorn/uvicorn with --workers >1, or multiple ASGI replicas),
each process has its own counter, so a determined attacker could hammer
~N_workers x the limit in aggregate. This is fine today because the
deploy target is a single-replica container; the Open Items section of
the spec explicitly rules out Redis for this and says Postgres is the
upgrade path.

Upgrade path when it's time to scale:
  CREATE TABLE auth_failures (
      route TEXT NOT NULL,
      key TEXT NOT NULL,          -- IP or normalised email
      occurred_at TIMESTAMPTZ NOT NULL DEFAULT now(),
      INDEX (route, key, occurred_at)
  );
and replace _InProcessBuckets with a shared Postgres-backed implementation
behind the same `attempt_or_429` interface. No endpoint changes needed.

Email key normalisation
-----------------------
Keys for email buckets are casefold-normalised. Someone trying to bypass
the limit by alternating `User@Example.com` and `user@example.com` lands
on the same bucket.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional

from fastapi import HTTPException, Request, status


# ---- bucket config ----

@dataclass(frozen=True)
class LimitPolicy:
    name: str
    max_attempts: int
    window_seconds: int


LOGIN_IP_POLICY = LimitPolicy("login_ip", max_attempts=5, window_seconds=15 * 60)
LOGIN_EMAIL_POLICY = LimitPolicy("login_email", max_attempts=5, window_seconds=15 * 60)
SIGNUP_IP_POLICY = LimitPolicy("signup_ip", max_attempts=10, window_seconds=60 * 60)
# /chat is public and every message costs LLM time or quota.
CHAT_BURST_POLICY = LimitPolicy("chat_burst", max_attempts=10, window_seconds=60)
CHAT_IP_POLICY = LimitPolicy("chat_ip", max_attempts=60, window_seconds=24 * 60 * 60)


# ---- backing store ----

class _InProcessBuckets:
    """Per-key sliding window of failure timestamps. Thread-safe for the
    single-process case (FastAPI's event loop + threadpool). Not shared
    across workers — see module docstring."""

    def __init__(self) -> None:
        self._buckets: dict[tuple[str, str], Deque[float]] = {}
        self._lock = threading.Lock()

    def _prune(self, dq: Deque[float], now: float, window: int) -> None:
        cutoff = now - window
        while dq and dq[0] < cutoff:
            dq.popleft()

    def check(self, policy: LimitPolicy, key: str, now: Optional[float] = None
              ) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds). Doesn't record anything."""
        now = time.monotonic() if now is None else now
        with self._lock:
            dq = self._buckets.get((policy.name, key))
            if dq is None:
                return True, 0
            self._prune(dq, now, policy.window_seconds)
            if len(dq) >= policy.max_attempts:
                retry = int(policy.window_seconds - (now - dq[0])) + 1
                return False, max(retry, 1)
            return True, 0

    def record_failure(self, policy: LimitPolicy, key: str,
                       now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            dq = self._buckets.setdefault((policy.name, key), deque())
            self._prune(dq, now, policy.window_seconds)
            dq.append(now)

    def reset(self) -> None:
        """Test helper — wipe all buckets."""
        with self._lock:
            self._buckets.clear()


_store = _InProcessBuckets()


def reset_for_tests() -> None:
    """Pytest-only hook. Clears the in-process bucket state."""
    _store.reset()


# ---- key extraction ----

def client_ip(request: Request) -> str:
    """Best-effort client IP.

    Only reads X-Forwarded-For when `settings.trust_proxy_forwarded_header`
    is True — set it to True ONLY when the backend sits behind a reverse
    proxy that OVERWRITES (not appends to) the X-Forwarded-For header with
    the real client IP, so an attacker can't spoof the value by setting the
    header on their inbound request. The prod compose nginx config does
    exactly this. Any other deployment shape (local dev, direct exposure)
    leaves this flag False and we use the TCP peer address, which the
    attacker cannot forge."""
    from app.config import settings

    if settings.trust_proxy_forwarded_header:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            return xff.split(",")[0].strip()
    client = request.client
    return client.host if client else "unknown"


def normalise_email(email: str) -> str:
    """Casefold + strip so case tricks (`User@Example.com` vs
    `user@example.com`) resolve to one bucket."""
    return email.strip().casefold()


# ---- the two public hooks the endpoints use ----

def enforce_login_pre(request: Request, email: str) -> None:
    """Call BEFORE verifying credentials. Raises 429 if either the IP or the
    email bucket is already at the cap; otherwise returns quietly. Does NOT
    consume a slot."""
    ip = client_ip(request)
    email_key = normalise_email(email)
    for policy, key in (
        (LOGIN_IP_POLICY, ip),
        (LOGIN_EMAIL_POLICY, email_key),
    ):
        allowed, retry = _store.check(policy, key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="too many login attempts; try again later",
                headers={"Retry-After": str(retry)},
            )


def record_login_failure(request: Request, email: str) -> None:
    """Call ONLY on auth failure. Successful logins don't touch the
    counter, so a legitimate user on a shared IP isn't blocked by someone
    else's typos."""
    _store.record_failure(LOGIN_IP_POLICY, client_ip(request))
    _store.record_failure(LOGIN_EMAIL_POLICY, normalise_email(email))


def enforce_signup_pre(request: Request) -> None:
    """IP-only bucket for signup. Looser cap and longer window than login
    (10/hour vs 5/15min) because signup legitimately happens at most a
    handful of times per user per lifetime."""
    allowed, retry = _store.check(SIGNUP_IP_POLICY, client_ip(request))
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="too many signup attempts; try again later",
            headers={"Retry-After": str(retry)},
        )


def record_signup_attempt(request: Request) -> None:
    """Call on every signup attempt — success and failure both. Unlike
    login, signups are rare enough that successes should count too (so a
    script creating many accounts gets throttled)."""
    _store.record_failure(SIGNUP_IP_POLICY, client_ip(request))


def enforce_chat(request: Request) -> None:
    """Per-IP burst and daily caps, plus one daily ceiling shared by everyone
    (settings.chat_daily_limit) so a crowd can't drain the LLM quota either.
    Checks and records in one step: every accepted message counts."""
    from app.config import settings

    ip = client_ip(request)
    everyone = LimitPolicy("chat_all", settings.chat_daily_limit, 24 * 60 * 60)
    limits = ((CHAT_BURST_POLICY, ip), (CHAT_IP_POLICY, ip), (everyone, "all"))
    for policy, key in limits:
        allowed, retry = _store.check(policy, key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=("too many messages; wait a minute and try again"
                        if policy is CHAT_BURST_POLICY
                        else "RefereeAI has reached its limit for today"),
                headers={"Retry-After": str(retry)},
            )
    for policy, key in limits:
        _store.record_failure(policy, key)


# ---- test-only inspection ----

def _store_for_tests() -> _InProcessBuckets:
    return _store
