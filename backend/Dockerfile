# Single image used by three containers in prod compose: the API (uvicorn),
# the scheduler (daily_ingest.py), and ad-hoc exec'd commands (alembic,
# pytest). Keep ML deps OUT — see requirements-ml.txt for the reasoning.

FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Minimal OS deps: libpq for psycopg2, tzdata so the scheduler's
# America/Los_Angeles computation is correct inside the container, curl
# for the backend healthcheck. No build-essential — we rely on wheels.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libpq5 tzdata curl \
 && rm -rf /var/lib/apt/lists/*

# Non-root runtime user. All app files and the install path end up owned by
# this user so a compromised process can't rewrite its own code. We also
# pre-create /app/logs (daily_ingest.py writes a log file per run) with the
# right ownership, because the scheduler container writes to it at runtime.
RUN groupadd --system app && useradd --system --gid app --home /app app \
 && mkdir -p /app /app/logs \
 && chown -R app:app /app
WORKDIR /app

# ---- deps layer (cached independently of source) ----
COPY --chown=app:app requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# ---- app source ----
# .dockerignore keeps .env*, data/, logs/, .venv/, __pycache__/, tests/data etc
# OUT of the context; everything that lands here is checked-in code.
COPY --chown=app:app . /app

USER app

EXPOSE 8000

# Default command runs the API; the scheduler container overrides CMD.
# ONE worker — the in-process rate limiter (app/rate_limit.py) stores
# state in a per-process dict. If you ever bump --workers above 1, each
# worker will have its own counter and the published limit becomes
# N × what it says on the tin. See the comment at the top of
# app/rate_limit.py for the Postgres upgrade path.
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", \
     "--proxy-headers", \
     "--forwarded-allow-ips", "*"]
