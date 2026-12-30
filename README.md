# WhistleBlower

A dashboard tracking NBA referee accuracy and controversy. Every referee gets three scores: an **Official Score** (computed from the NBA's own Last Two Minute Reports), an **Audience Score** (community per-game voting), and an **AI Verdict** (an LLM + RAG system that reads social discussion about a play and synthesizes a judgment — correct, controversial, or wrong — validated against official rulings wherever the two overlap).

## Status

Early build. See Roadmap below for what's done vs. in progress.

## Why this exists

Existing NBA referee stats sites (NBAstuffer, RefMetrics) report accuracy from official data. Existing AI sports tools generally don't validate their output against ground truth. This project does both: an LLM-driven verdict system that's actually checked against the NBA's own officiating reports where they overlap, instead of an unvalidated black box.

## Tech Stack

- **Backend**: Python, FastAPI
- **Frontend**: React (Vite)
- **Database**: PostgreSQL
- **Vector DB**: Qdrant (self-hosted)
- **LLM**: Ollama (local)
- **Agent tooling**: MCP
- **ML**: PyTorch (discussion triage classifier)
- **Deployment**: Docker, AWS free tier

## Architecture

```
 ┌─────────────┐      ┌──────────────┐      ┌─────────────┐
 │   React     │◄────►│   FastAPI    │◄────►│  PostgreSQL │
 │  (frontend) │      │  (backend)   │      │  (primary)  │
 └─────────────┘      └──────┬───────┘      └─────────────┘
                             │
                    ┌────────┴────────┐
                    ▼                 ▼
               ┌────────┐        ┌──────────┐
               │ Qdrant │        │  Ollama  │
               │(vector)│        │  (LLM)   │
               └────────┘        └──────────┘
```

Data sources: NBA Last Two Minute Reports, `nba_api` (box scores, officiating assignments), YouTube Data API (comments on game-recap/controversy-reaction videos — chosen over Reddit, which gates ML-training use behind a manual approval process; see spec's Fan Discussion Sourcing section). See the spec doc for why X/Twitter was ruled out (no free API tier as of Feb 2026) and why CV-based call detection is explicitly deferred.

## Roadmap

- [x] Phase 1 — Foundations (schema, auth, league data ingestion)
- [x] Phase 2 — L2M report ingestion + Official Score
- [x] Phase 3 — React dashboard + game/referee detail views
- [x] Phase 4 — Per-game voting (Audience Score)
- [x] Phase 5 — Team following + email digest
- [x] Phase 6 — YouTube ingestion + PyTorch triage classifier (PR-AUC 0.924)
- [ ] Phase 7 — AI Verdict engine (RAG + Ollama, validated against L2M)
- [ ] Phase 8 — RAG explainer
- [ ] Phase 9 — Agent/MCP chat interface (RefereeAI built: grounded Q&A over L2M reports; MCP not started)
- [ ] Phase 10 — Docker + AWS deployment
- [ ] (later) Live push notifications
- [ ] (later, exploratory) CV-based call detection

## Local Development

```bash
docker-compose up -d        # Postgres, Qdrant

cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in DATABASE_URL, JWT_SECRET
alembic upgrade head        # create/update schema (needs the pgvector image from docker-compose)
python scripts/embed_l2m_calls.py   # optional: embeddings for RefereeAI
uvicorn app.main:app --reload
```

API docs (Swagger UI): http://127.0.0.1:8000/docs

In a second terminal, with the backend running:

```bash
cd frontend
cp .env.example .env        # VITE_API_BASE_URL=http://localhost:8000
npm install
npm run dev
```

App: http://localhost:5173

RefereeAI (the chat panel) uses a local model by default:

```bash
ollama pull qwen2.5:3b-instruct-q4_K_M      # and keep Ollama running
python scripts/eval_chat.py --llm           # from backend/: accuracy, latency, tokens
```

Or set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in `backend/.env`.

If backend routes ever change, regenerate frontend types (backend must be running):

```bash
npm run gen:types
```

## License

MIT
