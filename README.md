# WhistleBlower

A dashboard tracking NBA referee accuracy, built on the league's own Last Two Minute (L2M) reports.

- **Official Score**: each referee's correct-call rate from L2M reports, adjusted for sample size. L2M data doesn't say which official made a call, so the whole crew shares credit for each game.
- **Audience Score**: fan ratings per referee, per game.
- **RefereeAI**: ask about a specific play in plain English and get an answer from the L2M data, with the source rows cited.

It also ingests new games daily, shows every reviewed call on the game page, and lets users follow teams.

## RefereeAI

> **did tatem travel at the end of ot vs the raptors nov 16 2024**
>
> The L2M report for Toronto Raptors @ Boston Celtics on Nov 16, 2024 reviewed this. Turnover: Traveling at 0:03.4 in OT (Jayson Tatum / Raptors): ruled an incorrect non-call. NBA comment: "Tatum (BOS) slides his pivot foot before releasing his dribble."

The LLM reads the question. It doesn't decide the answer.

1. **Extract**: the LLM pulls out the player, teams, date, clock and call. Anything that isn't in the message is dropped.
2. **Resolve**: code matches misspellings, nicknames and phrases like "last night" to real players and games, and asks when it's unsure.
3. **Retrieve**: SQL finds every reviewed play around that moment. pgvector suggests related plays when nothing matches.
4. **Classify**: plain rules decide whether the call was reviewed, something else was, nothing was, or the report doesn't cover it.
5. **Answer**: built from the cited rows.

It keeps "not in the report" separate from "didn't happen", and says when a game has no report.

**Why the LLM doesn't write the answers:** an option to let it reword them exists but is off by default. With a local 3B model, only 7 of 19 rewordings passed the automatic check, and one of the rejected ones contained an invented detail that contradicted the ruling.

**Testing:** 47 of 47 eval questions pass end to end with qwen2.5 3B running locally. Those questions were written alongside the rules, so treat this as a regression suite, not an accuracy figure. Run it with `python scripts/eval_chat.py --llm`.

## What didn't work

The original plan had a third score, an **AI Verdict** that judged officiating from YouTube comments. The pipeline was built and then shelved, because the results didn't hold up:

- Fan discussion showed no measurable link to the errors in L2M reports (15 games).
- In a manual check of 5 verdicts, only 1 was fully supported by the comments it cited.

That result is why RefereeAI keeps decisions out of the LLM. Details are in the [spec](./whistle-blower-spec.md).

## Tech stack

- **Backend**: Python, FastAPI, SQLAlchemy, Alembic
- **Frontend**: React, TypeScript, Vite, Tailwind, TanStack Query
- **Database**: PostgreSQL with pgvector
- **LLM**: Ollama locally by default, or Gemini, behind one interface
- **Embeddings**: all-MiniLM-L6-v2 through ONNX (fastembed)
- **Deployment**: Docker Compose, tested locally; not hosted yet
- **Shelved AI Verdict pipeline**: PyTorch, Qdrant

## Architecture

```
 ┌─────────────┐      ┌──────────────┐      ┌──────────────────┐
 │    React    │◄────►│   FastAPI    │◄────►│    PostgreSQL    │
 │  (frontend) │      │  (backend)   │      │   + pgvector     │
 └─────────────┘      └──────┬───────┘      └──────────────────┘
                             │                        ▲
                             ▼                        │
                    ┌─────────────────┐      ┌────────┴─────────┐
                    │ Ollama / Gemini │      │   Daily ingest   │
                    │ (reads the      │      │  nba_api + L2M   │
                    │  question)      │      │     reports      │
                    └─────────────────┘      └──────────────────┘
```

**Data sources:** NBA Last Two Minute reports, and `nba_api` for box scores, officiating crews and play-by-play. The shelved pipeline also used the YouTube Data API.

## Roadmap

- [x] Phase 1: schema, auth, league data ingestion
- [x] Phase 2: L2M ingestion and Official Score
- [x] Phase 3: dashboard, game and referee pages
- [x] Phase 4: per-game voting (Audience Score)
- [x] Phase 5: team following and digest (emails are logged, not sent yet)
- [x] Phase 6: YouTube ingestion and PyTorch comment classifier
- [x] Phase 7: AI Verdict built, tested and shelved (see above)
- [x] Phase 7.5: daily ingestion of current-season games
- [ ] Phase 8: RAG explainer
- [ ] Phase 9: chat (RefereeAI done; MCP tools not started)
- [ ] Phase 10: deployment (containers done; AWS not started)

## Local development

Needs Docker, Python 3.13 or newer, Node, and [Ollama](https://ollama.com) for RefereeAI.

```bash
docker compose up -d postgres

cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
alembic upgrade head
```

Set `DATABASE_URL` and `JWT_SECRET` in `.env` before running `alembic`.

Load some games. This is paced to stay under the NBA's rate limits, so a full season takes about an hour. Change the date to go further back:

```bash
python scripts/daily_ingest.py --since 2026-12-20
python scripts/embed_l2m_calls.py
```

Start the API:

```bash
ollama pull qwen2.5:3b-instruct-q4_K_M
uvicorn app.main:app --reload
```

In a second terminal, start the frontend:

```bash
cd frontend
cp .env.example .env
npm install --legacy-peer-deps
npm run dev
```

The app runs at http://localhost:5173, with API docs at http://localhost:8000/docs.

To use Gemini instead of Ollama, set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in `backend/.env`.

### Tests

Run from `backend/`, with Postgres running:

```bash
pytest tests
python scripts/eval_chat.py
```

### Frontend types

After changing backend routes, regenerate these from `frontend/`, with the backend running:

```bash
npm run gen:types
```

## License

MIT
