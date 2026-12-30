from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str
    jwt_secret: str
    jwt_algorithm: str = "HS256"
    jwt_expiry_days: int = 7
    # Only set True when the backend is behind a reverse proxy that OVERWRITES
    # X-Forwarded-For with the real client IP (nginx `proxy_set_header
    # X-Forwarded-For $remote_addr`). When False, the rate limiter uses the
    # TCP peer address — the safe default for direct access and local dev,
    # where any X-Forwarded-For header must be treated as attacker-controlled.
    trust_proxy_forwarded_header: bool = False

    # CORS allowed origins. Local dev defaults to Vite. In prod compose the
    # SPA and API share an origin (nginx reverse-proxies /api/), so this
    # should be set to [] (CORS not needed) via the env var.
    cors_allow_origins: list[str] = ["http://localhost:5173"]

    bsky_identifier: str | None = None
    bsky_app_password: str | None = None
    youtube_api_key: str | None = None
    qdrant_url: str = "http://localhost:6333"
    ollama_url: str = "http://localhost:11434"
    # Phase 7 AI Verdict synthesis model. qwen2.5:3b-instruct-q4_K_M chosen
    # for the 8 GB M2 target: ~2.5 GB resident, strong JSON-mode compliance.
    ollama_model: str = "qwen2.5:3b-instruct-q4_K_M"

    # Which LLM answers chat questions; see app/llm/base.py.
    llm_provider: Literal["ollama", "gemini"] = "ollama"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # Per call. nginx gives up on the whole request at 30s, so keep this at
    # 12 or less behind it; local Ollama needs longer on a cold start.
    llm_timeout_seconds: int = 60
    # For cost logging only. 0 is right for Ollama and Gemini's free tier.
    llm_input_usd_per_mtok: float = 0.0
    llm_output_usd_per_mtok: float = 0.0

    # RefereeAI. True lets the LLM reword the cited rows (a second call,
    # roughly doubling the wait). Off by default: qwen2.5 3B passed the check
    # on 7 of 19 answers and invented details in some of the rest. Only worth
    # trying with a stronger model; measure with eval_chat.py --llm --wording.
    chat_llm_wording: bool = False
    # Related-play suggestions. False avoids loading the embedding model.
    chat_use_embeddings: bool = True
    # Ceiling on chat messages per day across all users. Each costs up to two
    # LLM calls, and Gemini's free tier allowed about 500 a day in Dec 2026.
    chat_daily_limit: int = 240
    # How far from the clock the user gave we still look, in seconds.
    chat_window_seconds: float = 15.0
    # Must stay 384-dim to match l2m_call_embeddings.embedding.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
