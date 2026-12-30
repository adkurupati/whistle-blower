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

    # RefereeAI: how far from the clock the user gave we still look, in seconds.
    chat_window_seconds: float = 15.0
    # Must stay 384-dim to match l2m_call_embeddings.embedding.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
