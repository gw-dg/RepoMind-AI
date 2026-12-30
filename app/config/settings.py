from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Gemini
    gemini_api_key: str = ""

    # Groq
    groq_api_key: str = ""

    # Embedding — cloud (Gemini)
    # embedding_model: str = "gemini/gemini-embedding-001"
    # embedding_dimensions: int = 768
    # embedding_batch_size: int = 20

    # Embedding — local (Ollama)
    embedding_model: str = "ollama/qwen3-embedding:0.6b"
    embedding_dimensions: int = 1024
    embedding_batch_size: int = 10
    ollama_api_base: str = "http://localhost:11434"

    # Rate limiting
    embedding_rate_limit: int = 4           # max BATCHES per minute (each batch = batch_size requests)
    embedding_retry_delay: float = 45.0     # seconds to wait on 429
    llm_rate_limit: int = 8                 # max LLM requests per minute (safe for Groq free tier)
    llm_retry_delay: float = 30.0           # seconds to wait on 429
    llm_tpm_limit: int = 7000               # approx input tokens/min budget (Groq free tier: 8k TPM)
    llm_max_context_chars: int = 12000      # max chars for single-call summaries/tool payloads

    # LLM
    llm_model: str = "groq/openai/gpt-oss-120b"
    llm_fallback_model: str = "groq/qwen/qwen3.8-27b"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""

    # Database
    database_url: str = "postgresql://repomind:repomind@localhost:5432/repomind"

    # Repo & security
    clone_path: str = "data/repos"
    allowed_git_schemes: list[str] = ["https"]
    allowed_git_hosts: list[str] = ["github.com"]
    git_clone_timeout: int = 120
    extra_ignored_dirs: list[str] = []
    exclude_tests_from_index: bool = False

    # Independent judge (optional override, defaults to llm_fallback_model or llm_model)
    llm_judge_model: str = ""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
