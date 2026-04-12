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
    embedding_batch_size: int = 50

    # Rate limiting
    embedding_rate_limit: int = 4           # max BATCHES per minute (each batch = batch_size requests)
    embedding_retry_delay: float = 45.0     # seconds to wait on 429
    llm_rate_limit: int = 15                # max LLM requests per minute
    llm_retry_delay: float = 30.0           # seconds to wait on 429

    # LLM
    llm_model: str = "groq/meta-llama/llama-4-scout-17b-16e-instruct"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""

    # Database
    database_url: str = "postgresql://repomind:repomind@localhost:5432/repomind"

    # Repo
    clone_path: str = "data/repos"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
