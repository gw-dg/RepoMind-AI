from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Gemini
    gemini_api_key: str = ""

    # Embedding
    embedding_model: str = "gemini/gemini-embedding-001"
    embedding_dimensions: int = 768
    embedding_batch_size: int = 50

    # LLM
    llm_model: str = "gemini/gemini-2.5-flash"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""

    # Repo
    clone_path: str = "data/repos"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
