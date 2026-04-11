"""
Embedder — converts chunk text to vectors via LiteLLM.
"""

from __future__ import annotations

import os

import litellm

from ..config.settings import get_settings


def _ensure_api_key() -> None:
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts using the configured model.

    Args:
        texts: List of strings to embed.

    Returns:
        List of embedding vectors.
    """
    _ensure_api_key()
    settings = get_settings()

    vectors: list[list[float]] = []

    # Process in batches
    batch_size = settings.embedding_batch_size
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = litellm.embedding(
            model=settings.embedding_model,
            input=batch,
            dimensions=settings.embedding_dimensions,
        )
        for item in response.data:
            vectors.append(item["embedding"])

    return vectors


def embed_single(text: str) -> list[float]:
    """Embed a single text string."""
    return embed_texts([text])[0]
