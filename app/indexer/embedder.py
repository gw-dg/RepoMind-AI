"""
Embedder — converts chunk text to vectors via LiteLLM.
Supports both cloud (Gemini) and local (Ollama) models.
"""

from __future__ import annotations

import logging
import os
import time

import litellm

from ..config.settings import get_settings
from .rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# Module-level rate limiter instance (shared across calls)
_limiter: RateLimiter | None = None


def _get_limiter() -> RateLimiter:
    global _limiter
    if _limiter is None:
        settings = get_settings()
        _limiter = RateLimiter(
            max_requests=settings.embedding_rate_limit,
            per_seconds=60.0,
        )
    return _limiter


def _ensure_api_keys() -> None:
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
    if settings.groq_api_key:
        os.environ["GROQ_API_KEY"] = settings.groq_api_key
    if settings.ollama_api_base:
        os.environ.setdefault("OLLAMA_API_BASE", settings.ollama_api_base)


def _is_local_model() -> bool:
    """Check if the configured embedding model is local (Ollama)."""
    settings = get_settings()
    return settings.embedding_model.startswith("ollama/")


# -------------------------------------------------------
# Local embedding (Ollama) — no rate limits, no API keys
# -------------------------------------------------------

def _embed_texts_local(
    texts: list[str],
    repo_id: str | None = None,
    job_id: float | None = None,
) -> list[list[float]]:
    """Embed texts using a local Ollama model. No rate limiting needed."""
    from .progress import progress_store

    settings = get_settings()
    _ensure_api_keys()
    vectors: list[list[float]] = []

    batch_size = settings.embedding_batch_size
    total_batches = (len(texts) + batch_size - 1) // batch_size
    batch_times: list[float] = []

    # Report total batches
    if repo_id and job_id:
        progress_store.update(repo_id, job_id, total_batches=total_batches, current_batch=0)

    for batch_idx, i in enumerate(range(0, len(texts), batch_size)):
        # Check for cancellation before each batch
        if repo_id and job_id and progress_store.is_cancelled(repo_id, job_id):
            raise InterruptedError(f"Indexing cancelled for {repo_id}")

        batch = [t[:12000] if t else " " for t in texts[i : i + batch_size]]
        logger.info(f"Embedding batch {batch_idx + 1}/{total_batches} ({len(batch)} texts) [local]")

        batch_start = time.time()
        response = litellm.embedding(
            model=settings.embedding_model,
            input=batch,
            timeout=120,
        )
        for item in response.data:
            vectors.append(item["embedding"])
        batch_elapsed = time.time() - batch_start
        batch_times.append(batch_elapsed)

        # Update progress with batch info + ETA
        if repo_id and job_id:
            avg_time = sum(batch_times) / len(batch_times)
            remaining = total_batches - (batch_idx + 1)
            eta = remaining * avg_time
            eta_str = f"{int(eta // 60)}m {int(eta % 60)}s" if eta >= 60 else f"{int(eta)}s"

            progress_store.update(
                repo_id, job_id,
                indexed_chunks=len(vectors),
                current_batch=batch_idx + 1,
                batch_time_avg=avg_time,
                message=f"Embedding batch {batch_idx + 1}/{total_batches} — ETA: {eta_str}",
            )

    return vectors


# -------------------------------------------------------
# Cloud embedding (Gemini) — with rate limiting + retries
# -------------------------------------------------------

# def _embed_texts_cloud(texts: list[str]) -> list[list[float]]:
#     """Embed texts using a cloud API with rate limiting."""
#     _ensure_api_keys()
#     settings = get_settings()
#     limiter = _get_limiter()
#
#     vectors: list[list[float]] = []
#
#     batch_size = settings.embedding_batch_size
#     total_batches = (len(texts) + batch_size - 1) // batch_size
#
#     for batch_idx, i in enumerate(range(0, len(texts), batch_size)):
#         batch = texts[i : i + batch_size]
#         logger.info(f"Embedding batch {batch_idx + 1}/{total_batches} ({len(batch)} texts) [cloud]")
#
#         # Wait for rate limit slot
#         limiter.wait_if_needed()
#
#         try:
#             response = litellm.embedding(
#                 model=settings.embedding_model,
#                 input=batch,
#                 dimensions=settings.embedding_dimensions,
#             )
#             for item in response.data:
#                 vectors.append(item["embedding"])
#
#         except litellm.RateLimitError:
#             # API returned 429 — wait and retry (up to 2 retries)
#             for attempt in range(2):
#                 limiter.wait_on_retry(settings.embedding_retry_delay)
#                 try:
#                     response = litellm.embedding(
#                         model=settings.embedding_model,
#                         input=batch,
#                         dimensions=settings.embedding_dimensions,
#                     )
#                     for item in response.data:
#                         vectors.append(item["embedding"])
#                     break
#                 except litellm.RateLimitError:
#                     if attempt == 1:
#                         raise
#                     logger.warning(f"Retry {attempt + 1} also rate limited, waiting again...")
#
#     return vectors


# -------------------------------------------------------
# Public API — auto-selects local or cloud
# -------------------------------------------------------

def embed_texts(
    texts: list[str],
    repo_id: str | None = None,
    job_id: float | None = None,
) -> list[list[float]]:
    """
    Embed a list of texts using the configured model.
    Automatically selects local (Ollama) or cloud (Gemini) path.
    """
    if _is_local_model():
        return _embed_texts_local(texts, repo_id=repo_id, job_id=job_id)

    # Fallback: use local-style call (no rate limiting)
    _ensure_api_keys()
    return _embed_texts_local(texts, repo_id=repo_id, job_id=job_id)


def embed_single(text: str) -> list[float]:
    """Embed a single text string."""
    return embed_texts([text])[0]
