"""
Rate-limited LiteLLM completion wrapper for Groq free-tier compliance.

Handles RPM pacing, Retry-After / 429 backoff retries, and optional fallback model.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Any

import litellm

from ..indexer.rate_limiter import RateLimiter
from .settings import get_settings

logger = logging.getLogger(__name__)

_llm_limiter: RateLimiter | None = None
_limiter_lock = threading.Lock()
_tpm_lock = threading.Lock()
_token_events: list[tuple[float, int]] = []  # (timestamp, approx_tokens)


def _get_llm_limiter() -> RateLimiter:
    global _llm_limiter
    with _limiter_lock:
        if _llm_limiter is None:
            settings = get_settings()
            _llm_limiter = RateLimiter(
                max_requests=max(1, settings.llm_rate_limit),
                per_seconds=60.0,
            )
        return _llm_limiter


def _ensure_api_keys() -> None:
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
    if settings.groq_api_key:
        os.environ["GROQ_API_KEY"] = settings.groq_api_key


def _estimate_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> int:
    """Rough ~4 chars/token estimate for RPM/TPM pacing."""
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    if tools:
        chars += len(str(tools))
    return max(1, chars // 4)


def _wait_for_tpm_budget(estimated_tokens: int, tpm_limit: int) -> None:
    """Sleep if adding estimated_tokens would exceed the 60s TPM window."""
    if tpm_limit <= 0 or estimated_tokens >= tpm_limit:
        return

    with _tpm_lock:
        now = time.time()
        cutoff = now - 60.0
        _token_events[:] = [(ts, tok) for ts, tok in _token_events if ts > cutoff]

        used = sum(tok for _, tok in _token_events)
        if used + estimated_tokens > tpm_limit and _token_events:
            sleep_time = max(0.5, (_token_events[0][0] + 60.0) - now)
            logger.info(f"TPM budget near limit ({used}+{estimated_tokens}/{tpm_limit}). Sleeping {sleep_time:.1f}s")
            time.sleep(sleep_time)
            now = time.time()
            cutoff = now - 60.0
            _token_events[:] = [(ts, tok) for ts, tok in _token_events if ts > cutoff]

        _token_events.append((time.time(), estimated_tokens))


def _extract_retry_after(exc: Exception, default_delay: float) -> float:
    """Extract wait seconds from Groq/LiteLLM 429 error text or headers if available."""
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "headers"):
        retry_after = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
        if retry_after:
            try:
                return max(1.0, float(retry_after))
            except ValueError:
                pass

    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s|m)?", str(exc), re.IGNORECASE)
    if match:
        val = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        if unit == "ms":
            return max(1.0, val / 1000.0)
        if unit == "m":
            return max(1.0, val * 60.0)
        return max(1.0, val + 0.5)

    return default_delay


def _record_actual_tokens(response: Any, estimated_tokens: int) -> None:
    """Replace the pre-call estimate with actual token usage when available."""
    usage = getattr(response, "usage", None)
    actual = getattr(usage, "total_tokens", None) if usage is not None else None
    if not actual:
        return
    delta = int(actual) - estimated_tokens
    if delta > 0:
        with _tpm_lock:
            _token_events.append((time.time(), delta))


def rate_limited_completion(max_retries: int = 3, **kwargs: Any) -> Any:
    """
    Execute litellm.completion with RPM/TPM pacing and 429 retry/fallback handling.
    Rotates to settings.llm_fallback_model on 429 if configured, otherwise backs off.
    """
    _ensure_api_keys()
    settings = get_settings()
    limiter = _get_llm_limiter()

    models_to_try = [kwargs.get("model") or settings.llm_model]
    if settings.llm_fallback_model and settings.llm_fallback_model not in models_to_try:
        models_to_try.append(settings.llm_fallback_model)

    messages = kwargs.get("messages", [])
    tools = kwargs.get("tools")
    est_tokens = _estimate_tokens(messages, tools)

    last_exc: Exception | None = None
    transient_errors = (
        litellm.RateLimitError,
        litellm.ServiceUnavailableError,
        litellm.InternalServerError,
        litellm.APIConnectionError,
        litellm.Timeout,
    )

    for model_name in models_to_try:
        call_kwargs = dict(kwargs)
        call_kwargs["model"] = model_name

        for attempt in range(max_retries + 1):
            limiter.wait_if_needed()
            _wait_for_tpm_budget(est_tokens, settings.llm_tpm_limit)

            try:
                resp = litellm.completion(**call_kwargs)
                _record_actual_tokens(resp, est_tokens)
                return resp
            except transient_errors as exc:
                last_exc = exc
                is_rate_limit = isinstance(exc, litellm.RateLimitError)
                # On 503/transient outage, retry once quickly before falling back;
                # on 429 with a fallback model, switch immediately to its separate quota.
                if is_rate_limit and model_name != models_to_try[-1]:
                    logger.warning(f"{model_name} rate limited; switching to fallback {models_to_try[-1]}")
                    break
                if attempt >= max_retries:
                    if model_name != models_to_try[-1]:
                        logger.warning(f"{model_name} failed ({type(exc).__name__}); switching to fallback {models_to_try[-1]}")
                    break
                delay = _extract_retry_after(exc, settings.llm_retry_delay) if is_rate_limit else min(5.0, settings.llm_retry_delay)
                logger.warning(
                    f"LLM transient error ({type(exc).__name__}, attempt {attempt + 1}/{max_retries + 1}). "
                    f"Waiting {delay:.1f}s before retry..."
                )
                limiter.wait_on_retry(delay)

    assert last_exc is not None
    raise last_exc
