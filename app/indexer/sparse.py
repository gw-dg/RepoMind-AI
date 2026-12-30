"""Deterministic code-aware lexical tokenizer and Qdrant sparse vector builder."""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter

from qdrant_client.models import SparseVector

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")

_STOPWORDS: set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "into", "are",
    "was", "were", "what", "when", "where", "which", "who", "how", "does",
    "can", "will", "not", "all", "any", "has", "have", "had", "but", "you",
}


def tokenize_code_and_text(text: str) -> list[str]:
    """
    Tokenize source code and natural language while preserving exact identifiers,
    file paths, AND split snake_case / camelCase sub-tokens for lexical matching.
    """
    if not text:
        return []

    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        cleaned = raw.strip("._-/")
        if len(cleaned) < 2:
            continue
        low = cleaned.lower()
        if low not in _STOPWORDS:
            tokens.append(low)

        # Split path segments, snake_case, and camelCase
        camel_split = _CAMEL_RE.sub(r"\1 \2", cleaned)
        for sub in re.split(r"[/._\-\s]+", camel_split):
            sub_low = sub.lower()
            if len(sub_low) >= 2 and sub_low != low and sub_low not in _STOPWORDS:
                tokens.append(sub_low)

    return tokens


def _token_to_index(token: str) -> int:
    """Deterministic unsigned 31-bit integer bucket for Qdrant sparse indices."""
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def text_to_sparse_vector(text: str) -> SparseVector:
    """Convert text into a Qdrant SparseVector using sub-linear log TF weights."""
    tokens = tokenize_code_and_text(text)
    if not tokens:
        return SparseVector(indices=[0], values=[0.0])

    counts = Counter(tokens)
    bucket_weights: dict[int, float] = {}
    for tok, tf in counts.items():
        idx = _token_to_index(tok)
        weight = 1.0 + math.log(tf)
        bucket_weights[idx] = bucket_weights.get(idx, 0.0) + weight

    sorted_items = sorted(bucket_weights.items())
    return SparseVector(
        indices=[idx for idx, _ in sorted_items],
        values=[round(val, 6) for _, val in sorted_items],
    )


def lexical_overlap_score(query: str, document: str) -> float:
    """Fallback BM25-like normalized lexical overlap score for non-sparse collections."""
    q_tokens = set(tokenize_code_and_text(query))
    if not q_tokens:
        return 0.0
    d_tokens = tokenize_code_and_text(document)
    if not d_tokens:
        return 0.0
    d_counts = Counter(d_tokens)
    matched = sum(1.0 + math.log(d_counts[t]) for t in q_tokens if t in d_counts)
    return matched / (len(q_tokens) * 1.5 + 1.0)
