from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ChunkRecord:
    """A chunk with its embedding, ready for storage."""

    id: str
    text: str
    vector: list[float]
    payload: dict


@dataclass
class IndexResult:
    """Result of indexing a repo."""

    repo_id: str
    total_chunks: int
    indexed_chunks: int
    failed_chunks: int
    errors: list[str] = field(default_factory=list)
    processing_time: float = 0.0
