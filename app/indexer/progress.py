"""
Progress tracker for indexing jobs.
Shared state between the background indexer and the status API.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class JobProgress:
    repo_id: str
    status: str = "pending"  # pending, cloning, chunking, embedding, storing, done, failed, cancelled
    total_chunks: int = 0
    indexed_chunks: int = 0
    message: str = ""
    cancel_requested: bool = False

    @property
    def progress(self) -> int:
        if self.total_chunks == 0:
            return 0
        return int((self.indexed_chunks / self.total_chunks) * 100)


class ProgressStore:
    """Thread-safe in-memory store for job progress."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobProgress] = {}
        self._lock = threading.Lock()

    def create(self, repo_id: str) -> JobProgress:
        with self._lock:
            job = JobProgress(repo_id=repo_id, status="pending")
            self._jobs[repo_id] = job
            return job

    def get(self, repo_id: str) -> JobProgress | None:
        with self._lock:
            return self._jobs.get(repo_id)

    def update(self, repo_id: str, **kwargs) -> None:
        with self._lock:
            job = self._jobs.get(repo_id)
            if job:
                for key, value in kwargs.items():
                    setattr(job, key, value)

    def is_cancelled(self, repo_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(repo_id)
            return job.cancel_requested if job else False

    def remove(self, repo_id: str) -> None:
        with self._lock:
            self._jobs.pop(repo_id, None)


# Singleton
progress_store = ProgressStore()
