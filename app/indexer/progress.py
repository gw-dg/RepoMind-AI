"""
Progress tracker for indexing jobs.
Shared state between the background indexer and the status API.
"""

import threading
import time
from dataclasses import dataclass


@dataclass
class JobProgress:
    repo_id: str
    job_id: float
    status: str = "pending"
    total_chunks: int = 0
    indexed_chunks: int = 0
    total_batches: int = 0
    current_batch: int = 0
    batch_time_avg: float = 0.0  # average seconds per batch
    message: str = ""
    cancel_requested: bool = False

    @property
    def progress(self) -> int:
        if self.total_chunks == 0:
            return 0
        return int((self.indexed_chunks / self.total_chunks) * 100)

    @property
    def eta_seconds(self) -> float:
        if self.batch_time_avg <= 0 or self.current_batch >= self.total_batches:
            return 0
        remaining = self.total_batches - self.current_batch
        return remaining * self.batch_time_avg


class ProgressStore:
    """Thread-safe in-memory store for job progress."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobProgress] = {}
        self._lock = threading.Lock()

    def create(self, repo_id: str) -> float:
        """Create a new job. Returns the job_id (timestamp)."""
        with self._lock:
            job_id = time.time()
            job = JobProgress(repo_id=repo_id, job_id=job_id, status="pending")
            self._jobs[repo_id] = job
            return job_id

    def get(self, repo_id: str) -> JobProgress | None:
        with self._lock:
            return self._jobs.get(repo_id)

    def update(self, repo_id: str, job_id: float, **kwargs) -> None:
        """Update only if job_id matches the current job (prevents stale thread writes)."""
        with self._lock:
            job = self._jobs.get(repo_id)
            if job and job.job_id == job_id:
                for key, value in kwargs.items():
                    setattr(job, key, value)

    def is_cancelled(self, repo_id: str, job_id: float) -> bool:
        with self._lock:
            job = self._jobs.get(repo_id)
            if not job:
                return True  # job removed = treat as cancelled
            if job.job_id != job_id:
                return True  # a newer job replaced us = we should stop
            return job.cancel_requested

    def remove(self, repo_id: str) -> None:
        with self._lock:
            self._jobs.pop(repo_id, None)


# Singleton
progress_store = ProgressStore()
