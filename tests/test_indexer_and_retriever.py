import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.chunker.chunk_builder import Chunk
from app.indexer.indexer import index_chunks
from app.indexer.progress import ProgressStore
from app.indexer.rate_limiter import RateLimiter
from app.retriever.retriever import retrieve


class TestProgressStoreEdgeCases(unittest.TestCase):
    def test_stale_job_id_cannot_overwrite_newer_job(self):
        store = ProgressStore()
        job1 = store.create("repo-a")
        job2 = store.create("repo-a")
        if job1 == job2:
            job2 = job1 + 0.001
            store._jobs["repo-a"].job_id = job2

        store.update("repo-a", job1, status="failed", message="stale")
        current = store.get("repo-a")
        self.assertEqual(current.status, "pending")
        self.assertTrue(store.is_cancelled("repo-a", job1))
        self.assertFalse(store.is_cancelled("repo-a", job2))

    def test_zero_division_guards(self):
        store = ProgressStore()
        job_id = store.create("repo-zero")
        job = store.get("repo-zero")
        self.assertEqual(job.progress, 0)
        self.assertEqual(job.eta_seconds, 0)
        store.update("repo-zero", job_id, total_chunks=10, indexed_chunks=5, total_batches=2, current_batch=1, batch_time_avg=3.0)
        self.assertEqual(job.progress, 50)
        self.assertEqual(job.eta_seconds, 3.0)


class TestRateLimiterEdgeCases(unittest.TestCase):
    def test_rate_limiter_allows_within_budget(self):
        limiter = RateLimiter(max_requests=3, per_seconds=60.0)
        limiter.wait_if_needed()
        limiter.wait_if_needed()
        limiter.wait_if_needed()
        self.assertEqual(len(limiter._timestamps), 3)


class TestIndexerAndRetrieverEdgeCases(unittest.TestCase):
    def test_index_empty_chunks_list(self):
        """Indexing 0 chunks should succeed cleanly without calling embedding API."""
        with patch("app.indexer.indexer.create_collection") as mock_create, \
             patch("app.indexer.indexer.embed_texts", return_value=[]) as mock_embed, \
             patch("app.indexer.indexer.upsert_points") as mock_upsert:
            res = index_chunks([], "empty-repo")
        self.assertEqual(res.total_chunks, 0)
        self.assertEqual(res.indexed_chunks, 0)
        self.assertEqual(res.errors, [])
        mock_create.assert_called_once_with("empty-repo")

    def test_index_chunks_handles_collection_error(self):
        chunk = Chunk(text="x", file_path="a.py", language="python", element_type="function", name="f", start_line=1, end_line=1)
        with patch("app.indexer.indexer.create_collection", side_effect=RuntimeError("Qdrant down")):
            res = index_chunks([chunk], "demo")
        self.assertEqual(res.indexed_chunks, 0)
        self.assertEqual(res.failed_chunks, 1)
        self.assertIn("Qdrant down", res.errors[0])

    def test_retrieve_maps_payloads_and_filters(self):
        mock_point = SimpleNamespace(
            score=0.91,
            payload={
                "text": "def foo(): pass",
                "file_path": "app/foo.py",
                "element_type": "function",
                "name": "foo",
                "language": "python",
                "start_line": 1,
                "end_line": 2,
                "parent": None,
            },
        )
        mock_client = MagicMock()
        mock_client.query_points.return_value = SimpleNamespace(points=[mock_point])

        with patch("app.retriever.retriever.embed_single", return_value=[0.1, 0.2]), \
             patch("app.retriever.retriever._get_client", return_value=mock_client):
            results = retrieve("foo", "demo", top_k=5, language="python", element_type="function")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].file_path, "app/foo.py")
        self.assertAlmostEqual(results[0].score, 0.91)


if __name__ == "__main__":
    unittest.main()
