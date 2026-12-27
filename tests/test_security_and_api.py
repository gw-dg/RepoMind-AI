import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.routes_v1 import _cleanup_repo
from app.indexer.progress import progress_store
from app.main import app


class TestSecurityAndApiRegression(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_file_endpoint_blocks_path_traversal(self):
        """../ traversal must be rejected and never read files outside repo_root."""
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir) / "data" / "repos" / "demo"
            repo_dir.mkdir(parents=True)
            secret = Path(tmpdir) / "secret.txt"
            secret.write_text("TOP_SECRET", encoding="utf-8")

            orig_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                resp = self.client.get("/api/v1/file/demo/../../secret.txt")
                self.assertIn(resp.status_code, (400, 403, 404))
                self.assertNotIn("TOP_SECRET", resp.text)
            finally:
                os.chdir(orig_cwd)

    def test_file_summary_endpoint_blocks_path_traversal(self):
        """../ traversal in file_path query param must be rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir) / "data" / "repos" / "demo"
            repo_dir.mkdir(parents=True)
            secret = Path(tmpdir) / "data" / "secret.py"
            secret.write_text("SECRET = '123'\n", encoding="utf-8")

            orig_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                with patch("app.api.routes_v1.get_special_chunk", return_value=None):
                    resp = self.client.get(
                        "/api/v1/summary/demo/file",
                        params={"file_path": "../../secret.py"},
                    )
                self.assertIn(resp.status_code, (400, 403))
            finally:
                os.chdir(orig_cwd)

    def test_cancel_repo_does_not_raise_type_error(self):
        """Cancelling an active job must not fail with ProgressStore.update() missing job_id."""
        repo_id = "cancel-test-repo"
        progress_store.create(repo_id)
        try:
            resp = self.client.post(f"/api/v1/cancel/{repo_id}")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "cancelling")
        finally:
            progress_store.remove(repo_id)

    def test_cleanup_repo_does_not_raise_type_error(self):
        """_cleanup_repo must not raise TypeError when updating progress_store."""
        repo_id = "cleanup-test-repo"
        progress_store.create(repo_id)
        try:
            with patch("app.api.routes_v1.collection_exists", return_value=False):
                _cleanup_repo(repo_id, "nonexistent/path")
            job = progress_store.get(repo_id)
            self.assertIsNotNone(job)
            self.assertEqual(job.status, "cancelled")
        finally:
            progress_store.remove(repo_id)

    def test_ingest_repo_strips_dot_git_suffix(self):
        """URLs ending in .git should normalize repo_id without .git."""
        with patch("app.api.routes_v1.threading.Thread") as mock_thread:
            resp = self.client.post(
                "/api/v1/repo",
                json={"github_url": "https://github.com/user/my-repo.git"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["repo_id"], "my-repo")
            mock_thread.return_value.start.assert_called_once()
        progress_store.remove("my-repo")

    def test_invalid_uuid_returns_400(self):
        """Malformed session UUIDs must return HTTP 400, not 500."""
        resp_get = self.client.get("/api/v1/sessions/demo/not-a-uuid")
        self.assertEqual(resp_get.status_code, 400)

        resp_del = self.client.delete("/api/v1/sessions/demo/not-a-uuid")
        self.assertEqual(resp_del.status_code, 400)


if __name__ == "__main__":
    unittest.main()
