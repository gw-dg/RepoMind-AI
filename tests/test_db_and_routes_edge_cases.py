import os
import tempfile
import uuid
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.db.session_store import create_session
from app.indexer.progress import progress_store
from app.main import app


class TestSessionStoreEdgeCases(unittest.TestCase):
    def test_create_session_truncates_long_name(self):
        mock_db = MagicMock()
        long_msg = "a" * 80
        session = create_session(mock_db, "demo", long_msg)
        self.assertEqual(len(session.name), 53)  # 50 chars + "..."
        self.assertTrue(session.name.endswith("..."))
        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()


class TestRoutesEdgeCases(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_treelist_missing_repo_returns_404(self):
        resp = self.client.get("/api/v1/treelist/definitely-does-not-exist-xyz")
        self.assertEqual(resp.status_code, 404)

    def test_treelist_skips_git_and_node_modules(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir) / "data" / "repos" / "demo"
            (repo / ".git").mkdir(parents=True)
            (repo / ".git" / "config").write_text("x", encoding="utf-8")
            (repo / "node_modules" / "pkg").mkdir(parents=True)
            (repo / "node_modules" / "pkg" / "a.js").write_text("x", encoding="utf-8")
            (repo / "main.py").write_text("print(1)\n", encoding="utf-8")

            orig_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                resp = self.client.get("/api/v1/treelist/demo")
            finally:
                os.chdir(orig_cwd)

        self.assertEqual(resp.status_code, 200)
        names = [n["name"] for n in resp.json()["tree"]]
        self.assertIn("main.py", names)
        self.assertNotIn(".git", names)
        self.assertNotIn("node_modules", names)

    def test_status_returns_not_found_when_absent(self):
        with patch("app.api.routes_v1.collection_exists", return_value=False):
            resp = self.client.get("/api/v1/status/nonexistent-repo-xyz")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "not_found")

    def test_ingest_repo_returns_already_processing(self):
        from app.repo_extractor.repo_cloner import canonical_repo_id
        repo_id = canonical_repo_id("https://github.com/user/busy-repo")
        job_id = progress_store.create(repo_id)
        progress_store.update(repo_id, job_id, status="embedding")
        try:
            resp = self.client.post(
                "/api/v1/repo",
                json={"github_url": "https://github.com/user/busy-repo"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "already_processing")
        finally:
            progress_store.remove(repo_id)

    def test_file_endpoint_handles_binary_bytes_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir) / "data" / "repos" / "demo"
            repo.mkdir(parents=True)
            (repo / "bin.py").write_bytes(b"# \xff\xfe\x00\nx = 1\n")

            orig_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                with patch("app.api.routes_v1.get_special_chunk", return_value=None):
                    resp = self.client.get("/api/v1/file/demo/bin.py")
            finally:
                os.chdir(orig_cwd)

        self.assertEqual(resp.status_code, 200)
        self.assertIn("x = 1", resp.json()["content"])


if __name__ == "__main__":
    unittest.main()
