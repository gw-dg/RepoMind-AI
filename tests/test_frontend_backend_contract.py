import json
import os
import tempfile
import uuid
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app


class TestFrontendBackendContract(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_cors_allows_vite_dev_origin(self):
        resp = self.client.options(
            "/api/v1/repos",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "http://localhost:5173")

    def test_all_rest_endpoints_match_frontend_json_shapes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir) / "data" / "repos" / "demo"
            (repo_dir / "src").mkdir(parents=True)
            (repo_dir / "src" / "main.py").write_text("def hi():\n    return 1\n", encoding="utf-8")

            graph_payload = {
                "text": json.dumps({
                    "nodes": ["src/main.py"],
                    "edges": [{"source": "src/main.py", "target": "src/main.py", "import_name": "self"}],
                    "adjacency": {"src/main.py": []},
                    "reverse": {"src/main.py": []},
                })
            }
            summary_payload = {
                "text": json.dumps({
                    "file_path": "src/main.py",
                    "language": "python",
                    "summary": "Entry module.",
                    "dependencies": [],
                    "dependents": [],
                })
            }

            def fake_get_special_chunk(repo_id, element_type, name=None):
                if element_type == "dependency_graph":
                    return graph_payload
                if element_type == "file_summary":
                    return summary_payload
                return None

            mock_qdrant = MagicMock()
            mock_qdrant.get_collections.return_value = SimpleNamespace(
                collections=[SimpleNamespace(name="demo")]
            )
            mock_qdrant.get_collection.return_value = SimpleNamespace(points_count=12)

            sid = uuid.UUID("11111111-1111-1111-1111-111111111111")
            now = datetime(2026, 12, 27, 6, 30, 0)
            fake_session = SimpleNamespace(
                id=sid, repo_id="demo", name="Explain main", created_at=now, updated_at=now
            )
            fake_message = SimpleNamespace(
                id=uuid.UUID("22222222-2222-2222-2222-222222222222"),
                role="assistant",
                content="Hello",
                tool_calls=[{"tool": "list_files", "args": {}, "result": "src/main.py"}],
                created_at=now,
            )

            orig_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                with patch("app.api.routes_v1.get_qdrant_client", return_value=mock_qdrant), \
                     patch("app.api.routes_v1.get_special_chunk", side_effect=fake_get_special_chunk), \
                     patch("app.api.routes_v1.collection_exists", return_value=True), \
                     patch("app.api.routes_v1.get_db", side_effect=lambda: iter([MagicMock()])), \
                     patch("app.api.routes_v1.list_sessions", return_value=[fake_session]), \
                     patch("app.api.routes_v1.get_session", return_value=fake_session), \
                     patch("app.api.routes_v1.get_messages", return_value=[fake_message]), \
                     patch("app.api.routes_v1.delete_session", return_value=True):

                    # 1. GET /repos
                    r_repos = self.client.get("/api/v1/repos")
                    self.assertEqual(r_repos.status_code, 200)
                    self.assertEqual(r_repos.json(), {"repos": [{"repo_id": "demo", "chunks": 12}]})

                    # 2. GET /treelist/{repo_id}
                    r_tree = self.client.get("/api/v1/treelist/demo")
                    self.assertEqual(r_tree.status_code, 200)
                    self.assertEqual(r_tree.json()["repo_id"], "demo")
                    self.assertEqual(r_tree.json()["tree"][0]["path"], "src")

                    # 3. GET /graph/{repo_id}
                    r_graph = self.client.get("/api/v1/graph/demo")
                    self.assertEqual(r_graph.status_code, 200)
                    self.assertEqual(set(r_graph.json().keys()), {"repo_id", "nodes", "edges", "graph"})

                    # 4. GET /file/{repo_id}/{path}
                    r_file = self.client.get("/api/v1/file/demo/src/main.py")
                    self.assertEqual(r_file.status_code, 200)
                    self.assertEqual(
                        set(r_file.json().keys()),
                        {"file_path", "language", "content", "lines", "dependencies", "dependents"},
                    )

                    # 5. GET /summary/{repo_id}/file?file_path=...
                    r_sum = self.client.get("/api/v1/summary/demo/file", params={"file_path": "src/main.py"})
                    self.assertEqual(r_sum.status_code, 200)
                    self.assertEqual(
                        set(r_sum.json().keys()),
                        {"file_path", "language", "summary", "dependencies", "dependents"},
                    )

                    # 6. GET /sessions/{repo_id}
                    r_sessions = self.client.get("/api/v1/sessions/demo")
                    self.assertEqual(r_sessions.status_code, 200)
                    self.assertEqual(len(r_sessions.json()["sessions"]), 1)

                    # 7. GET /sessions/{repo_id}/{id}
                    r_detail = self.client.get(f"/api/v1/sessions/demo/{sid}")
                    self.assertEqual(r_detail.status_code, 200)
                    self.assertEqual(set(r_detail.json().keys()), {"session", "messages"})

                    # 8. DELETE /sessions/{repo_id}/{id}
                    r_del = self.client.delete(f"/api/v1/sessions/demo/{sid}")
                    self.assertEqual(r_del.status_code, 200)
                    self.assertEqual(r_del.json(), {"status": "deleted"})
            finally:
                os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
