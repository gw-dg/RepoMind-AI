"""
Phase 1 real-dependency integration test (PostgreSQL + FastAPI TestClient + SSE).
Skips automatically only if PostgreSQL is unreachable.
"""

import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import text

from app.db.engine import create_tables, get_engine
from app.db.session_store import delete_session, get_messages, get_session
from app.main import app


def _postgres_available() -> bool:
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        create_tables()
        return True
    except Exception:
        return False


@unittest.skipUnless(_postgres_available(), "PostgreSQL not reachable on localhost:5432")
class TestPhase1PostgresIntegration(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.created_session_ids: list[uuid.UUID] = []

    def tearDown(self):
        from app.db.engine import get_session_factory
        db = get_session_factory()()
        try:
            for sid in self.created_session_ids:
                delete_session(db, sid)
        finally:
            db.close()

    def test_real_postgres_multiturn_session_persistence_and_cross_repo_isolation(self):
        captured_histories: list[list[dict]] = []

        def fake_completion(**kwargs):
            captured_histories.append(list(kwargs["messages"]))
            turn = len(captured_histories)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"Turn {turn} reply", tool_calls=None))]
            )

        with patch("app.api.routes_v1.collection_exists", return_value=True), \
             patch("app.agent.agent.rate_limited_completion", side_effect=fake_completion):
            # Turn 1: create new session in real Postgres
            r1 = self.client.post("/api/v1/chat", json={"repo_id": "phase1-int-repo", "question": "First real question"})
            self.assertEqual(r1.status_code, 200)
            self.assertIn("event: session_created", r1.text)

            # Extract session_id from GET /sessions/phase1-int-repo
            sess_list = self.client.get("/api/v1/sessions/phase1-int-repo").json()["sessions"]
            self.assertTrue(len(sess_list) >= 1)
            sid = sess_list[0]["id"]
            self.created_session_ids.append(uuid.UUID(sid))

            # Turn 2: follow-up on same real session
            r2 = self.client.post(
                "/api/v1/chat",
                json={"repo_id": "phase1-int-repo", "question": "Second real question", "session_id": sid},
            )
            self.assertEqual(r2.status_code, 200)

            # Cross-repo access to that real session must return 403
            r_cross_chat = self.client.post(
                "/api/v1/chat",
                json={"repo_id": "other-repo", "question": "Leak?", "session_id": sid},
            )
            self.assertEqual(r_cross_chat.status_code, 403)
            self.assertEqual(self.client.get(f"/api/v1/sessions/other-repo/{sid}").status_code, 403)
            self.assertEqual(self.client.delete(f"/api/v1/sessions/other-repo/{sid}").status_code, 403)

            # Verify exact DB state: 4 messages (user1, assistant1, user2, assistant2)
            detail = self.client.get(f"/api/v1/sessions/phase1-int-repo/{sid}")
            self.assertEqual(detail.status_code, 200)
            msgs = detail.json()["messages"]
            self.assertEqual(
                [(m["role"], m["content"]) for m in msgs],
                [
                    ("user", "First real question"),
                    ("assistant", "Turn 1 reply"),
                    ("user", "Second real question"),
                    ("assistant", "Turn 2 reply"),
                ],
            )

            # Verify Turn 2 sent current question exactly once
            turn2_non_sys = [m for m in captured_histories[1] if m["role"] != "system"]
            self.assertEqual(
                turn2_non_sys,
                [
                    {"role": "user", "content": "First real question"},
                    {"role": "assistant", "content": "Turn 1 reply"},
                    {"role": "user", "content": "Second real question"},
                ],
            )

            # Delete session in real Postgres, then verify 404
            r_del = self.client.delete(f"/api/v1/sessions/phase1-int-repo/{sid}")
            self.assertEqual(r_del.status_code, 200)
            r_after_del = self.client.post(
                "/api/v1/chat",
                json={"repo_id": "phase1-int-repo", "question": "After delete", "session_id": sid},
            )
            self.assertEqual(r_after_del.status_code, 404)


if __name__ == "__main__":
    unittest.main()
