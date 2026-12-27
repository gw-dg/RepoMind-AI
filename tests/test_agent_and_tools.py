import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.agent.agent import MAX_ITERATIONS, think_node
from app.agent.tools import get_file_chunks, list_files


class TestAgentAndToolsRegression(unittest.TestCase):
    def test_list_files_includes_extensionless_files(self):
        """Extensionless files like Dockerfile and Makefile must appear in list_files()."""
        graph_payload = {
            "text": json.dumps({
                "nodes": ["app/main.py", "Dockerfile", "Makefile", "README.md"]
            })
        }
        with patch("app.agent.tools.get_special_chunk", return_value=graph_payload):
            output = list_files("demo")

        self.assertIn("Dockerfile", output)
        self.assertIn("Makefile", output)
        self.assertIn("app/main.py", output)

    def test_get_file_chunks_returns_all_chunks_beyond_20(self):
        """get_file_chunks must return all chunks for a file even if > 20 chunks exist."""
        # Build 25 mock Qdrant points for the target file
        mock_points = [
            SimpleNamespace(
                payload={
                    "file_path": "app/large.py",
                    "element_type": "function",
                    "name": f"fn_{i}",
                    "start_line": i * 10 + 1,
                    "end_line": i * 10 + 5,
                    "parent": None,
                    "text": f"def fn_{i}(): pass",
                }
            )
            for i in range(25)
        ]

        mock_client = MagicMock()
        mock_client.scroll.return_value = (mock_points, None)

        with patch("app.indexer.store._get_client", return_value=mock_client):
            output = get_file_chunks("demo", "app/large.py")

        self.assertIn("fn_0", output)
        self.assertIn("fn_24", output)

    def test_agent_allows_more_than_two_tool_rounds(self):
        """think_node must still provide tools at iteration >= 2 when below MAX_ITERATIONS."""
        state = {
            "repo_id": "demo",
            "question": "Trace auth flow",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Trace auth flow"},
                {"role": "assistant", "content": "", "tool_calls": []},
                {"role": "tool", "tool_call_id": "1", "content": "result"},
            ],
            "tool_calls": [],
            "final_answer": "",
            "iteration": 2,
        }
        assert MAX_ITERATIONS > 2

        mock_msg = SimpleNamespace(content="Final answer", tool_calls=None)
        mock_resp = SimpleNamespace(choices=[SimpleNamespace(message=mock_msg)])

        with patch("app.agent.agent.litellm.completion", return_value=mock_resp) as mock_comp:
            think_node(state)

        call_kwargs = mock_comp.call_args.kwargs
        self.assertIn("tools", call_kwargs, "Tools should still be available at iteration 2")


if __name__ == "__main__":
    unittest.main()
