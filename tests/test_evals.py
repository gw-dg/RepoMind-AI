import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.config.llm import _extract_retry_after, rate_limited_completion
from evals.metrics import (
    check_citation_grounding,
    check_negative_rejection,
    compute_chunker_and_graph_metrics,
    compute_tool_recall,
    hit_rate_at_k,
    judge_answer_with_llm,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evals.run_eval import evaluate_agent, evaluate_retrieval, load_dataset


class TestEvalIRMetrics(unittest.TestCase):
    def test_precision_recall_hit_mrr_ndcg(self):
        retrieved = ["a.py", "b.py", "a.py", "c.py", "d.py"]
        relevant = {"b.py", "d.py"}

        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 5), 2 / 5)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 5), 1.0)
        self.assertEqual(hit_rate_at_k(retrieved, relevant, 1), 0.0)
        self.assertEqual(hit_rate_at_k(retrieved, relevant, 2), 1.0)
        self.assertAlmostEqual(reciprocal_rank(retrieved, relevant), 0.5)
        # Deduped list is [a.py(1), b.py(2), c.py(3), d.py(4)], so ndcg <= 1.0
        score = ndcg_at_k(retrieved, relevant, 5)
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)


class TestEvalGroundingAndChunkerMetrics(unittest.TestCase):
    def test_citation_grounding_detects_hallucinated_files(self):
        repo_files = {"app/api/routes_v1.py", "app/agent/agent.py"}
        tool_text = "Found match in app/api/routes_v1.py at line 42."
        answer = "Check `app/api/routes_v1.py` and `app/fake/nonexistent.py`."

        res = check_citation_grounding(answer, repo_files, tool_text)
        self.assertEqual(res["valid_repo_files"], ["app/api/routes_v1.py"])
        self.assertEqual(res["hallucinated_files"], ["app/fake/nonexistent.py"])
        self.assertEqual(res["repo_grounding_rate"], 0.5)
        self.assertEqual(res["tool_grounding_rate"], 0.5)

    def test_negative_rejection_and_tool_recall(self):
        self.assertTrue(check_negative_rejection("I couldn't find any Redis config in this repository."))
        self.assertFalse(check_negative_rejection("Redis is configured on port 6379."))
        self.assertAlmostEqual(compute_tool_recall(["search_code", "list_files"], ["search_code"]), 1.0)
        self.assertAlmostEqual(compute_tool_recall(["list_files"], ["search_code", "trace_path"]), 0.0)

    def test_chunker_and_graph_metrics_on_sample_repo(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "app").mkdir()
            (root / "app" / "b.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
            (root / "app" / "a.py").write_text("from .b import helper\n\ndef main():\n    return helper()\n", encoding="utf-8")

            stats = compute_chunker_and_graph_metrics(str(root))
            self.assertEqual(stats["supported_language_files"], 2)
            self.assertEqual(stats["chunked_files"], 2)
            self.assertEqual(stats["ast_parse_coverage"], 1.0)
            self.assertGreaterEqual(stats["graph_edges"], 1)


class TestEvalRunnersWithMocks(unittest.TestCase):
    def test_dataset_is_valid_json(self):
        items = load_dataset("evals/dataset.json")
        self.assertGreaterEqual(len(items), 10)
        for item in items:
            self.assertIn("id", item)
            self.assertIn("question", item)

    def test_evaluate_retrieval_and_agent_mocked(self):
        dataset = [
            {
                "id": "q1",
                "category": "security",
                "question": "How is path traversal blocked?",
                "expected_files": ["app/api/routes_v1.py"],
                "expected_symbols": ["_resolve_repo_file"],
                "expected_tools": ["search_code"],
                "is_unanswerable": False,
                "reference_answer": "_resolve_repo_file blocks traversal.",
            },
            {
                "id": "q2",
                "category": "negative",
                "question": "Where is Stripe?",
                "expected_files": [],
                "expected_symbols": [],
                "expected_tools": ["search_code"],
                "is_unanswerable": True,
                "reference_answer": "Not present.",
            },
        ]

        mock_ret = [
            SimpleNamespace(file_path="app/api/routes_v1.py", name="_resolve_repo_file", score=0.95)
        ]
        mock_agent_ok = SimpleNamespace(
            answer="See `app/api/routes_v1.py`.",
            tool_calls=[SimpleNamespace(tool="search_code", args={}, result="app/api/routes_v1.py _resolve_repo_file")],
            iterations=2,
        )
        mock_agent_neg = SimpleNamespace(
            answer="I couldn't find Stripe in this repository.",
            tool_calls=[SimpleNamespace(tool="search_code", args={}, result="No results")],
            iterations=2,
        )

        with patch("evals.run_eval.retrieve", return_value=mock_ret):
            ret_report = evaluate_retrieval(dataset, "demo", k=5)
        self.assertEqual(ret_report["summary"]["file_recall@5"], 1.0)
        self.assertEqual(ret_report["summary"]["symbol_recall@5"], 1.0)

        mock_judge_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                "faithfulness": 1.0,
                "answer_relevance": 0.9,
                "correctness": 0.95,
                "reasoning": "Grounded.",
            })))]
        )
        with patch("evals.run_eval.run_agent", side_effect=[mock_agent_ok, mock_agent_neg]), \
             patch("evals.metrics.litellm.completion", return_value=mock_judge_resp):
            agent_report = evaluate_agent(
                dataset,
                "demo",
                repo_files={"app/api/routes_v1.py"},
                use_llm_judge=True,
            )

        self.assertEqual(agent_report["summary"]["avg_tool_recall"], 1.0)
        self.assertEqual(agent_report["summary"]["avg_repo_citation_grounding"], 1.0)
        self.assertEqual(agent_report["summary"]["negative_rejection_rate"], 1.0)
        self.assertEqual(agent_report["summary"]["avg_faithfulness"], 1.0)

    def test_judge_answer_clamps_scores(self):
        mock_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='```json\n{"faithfulness": 1.5, "answer_relevance": -0.2, "correctness": 0.8, "reasoning": "ok"}\n```'))]
        )
        with patch("evals.metrics.litellm.completion", return_value=mock_resp):
            res = judge_answer_with_llm("q", "ctx", "ans", "ref")
        self.assertEqual(res["faithfulness"], 1.0)
        self.assertEqual(res["answer_relevance"], 0.0)
        self.assertEqual(res["correctness"], 0.8)


class TestRateLimitedCompletion(unittest.TestCase):
    def test_extract_retry_after_parses_seconds_and_ms(self):
        self.assertAlmostEqual(_extract_retry_after(Exception("Please try again in 12.5s."), 30.0), 13.0)
        self.assertAlmostEqual(_extract_retry_after(Exception("Please try again in 500ms."), 30.0), 1.0)
        self.assertAlmostEqual(_extract_retry_after(Exception("Generic rate limit"), 30.0), 30.0)

    def test_retries_on_rate_limit_error(self):
        import litellm

        rate_err = litellm.RateLimitError(
            message="Rate limit reached, try again in 2s",
            llm_provider="groq",
            model="groq/test",
        )
        ok_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
        mock_limiter = SimpleNamespace(wait_if_needed=lambda: None, wait_on_retry=lambda d: None)

        with patch("app.config.llm._get_llm_limiter", return_value=mock_limiter), \
             patch("app.config.llm._wait_for_tpm_budget"), \
             patch("app.config.llm.litellm.completion", side_effect=[rate_err, ok_resp]) as mock_comp:
            res = rate_limited_completion(model="groq/test", messages=[{"role": "user", "content": "hi"}])

        self.assertEqual(res.choices[0].message.content, "ok")
        self.assertEqual(mock_comp.call_count, 2)

    def test_retries_on_service_unavailable_503(self):
        import litellm

        err_503 = litellm.ServiceUnavailableError(
            message="503 UNAVAILABLE",
            llm_provider="gemini",
            model="gemini/gemini-2.5-flash",
        )
        ok_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok-503"))])
        mock_limiter = SimpleNamespace(wait_if_needed=lambda: None, wait_on_retry=lambda d: None)

        with patch("app.config.llm._get_llm_limiter", return_value=mock_limiter), \
             patch("app.config.llm._wait_for_tpm_budget"), \
             patch("app.config.llm.litellm.completion", side_effect=[err_503, ok_resp]) as mock_comp:
            res = rate_limited_completion(model="gemini/gemini-2.5-flash", messages=[{"role": "user", "content": "hi"}])

        self.assertEqual(res.choices[0].message.content, "ok-503")
        self.assertEqual(mock_comp.call_count, 2)


if __name__ == "__main__":
    unittest.main()
