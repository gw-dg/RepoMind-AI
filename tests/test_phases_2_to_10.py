"""
Unified regression & acceptance test suite for RepoMind Phases 2-10:
- Phase 2: Ingestion filtering, secret scanning, graph/summary consistency,
           collision-resistant repo identity, secure cloning, shared Qdrant client
- Phase 3: Contiguous grouping, byte-span dedup, Markdown/HTML/YAML chunking,
           fallback languages, active/legacy classification, deterministic IDs
- Phase 4: Sparse BM25 tokenization, hybrid RRF prefetch + metadata ranking vs dense
- Phase 5: Agent duplicate-call caching, file line-range slicing, traceability
- Phase 6: Strict citations (files/lines/symbols), claim-level faithfulness,
           tool precision/duplicate rates, semantic negative classification
- Phase 7: Favicon asset size target & frontend source/API contract checks
- Phase 8: Safe versioned reindexing, sensitivity check, and rollback alias
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.agent.agent import act_node, run_agent
from app.agent.tools import TOOL_DEFINITIONS, execute_tool, get_file_chunks
from app.api.routes_v1 import _run_pipeline_background
from app.chunker.chunk_builder import MAX_GROUP_LINE_GAP, chunk_file
from app.indexer.indexer import deterministic_chunk_id, index_chunks
from app.indexer.migration import (
    build_local_repo_chunks,
    rollback_collection_alias,
    safe_reindex_to_version,
    verify_collection_has_no_sensitive_files,
)
from app.indexer.progress import progress_store
from app.indexer.sparse import text_to_sparse_vector, tokenize_code_and_text
from app.indexer.store import (
    close_qdrant_client,
    get_qdrant_client,
    set_qdrant_client,
)
from app.main import app, lifespan
from app.pipeline import classify_repo_code_status
from app.repo_extractor.file_filter import (
    get_eligible_repo_files,
    is_sensitive_filename,
    scan_and_sanitize_secrets,
)
from app.repo_extractor.repo_cloner import canonical_repo_id, clone_repo, normalize_git_url
from app.retriever.retriever import retrieve
from evals.metrics import (
    check_citation_grounding,
    check_negative_rejection,
    compute_tool_metrics,
    judge_answer_with_llm,
)
from evals.run_eval import load_dataset


class TestPhase2IngestionSecurityAndRepoManagement(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        set_qdrant_client(None)

    def test_centralized_filter_excludes_secrets_binaries_and_allows_config_and_sanitized_templates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "app").mkdir()
            (root / "node_modules" / "pkg").mkdir(parents=True)
            (root / ".git").mkdir()

            (root / "app" / "main.py").write_text("print('ok')\n", encoding="utf-8")
            (root / "docker-compose.yml").write_text("services:\n  api:\n    image: py\n", encoding="utf-8")
            (root / "package.json").write_text('{"name": "demo"}\n', encoding="utf-8")
            (root / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
            (root / ".env").write_text("SECRET=should_never_leak\n", encoding="utf-8")
            (root / ".env.production").write_text("DB_PASS=secret\n", encoding="utf-8")
            (root / "private.pem").write_text("-----BEGIN RSA PRIVATE KEY-----\nabc", encoding="utf-8")
            (root / "server.key").write_text("keydata", encoding="utf-8")
            (root / "node_modules" / "pkg" / "index.js").write_text("module.exports={}", encoding="utf-8")
            (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
            (root / "app" / "logo.bin").write_bytes(b"ELF\x00\x01\x02")
            (root / ".env.example").write_text("API_KEY=your_key_here\nDEBUG=true\n", encoding="utf-8")

            eligible = {
                Path(p).resolve().relative_to(root.resolve()).as_posix()
                for p in get_eligible_repo_files(root)
            }
            self.assertIn("app/main.py", eligible)
            self.assertIn("docker-compose.yml", eligible)
            self.assertIn("package.json", eligible)
            self.assertIn("pyproject.toml", eligible)
            self.assertIn(".env.example", eligible)

            self.assertNotIn(".env", eligible)
            self.assertNotIn(".env.production", eligible)
            self.assertNotIn("private.pem", eligible)
            self.assertNotIn("server.key", eligible)
            self.assertNotIn("node_modules/pkg/index.js", eligible)
            self.assertNotIn(".git/config", eligible)
            self.assertNotIn("app/logo.bin", eligible)

    def test_secret_scanner_redacts_templates_excludes_code_and_never_logs_secret(self):
        fake_secret = "gsk_" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
        with self.assertLogs("app.repo_extractor.file_filter", level="WARNING") as cm:
            excl_code, _, rules_code = scan_and_sanitize_secrets(f'KEY = "{fake_secret}"\n', "app/cfg.py")
            excl_tpl, sanitized_tpl, rules_tpl = scan_and_sanitize_secrets(f"GROQ_API_KEY={fake_secret}\n", ".env.example")

        self.assertTrue(excl_code)
        self.assertIn("groq_api_key", rules_code)
        self.assertFalse(excl_tpl)
        self.assertIn("<REDACTED_SECRET>", sanitized_tpl)
        self.assertNotIn(fake_secret, sanitized_tpl)
        self.assertTrue(rules_tpl)
        for log_line in cm.output:
            self.assertNotIn(fake_secret, log_line)

    def test_treelist_and_file_endpoints_block_sensitive_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir) / "repos" / "demo-sec"
            repo_dir.mkdir(parents=True)
            (repo_dir / "app.py").write_text("x = 1\n", encoding="utf-8")
            (repo_dir / ".env").write_text("API_KEY=supersecret\n", encoding="utf-8")
            (repo_dir / "tls.key").write_text("key", encoding="utf-8")

            with patch("app.api.routes_v1.get_settings", return_value=SimpleNamespace(clone_path=str(Path(tmpdir) / "repos"), extra_ignored_dirs=[])):
                tree_resp = self.client.get("/api/v1/treelist/demo-sec")
                self.assertEqual(tree_resp.status_code, 200)
                names = [n["name"] for n in tree_resp.json()["tree"]]
                self.assertIn("app.py", names)
                self.assertNotIn(".env", names)
                self.assertNotIn("tls.key", names)

                env_resp = self.client.get("/api/v1/file/demo-sec/.env")
                self.assertEqual(env_resp.status_code, 403)
                self.assertNotIn("supersecret", env_resp.text)

    def test_pipeline_background_records_stage_warnings_without_swallowing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir) / "repo"
            repo_dir.mkdir()
            (repo_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")
            (repo_dir / ".env").write_text("SECRET=1\n", encoding="utf-8")

            repo_id = "orgA__app-12345678"
            job_id = progress_store.create(repo_id)
            fake_pipeline = SimpleNamespace(
                repo_name=repo_id,
                repo_path=str(repo_dir),
                total_chunks=1,
                chunks=[],
            )
            fake_idx = SimpleNamespace(errors=[], indexed_chunks=1)

            try:
                with patch("app.api.routes_v1.process_repo", return_value=fake_pipeline), \
                     patch("app.api.routes_v1.index_repo", return_value=fake_idx), \
                     patch("app.api.routes_v1.build_graph", side_effect=RuntimeError("graph boom")) as mock_bg, \
                     patch("app.api.routes_v1.summarize_repo", return_value=SimpleNamespace(model_dump=lambda: {"summary": "ok", "file_summaries": []})), \
                     patch("app.api.routes_v1.embed_single", return_value=[0.1, 0.2]), \
                     patch("app.api.routes_v1.store_special_chunk"), \
                     self.assertLogs("app.api.routes_v1", level="ERROR") as log_cm:
                    _run_pipeline_background(repo_id, "https://github.com/orgA/app.git", job_id)

                # build_graph only received filtered eligible files (no .env)
                passed_files = mock_bg.call_args[0][0]
                self.assertFalse(any(p.endswith(".env") for p in passed_files))

                job = progress_store.get(repo_id)
                self.assertEqual(job.status, "done")
                self.assertIn("partial warnings", job.message)
                self.assertIn("graph", job.message)
                self.assertTrue(any("graph boom" in line for line in log_cm.output))
            finally:
                progress_store.remove(repo_id)

    def test_repo_identity_prevents_owner_collisions(self):
        id_a = canonical_repo_id("https://github.com/orgA/app.git")
        id_b = canonical_repo_id("https://github.com/orgB/app.git")
        id_a2 = canonical_repo_id("https://github.com/orgA/app/")
        self.assertNotEqual(id_a, id_b)
        self.assertEqual(id_a, id_a2)
        self.assertTrue(id_a.startswith("orgA__app-"))
        self.assertTrue(id_b.startswith("orgB__app-"))

    def test_secure_git_cloning_blocks_unsafe_urls_and_private_ips(self):
        unsafe_urls = [
            "",
            "--upload-pack=evil",
            "https://github.com/org/repo --config=evil",
            "file:///etc/passwd",
            "/local/path/repo",
            "http://github.com/org/repo",
            "https://user:pass@github.com/org/repo",
            "https://evil.example.com/org/repo",
            "https://github.com:8443/org/repo",
            "https://127.0.0.1/org/repo",
        ]
        for bad in unsafe_urls:
            with self.subTest(url=bad):
                with self.assertRaises(ValueError):
                    normalize_git_url(bad)

        # Private DNS resolution (DNS rebinding / SSRF) must be blocked in clone_repo
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("app.repo_extractor.repo_cloner.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("169.254.169.254", 443))]):
                with self.assertRaises(ValueError):
                    clone_repo("https://github.com/org/repo", tmpdir)

        # Failed clone must preserve any existing repo directory intact
        with tempfile.TemporaryDirectory() as tmpdir:
            ident = normalize_git_url("https://github.com/org/repo")
            existing = Path(tmpdir) / ident.repo_id
            existing.mkdir(parents=True)
            sentinel = existing / "keep.txt"
            sentinel.write_text("existing-data", encoding="utf-8")

            import subprocess
            with patch("app.repo_extractor.repo_cloner.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("140.82.121.4", 443))]), \
                 patch("app.repo_extractor.repo_cloner.subprocess.run", side_effect=subprocess.CalledProcessError(1, "git", stderr="network down")):
                with self.assertRaises(RuntimeError):
                    clone_repo("https://github.com/org/repo", tmpdir)
            self.assertTrue(sentinel.exists())

    def test_qdrant_client_reused_and_closed_on_shutdown(self):
        with patch("app.indexer.store.QdrantClient") as mock_ctor:
            mock_instance = MagicMock()
            mock_ctor.return_value = mock_instance
            set_qdrant_client(None)
            c1 = get_qdrant_client()
            c2 = get_qdrant_client()
            self.assertIs(c1, c2)
            mock_ctor.assert_called_once()
            close_qdrant_client()
            mock_instance.close.assert_called_once()


class TestPhase3ChunkerCorrectnessAndMetadata(unittest.TestCase):
    def test_non_contiguous_imports_and_variables_are_not_merged(self):
        lines = ["import os", "import sys"]
        lines.extend([""] * (MAX_GROUP_LINE_GAP + 4))
        lines.extend(["def middle():", "    return 1", ""])
        lines.extend([""] * (MAX_GROUP_LINE_GAP + 2))
        lines.append("import json")
        code = "\n".join(lines).encode("utf-8")

        chunks = chunk_file("app/sample.py", code)
        imp_chunks = [c for c in chunks if c.element_type == "import"]
        self.assertEqual(len(imp_chunks), 2)
        self.assertLessEqual(imp_chunks[0].end_line, 2)
        self.assertGreater(imp_chunks[1].start_line, 8)

    def test_same_line_distinct_declarations_preserved_via_byte_spans(self):
        js_code = b"const alpha = 1; const beta = 2;\n"
        chunks = chunk_file("src/inline.js", js_code)
        var_chunks = [c for c in chunks if c.element_type == "variable"]
        self.assertTrue(var_chunks)
        combined = "\n".join(c.raw_code for c in var_chunks)
        self.assertIn("alpha", combined)
        self.assertIn("beta", combined)

        ts_fn = b"function one() { return 1; } function two() { return 2; }\n"
        fn_chunks = [c for c in chunk_file("src/one_line.ts", ts_fn) if c.element_type == "function"]
        self.assertEqual({c.name for c in fn_chunks}, {"one", "two"})

    def test_markdown_classified_as_documentation_not_code(self):
        md = b"# Architecture\n\nUses [Qdrant](https://qdrant.tech).\n\n```python\ndef demo():\n    pass\n```\n"
        chunks = chunk_file("README.md", md)
        non_overview = [c for c in chunks if c.element_type != "file_overview"]
        types = {c.element_type for c in non_overview}
        self.assertIn("doc_section", types)
        self.assertIn("code_example", types)
        self.assertNotIn("class", types)
        self.assertNotIn("function", types)
        self.assertNotIn("import", types)
        for ch in chunks:
            if ch.element_type != "file_overview":
                self.assertEqual(ch.metadata.get("content_kind"), "documentation")

    def test_html_and_yaml_avoid_leaf_chunk_explosion(self):
        yaml_bytes = (
            b"services:\n"
            b"  qdrant:\n"
            b"    image: qdrant/qdrant\n"
            b"    ports:\n"
            b"      - '6333:6333'\n"
            b"  postgres:\n"
            b"    image: postgres:17\n"
            b"    ports:\n"
            b"      - '5432:5432'\n"
        )
        y_chunks = [c for c in chunk_file("docker-compose.yml", yaml_bytes) if c.element_type != "file_overview"]
        self.assertLessEqual(len(y_chunks), 4)
        self.assertTrue(all(c.element_type == "config_section" for c in y_chunks))

        html_bytes = b"<html><body><header><h1>Hi</h1><nav><a href='/'>Home</a></nav></header><main><p>Body</p></main></body></html>\n"
        h_chunks = [c for c in chunk_file("index.html", html_bytes) if c.element_type != "file_overview"]
        self.assertLessEqual(len(h_chunks), 5)
        self.assertTrue(all(c.element_type == "markup_section" for c in h_chunks))

    def test_fallback_languages_and_active_vs_legacy_classification(self):
        dockerfile = b"FROM python:3.12\nWORKDIR /app\n"
        d_chunks = chunk_file("Dockerfile", dockerfile)
        self.assertGreater(len(d_chunks), 0)
        self.assertEqual(d_chunks[0].metadata.get("chunk_strategy"), "line_fallback")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "app" / "api").mkdir(parents=True)
            (root / "app" / "rag").mkdir(parents=True)
            (root / "app" / "active_mod.py").write_text("def run(): return 1\n", encoding="utf-8")
            (root / "app" / "main.py").write_text("from app.active_mod import run\n", encoding="utf-8")
            (root / "app" / "rag" / "rag.py").write_text("def old(): return 0\n", encoding="utf-8")
            (root / "app" / "api" / "routes_repo.py").write_text("def legacy_ep(): pass\n", encoding="utf-8")

            files = [str(p) for p in root.rglob("*.py")]
            statuses = classify_repo_code_status(files, root)
            self.assertEqual(statuses["app/main.py"], "active")
            self.assertEqual(statuses["app/active_mod.py"], "active")
            self.assertEqual(statuses["app/rag/rag.py"], "legacy")
            self.assertEqual(statuses["app/api/routes_repo.py"], "legacy")

        # Deterministic IDs
        c1 = d_chunks[1]
        self.assertEqual(deterministic_chunk_id("r", c1), deterministic_chunk_id("r", c1))


class TestPhase4And5HybridRetrievalAndAgent(unittest.TestCase):
    def test_sparse_tokenizer_splits_identifiers_and_paths(self):
        tokens = tokenize_code_and_text("app/api/routes_v1.py _resolve_repo_file camelCaseName")
        self.assertIn("resolve", tokens)
        self.assertIn("routes", tokens)
        self.assertIn("camel", tokens)
        sv = text_to_sparse_vector("app/api/routes_v1.py _resolve_repo_file")
        self.assertGreater(len(sv.indices), 2)

    def test_hybrid_retrieval_prefers_exact_symbol_and_active_code_over_legacy(self):
        p_legacy = SimpleNamespace(
            score=0.80,
            payload={
                "text": "legacy answer handler",
                "file_path": "app/rag/rag.py",
                "element_type": "function",
                "name": "answer_question",
                "language": "python",
                "start_line": 1,
                "end_line": 10,
                "code_status": "legacy",
                "content_kind": "code",
            },
        )
        p_active = SimpleNamespace(
            score=0.72,
            payload={
                "text": "def _resolve_repo_file(repo_id, file_path): pass",
                "file_path": "app/api/routes_v1.py",
                "element_type": "function",
                "name": "_resolve_repo_file",
                "language": "python",
                "start_line": 70,
                "end_line": 83,
                "code_status": "active",
                "content_kind": "code",
            },
        )
        mock_client = MagicMock()
        mock_client.get_collection.return_value = SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors={"dense": object()}, sparse_vectors={"sparse": object()}))
        )
        mock_client.query_points.return_value = SimpleNamespace(points=[p_legacy, p_active])

        with patch("app.retriever.retriever.embed_single", return_value=[0.1, 0.2]), \
             patch("app.retriever.retriever._get_client", return_value=mock_client), \
             patch("app.retriever.retriever.collection_uses_hybrid_vectors", return_value=True):
            hits = retrieve("How does _resolve_repo_file work?", "RepoMind-AI", top_k=2, mode="hybrid")

        self.assertEqual(hits[0].file_path, "app/api/routes_v1.py")
        self.assertEqual(hits[0].name, "_resolve_repo_file")
        # Verified RRF prefetch used two Prefetch branches (dense + sparse)
        kwargs = mock_client.query_points.call_args.kwargs
        self.assertEqual(len(kwargs["prefetch"]), 2)

    def test_agent_caches_duplicate_tool_calls_and_records_traceability(self):
        state = {
            "repo_id": "demo",
            "repo_revision": "rev1",
            "question": "q",
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
            "tool_calls": [
                {"id": "t1", "tool": "search_code", "args": {"query": "auth"}, "pending": True},
                {"id": "t2", "tool": "search_code", "args": {"query": "auth"}, "pending": True},
            ],
            "tool_cache": {},
            "duplicate_tool_calls": 0,
            "final_answer": "",
            "iteration": 1,
            "on_tool_call": None,
        }
        with patch("app.agent.agent.execute_tool", return_value="auth.py line 10") as mock_exec:
            updated = act_node(state)

        mock_exec.assert_called_once_with("demo", "search_code", {"query": "auth"})
        self.assertEqual(updated["duplicate_tool_calls"], 1)
        self.assertFalse(updated["tool_calls"][0]["cached"])
        self.assertTrue(updated["tool_calls"][1]["cached"])
        self.assertIn("already executed in this run", updated["tool_calls"][1]["result"])

    def test_get_file_chunks_line_range_filtering(self):
        fake_chunks = [
            {"element_type": "function", "name": "f1", "start_line": 1, "end_line": 10, "text": "def f1(): pass"},
            {"element_type": "function", "name": "f2", "start_line": 50, "end_line": 70, "text": "def f2(): pass"},
        ]
        with patch("app.agent.tools.get_chunks_by_file", return_value=fake_chunks) as mock_get:
            res = get_file_chunks("demo", "app/a.py", start_line=45, end_line=75)
        mock_get.assert_called_once_with("demo", "app/a.py", start_line=45, end_line=75)
        self.assertIn("f1", res)  # mocked return passes straight through; filter lives in store.get_chunks_by_file

        # Verify run_agent traceability metadata
        mock_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="See `app/main.py`.", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        with patch("app.agent.agent.rate_limited_completion", return_value=mock_resp):
            agent_res = run_agent("demo", "What is in main?", chat_history=[])
        self.assertTrue(agent_res.trace_id)
        self.assertEqual(agent_res.token_usage["total_tokens"], 15)
        self.assertIn("app/main.py", agent_res.cited_files)


class TestPhase6And7And8EvalsFrontendMigration(unittest.TestCase):
    def test_strict_citation_grounding_and_line_symbol_validation(self):
        repo_files = {"app/a.py", "Dockerfile"}
        line_counts = {"app/a.py": 20, "Dockerfile": 5}
        symbols = {"app/a.py": {"my_func"}, "Dockerfile": set()}

        # 0 citations MUST NOT score 1.0 when citations_required=True
        missing = check_citation_grounding("It handles requests cleanly.", repo_files, "", citations_required=True)
        self.assertEqual(missing["repo_grounding_rate"], 0.0)
        self.assertEqual(missing["citation_coverage"], 0.0)
        self.assertEqual(missing["citation_precision"], 0.0)

        # Negative question with no citations returns N/A (None)
        na = check_citation_grounding("Not present.", repo_files, "", citations_required=False)
        self.assertIsNone(na["repo_grounding_rate"])
        self.assertIsNone(na["citation_coverage"])

        # Bad line range + hallucinated symbol caught
        checked = check_citation_grounding(
            "Check `app/a.py` (L10-L99), `Dockerfile`, and `fake_missing_fn` vs `my_func`.",
            repo_files,
            "app/a.py my_func Dockerfile",
            citations_required=True,
            file_line_counts=line_counts,
            file_symbols=symbols,
        )
        self.assertIn("Dockerfile", checked["valid_repo_files"])
        self.assertEqual(checked["line_range_accuracy"], 0.0)
        self.assertIn("fake_missing_fn", checked["hallucinated_symbols"])
        self.assertEqual(checked["symbol_grounding_rate"], 0.5)

    def test_claim_level_faithfulness_and_tool_and_negative_metrics(self):
        judge_json = json.dumps({
            "faithfulness": 0.99,  # intentionally different — claim labels must govern
            "answer_relevance": 0.9,
            "correctness": 0.8,
            "claims": [
                {"claim": "A", "label": "SUPPORTED", "evidence": "line 1"},
                {"claim": "B", "label": "INSUFFICIENT_EVIDENCE", "evidence": ""},
                {"claim": "C", "label": "UNSUPPORTED", "evidence": ""},
            ],
            "reasoning": "Only 1 of 3 supported.",
        })
        mock_resp = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=judge_json))])
        with patch("evals.metrics.rate_limited_completion", return_value=mock_resp):
            scored = judge_answer_with_llm("q", "ctx", "First claim here is long enough. Second claim is also long enough.", "ref")
        self.assertAlmostEqual(scored["faithfulness"], round(1 / 3, 4))

        tmetrics = compute_tool_metrics(
            [
                {"tool": "search_code", "args": {"query": "x"}, "cached": False},
                {"tool": "search_code", "args": {"query": "x"}, "cached": True},
                {"tool": "list_files", "args": {}, "cached": False},
            ],
            required_tools=["search_code"],
            optional_tools=[],
        )
        self.assertEqual(tmetrics["tool_recall"], 1.0)
        self.assertAlmostEqual(tmetrics["duplicate_call_rate"], round(1 / 3, 4))
        self.assertLess(tmetrics["tool_precision"], 1.0)

        self.assertTrue(check_negative_rejection("Redis and Celery are not actively implemented in this repository."))
        self.assertFalse(check_negative_rejection("Redis is actively configured in `app/cache.py`."))

        # Expanded dataset check (Phase 6.7)
        all_items = load_dataset("evals/dataset.json", suite="all")
        ext_items = load_dataset("evals/dataset.json", suite="extended")
        self.assertGreaterEqual(len(all_items), 20)
        self.assertGreaterEqual(len(ext_items), 6)

    def test_frontend_assets_and_race_error_lazy_guards(self):
        favicon_svg = Path("frontend/favicon/favicon.svg")
        self.assertTrue(favicon_svg.exists())
        self.assertLess(favicon_svg.stat().st_size, 100 * 1024, "Favicon SVG must be < 100KB")
        self.assertNotIn("data:image/png;base64", favicon_svg.read_text(encoding="utf-8"))

        chat_src = Path("frontend/src/app/components/chat-panel.tsx").read_text(encoding="utf-8")
        self.assertIn("historyController.abort()", chat_src)
        self.assertIn("if (cancelled) return;", chat_src)

        app_src = Path("frontend/src/app/App.tsx").read_text(encoding="utf-8")
        self.assertIn("isReposError", app_src)
        self.assertIn("refetchRepos", app_src)

        sidebar_src = Path("frontend/src/app/components/sessions-sidebar.tsx").read_text(encoding="utf-8")
        self.assertIn("enabled: isExpanded", sidebar_src)
        self.assertIn("enabled: isActive", sidebar_src)

    def test_safe_reindex_migration_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
            (root / ".env").write_text("API_KEY=secret\n", encoding="utf-8")

            chunks, safe_files, _ = build_local_repo_chunks(root)
            self.assertFalse(any(c.file_path == ".env" for c in chunks))
            self.assertTrue(any(Path(p).name == "app.py" for p in safe_files))

            with patch("app.indexer.migration.index_chunks", return_value=SimpleNamespace(errors=[], indexed_chunks=len(chunks))), \
                 patch("app.indexer.migration.embed_single", return_value=[0.1, 0.2]), \
                 patch("app.indexer.migration.store_special_chunk"), \
                 patch("app.indexer.migration.get_collection_info", return_value={"name": "repo_v2", "points_count": len(chunks)}), \
                 patch("app.indexer.migration.verify_collection_has_no_sensitive_files", return_value=[]), \
                 patch("app.indexer.migration.retrieve", return_value=[SimpleNamespace(file_path="app.py")]), \
                 patch("app.indexer.migration.collection_exists", return_value=False), \
                 patch("app.indexer.migration.switch_collection_alias") as mock_switch:
                res = safe_reindex_to_version(
                    repo_path=root,
                    logical_repo_id="repo",
                    target_collection="repo_v2",
                    alias_name="repo_alias",
                    smoke_query="hello",
                    include_eval_summary=False,
                )
                self.assertEqual(res["status"], "validated")
                self.assertTrue(res["switched_alias"])
                mock_switch.assert_called_once_with("repo_alias", "repo_v2")

                rollback_collection_alias("repo_alias", "repo_v1")
                self.assertEqual(mock_switch.call_count, 2)


if __name__ == "__main__":
    unittest.main()
