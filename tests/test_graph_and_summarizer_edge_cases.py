import tempfile
import unittest
from pathlib import Path

from app.graph.builder import build_graph
from app.graph.models import DependencyGraph, Edge
from app.graph.traversal import (
    get_all_dependents,
    get_all_reachable,
    get_dependencies,
    get_dependents,
    trace_path,
)
from app.summarizer.repo_summarizer import _parse_file_summaries


class TestGraphTraversalEdgeCases(unittest.TestCase):
    def setUp(self):
        self.graph = DependencyGraph(
            nodes=["a.py", "b.py", "c.py", "isolated.py"],
            edges=[
                Edge(source="a.py", target="b.py", import_name="b"),
                Edge(source="b.py", target="c.py", import_name="c"),
                Edge(source="c.py", target="a.py", import_name="a"),  # cycle
            ],
            adjacency={"a.py": ["b.py"], "b.py": ["c.py"], "c.py": ["a.py"], "isolated.py": []},
            reverse={"a.py": ["c.py"], "b.py": ["a.py"], "c.py": ["b.py"], "isolated.py": []},
        )

    def test_trace_path_handles_cycles_and_unreachable(self):
        self.assertEqual(trace_path(self.graph, "a.py", "c.py"), ["a.py", "b.py", "c.py"])
        self.assertEqual(trace_path(self.graph, "a.py", "a.py"), ["a.py"])
        self.assertIsNone(trace_path(self.graph, "a.py", "isolated.py"))
        self.assertIsNone(trace_path(self.graph, "missing.py", "a.py"))

    def test_reachable_and_dependents_exclude_self_on_cycle(self):
        self.assertEqual(set(get_all_reachable(self.graph, "a.py")), {"b.py", "c.py"})
        self.assertEqual(set(get_all_dependents(self.graph, "a.py")), {"b.py", "c.py"})
        self.assertEqual(get_dependencies(self.graph, "isolated.py"), [])
        self.assertEqual(get_dependents(self.graph, "isolated.py"), [])


class TestGraphBuilderEdgeCases(unittest.TestCase):
    def test_parent_relative_imports_and_init_resolution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "pkg").mkdir()
            (root / "pkg" / "sub").mkdir()
            init_py = root / "pkg" / "__init__.py"
            helper_py = root / "pkg" / "helper.py"
            mod_py = root / "pkg" / "sub" / "mod.py"

            init_py.write_text("", encoding="utf-8")
            helper_py.write_text("X = 1\n", encoding="utf-8")
            mod_py.write_text("from ..helper import X\n", encoding="utf-8")

            graph = build_graph([str(init_py), str(helper_py), str(mod_py)], str(root))
            self.assertIn("pkg/helper.py", graph.adjacency.get("pkg/sub/mod.py", []))


class TestRepoSummarizerParsing(unittest.TestCase):
    def test_parse_file_summaries_handles_missing_section(self):
        parsed = _parse_file_summaries("No sections here", {}, DependencyGraph(nodes=[], edges=[], adjacency={}, reverse={}))
        self.assertEqual(parsed, [])


if __name__ == "__main__":
    unittest.main()
