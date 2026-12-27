import os
import tempfile
import unittest
from pathlib import Path

from app.graph.builder import build_graph
from app.repo_extractor.file_filter import filter_files


class TestFileFilterRegression(unittest.TestCase):
    def test_legitimate_files_with_ignored_substrings_are_not_excluded(self):
        """Files like builder.py, distribution.py, targeting.py must not be filtered out."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            keep_files = [
                root / "app" / "builder.py",
                root / "app" / "distribution.py",
                root / "app" / "targeting.py",
            ]
            skip_files = [
                root / "node_modules" / "pkg" / "index.js",
                root / ".git" / "HEAD",
                root / "dist" / "bundle.js",
                root / "build" / "output.js",
            ]
            for f in keep_files + skip_files:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("x = 1\n", encoding="utf-8")

            all_paths = [str(f) for f in keep_files + skip_files]
            filtered = filter_files(all_paths)

            for f in keep_files:
                self.assertIn(str(f), filtered, f"{f.name} should not be excluded")
            for f in skip_files:
                self.assertNotIn(str(f), filtered, f"{f} should be excluded")


class TestGraphBuilderRegression(unittest.TestCase):
    def test_paths_are_posix_normalized(self):
        """All graph nodes, edges, and adjacency keys must use forward slashes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pkg = root / "app"
            pkg.mkdir()
            a_py = pkg / "a.py"
            b_py = pkg / "b.py"
            b_py.write_text("VALUE = 42\n", encoding="utf-8")
            a_py.write_text("from .b import VALUE\n", encoding="utf-8")

            graph = build_graph([str(a_py), str(b_py)], str(root))

            for node in graph.nodes:
                self.assertNotIn("\\", node)
            self.assertIn("app/a.py", graph.adjacency)
            self.assertIn("app/b.py", graph.adjacency["app/a.py"])
            self.assertIn("app/a.py", graph.reverse["app/b.py"])

    def test_js_ts_relative_imports_produce_edges(self):
        """JS/TS ES module imports must resolve to dependency graph edges."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            src = root / "src"
            src.mkdir()
            index_ts = src / "index.ts"
            foo_ts = src / "foo.ts"
            bar_ts = src / "bar.ts"
            baz_ts = src / "baz.ts"
            setup_ts = src / "setup.ts"

            for f in (foo_ts, bar_ts, baz_ts, setup_ts):
                f.write_text("export const x = 1;\n", encoding="utf-8")

            index_ts.write_text(
                "import foo from './foo';\n"
                "import { bar } from './bar';\n"
                "import * as baz from './baz';\n"
                "import './setup';\n",
                encoding="utf-8",
            )

            files = [str(index_ts), str(foo_ts), str(bar_ts), str(baz_ts), str(setup_ts)]
            graph = build_graph(files, str(root))

            deps = set(graph.adjacency.get("src/index.ts", []))
            self.assertEqual(
                deps,
                {"src/foo.ts", "src/bar.ts", "src/baz.ts", "src/setup.ts"},
            )


if __name__ == "__main__":
    unittest.main()
