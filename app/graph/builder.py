"""
Graph Builder — parses imports from AST to build a file dependency graph.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..chunker.language_loader import LanguageLoader, get_loader
from ..chunker.query_loader import get_query_loader
from ..chunker.utils.tree_sitter_compat import TreeSitterQueryCompat
from .models import DependencyGraph, Edge

# Query names that extract imports per language
_IMPORT_QUERIES: dict[str, list[str]] = {
    "python": ["imports"],
    "javascript": ["imports"],
    "typescript": ["imports"],
    "java": ["import"],
    "go": ["import"],
    "rust": ["mod"],
    "c": ["imports"],
    "cpp": ["imports"],
    "ruby": ["RUBY_REQUIRE_QUERY"],
    "php": ["PHP_USE_QUERY"],
    "kotlin": ["functions"],  # no import query, skip gracefully
    "csharp": ["using"],
    "css": [],
    "html": [],
    "yaml": [],
    "markdown": [],
    "sql": [],
}


def _parse_module_name(import_text: str) -> str:
    """
    Extract the module name from an import statement.

    "from .repo_cloner import clone_repo" → ".repo_cloner"
    "from ..config import X"              → "..config"
    "import os"                           → "os"
    "from pathlib import Path"            → "pathlib"
    "clone_repo"                          → "" (just a name, skip)
    """
    text = import_text.strip()

    if text.startswith("from "):
        # "from .repo_cloner import X" → ".repo_cloner"
        parts = text.split()
        if len(parts) >= 2:
            return parts[1]
        return ""

    if text.startswith("import "):
        # "import os" → "os"
        parts = text.split()
        if len(parts) >= 2:
            return parts[1].rstrip(",")
        return ""

    # Include-style (#include "file.h"), require, use, etc.
    for prefix in ("#include", "require", "use "):
        if text.startswith(prefix):
            remainder = text[len(prefix):].strip().strip("\"'<>;()")
            return remainder

    return ""


def _resolve_import(
    module_name: str,
    source_file: str,
    repo_files: set[str],
) -> str | None:
    """
    Try to resolve a module name to an actual file in the repo.
    """
    if not module_name:
        return None

    source_dir = str(Path(source_file).parent)

    # Relative imports (Python style: starts with dots)
    if module_name.startswith("."):
        dots = 0
        for ch in module_name:
            if ch == ".":
                dots += 1
            else:
                break

        module_part = module_name[dots:].split(".")[0] if module_name[dots:] else ""
        if not module_part:
            return None

        resolved_dir = source_dir
        for _ in range(dots - 1):
            resolved_dir = str(Path(resolved_dir).parent)

        candidates = [
            os.path.join(resolved_dir, f"{module_part}.py"),
            os.path.join(resolved_dir, module_part, "__init__.py"),
            os.path.join(resolved_dir, f"{module_part}.js"),
            os.path.join(resolved_dir, f"{module_part}.ts"),
            os.path.join(resolved_dir, f"{module_part}.go"),
        ]

        for candidate in candidates:
            normalized = os.path.normpath(candidate)
            if normalized in repo_files:
                return normalized
        return None

    # Absolute imports: try to map to repo files
    parts = module_name.split(".")
    for i in range(len(parts), 0, -1):
        module_path = os.path.join(*parts[:i])
        candidates = [
            f"{module_path}.py",
            os.path.join(module_path, "__init__.py"),
            f"{module_path}.js",
            f"{module_path}.ts",
        ]
        for candidate in candidates:
            normalized = os.path.normpath(candidate)
            if normalized in repo_files:
                return normalized

    return None


def _extract_import_texts(
    source_bytes: bytes,
    language: str,
    lang_obj: object,
) -> list[str]:
    """Extract raw import text strings from a file using AST queries."""
    ql = get_query_loader()
    loader = get_loader()

    parser = loader.create_parser(language)
    if parser is None:
        return []

    tree = parser.parse(source_bytes)
    if tree is None or tree.root_node is None:
        return []

    query_names = _IMPORT_QUERIES.get(language, [])
    import_texts: list[str] = []

    for qname in query_names:
        query_str = ql.get_query(language, qname)
        if not query_str:
            continue

        captures = TreeSitterQueryCompat.safe_execute_query(
            lang_obj, query_str, tree.root_node
        )

        for node, cname in captures:
            # Only take module/statement level captures
            lower = cname.lower()
            if any(kw in lower for kw in ("module", "name", "statement", "from", "import")):
                text = source_bytes[node.start_byte:node.end_byte].decode(
                    "utf-8", errors="replace"
                ).strip()
                if text:
                    import_texts.append(text)

    return import_texts


def build_graph(
    file_paths: list[str],
    repo_root: str,
) -> DependencyGraph:
    """
    Build a dependency graph from a list of repo files.

    Args:
        file_paths: List of file paths in the repo.
        repo_root: Root directory of the repo.

    Returns:
        DependencyGraph with nodes, edges, and adjacency lists.
    """
    loader = get_loader()

    # Normalize all paths relative to repo_root
    rel_paths: list[str] = []
    for fp in file_paths:
        try:
            rel = os.path.relpath(fp, repo_root)
        except ValueError:
            rel = fp
        rel_paths.append(os.path.normpath(rel))

    repo_files = set(rel_paths)
    edges: list[Edge] = []
    seen_edges: set[tuple[str, str]] = set()
    adjacency: dict[str, list[str]] = {f: [] for f in rel_paths}
    reverse: dict[str, list[str]] = {f: [] for f in rel_paths}

    for file_path, rel_path in zip(file_paths, rel_paths):
        language = LanguageLoader.detect_language(file_path)
        if language is None:
            continue

        lang_obj = loader.load_language(language)
        if lang_obj is None:
            continue

        try:
            with open(file_path, "rb") as f:
                source_bytes = f.read()
        except (OSError, IOError):
            continue

        import_texts = _extract_import_texts(source_bytes, language, lang_obj)

        for imp_text in import_texts:
            module_name = _parse_module_name(imp_text)
            target = _resolve_import(module_name, rel_path, repo_files)
            if target and target != rel_path:
                # Deduplicate edges
                edge_key = (rel_path, target)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    edges.append(Edge(source=rel_path, target=target, import_name=imp_text))

                    if target not in adjacency[rel_path]:
                        adjacency[rel_path].append(target)
                    if target not in reverse:
                        reverse[target] = []
                    if rel_path not in reverse[target]:
                        reverse[target].append(rel_path)

    return DependencyGraph(
        nodes=rel_paths,
        edges=edges,
        adjacency=adjacency,
        reverse=reverse,
    )
