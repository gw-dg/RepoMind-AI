#!/usr/bin/env python3
"""
Universal Chunk Builder

Takes raw tree-sitter AST nodes (from queries) and produces
LLM-ready text chunks with metadata for embedding and retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .language_loader import LanguageLoader, get_loader
from .query_loader import get_query_loader
from .utils.tree_sitter_compat import TreeSitterQueryCompat


# ---------------------------------------------------------------------------
# Chunk data model
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """A single embeddable unit of code with metadata."""

    text: str                       # LLM-ready content (metadata header + code)
    file_path: str                  # relative or absolute path
    language: str                   # "python", "go", etc.
    element_type: str               # "function", "class", "import", "file_overview", etc.
    name: str                       # element name ("get_user", "UserService", ...)
    start_line: int                 # 1-indexed
    end_line: int                   # 1-indexed
    parent: str | None = None       # parent class/struct name if applicable
    raw_code: str = ""              # the pure source code without metadata header
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Per-language query config
# ---------------------------------------------------------------------------
# Maps language → list of (query_name, element_type) pairs.
# element_type is the normalized category used in Chunk.element_type.
# Order matters: classes before functions so we can detect parent classes.

QUERY_MAP: dict[str, list[tuple[str, str]]] = {
    "python": [
        ("classes", "class"),
        ("functions", "function"),
        ("imports", "import"),
        ("variables", "variable"),
    ],
    "javascript": [
        ("classes", "class"),
        ("functions", "function"),
        ("imports", "import"),
        ("exports", "export"),
        ("variables", "variable"),
    ],
    "typescript": [
        ("classes", "class"),
        ("interfaces", "interface"),
        ("functions", "function"),
        ("imports", "import"),
        ("exports", "export"),
        ("variables", "variable"),
    ],
    "tsx": [
        ("classes", "class"),
        ("interfaces", "interface"),
        ("functions", "function"),
        ("imports", "import"),
        ("exports", "export"),
        ("variables", "variable"),
    ],
    "java": [
        ("classes", "class"),
        ("methods", "function"),
        ("functions", "function"),
        ("import", "import"),
    ],
    "go": [
        ("structs", "class"),
        ("interfaces", "interface"),
        ("functions", "function"),
        ("methods", "function"),
        ("import", "import"),
    ],
    "rust": [
        ("struct", "class"),
        ("enum", "class"),
        ("trait", "interface"),
        ("impl", "impl"),
        ("fn", "function"),
        ("async_fn", "function"),
        ("mod", "module"),
    ],
    "c": [
        ("classes", "class"),
        ("functions", "function"),
        ("imports", "import"),
        ("variables", "variable"),
    ],
    "cpp": [
        ("classes", "class"),
        ("functions", "function"),
        ("methods", "function"),
        ("imports", "import"),
        ("variables", "variable"),
    ],
    "ruby": [
        ("RUBY_CLASS_QUERY", "class"),
        ("RUBY_METHOD_QUERY", "function"),
        ("RUBY_REQUIRE_QUERY", "import"),
        ("RUBY_CONSTANT_QUERY", "variable"),
    ],
    "php": [
        ("PHP_CLASS_QUERY", "class"),
        ("PHP_FUNCTION_QUERY", "function"),
        ("PHP_METHOD_QUERY", "function"),
        ("PHP_USE_QUERY", "import"),
        ("PHP_NAMESPACE_QUERY", "module"),
    ],
    "kotlin": [
        ("classes", "class"),
        ("functions", "function"),
        ("methods", "function"),
    ],
    "csharp": [
        ("class", "class"),
        ("interface", "interface"),
        ("method", "function"),
        ("using", "import"),
    ],
    "scala": [
        ("classes", "class"),
        ("functions", "function"),
        ("methods", "function"),
        ("imports", "import"),
    ],
    "swift": [
        ("classes", "class"),
        ("functions", "function"),
        ("methods", "function"),
        ("imports", "import"),
    ],
    "bash": [
        ("functions", "function"),
        ("variables", "variable"),
    ],
    "sql": [
        ("create_table", "class"),
        ("create_function", "function"),
        ("create_view", "class"),
        ("create_index", "variable"),
    ],
    "css": [
        ("rule_set", "class"),
    ],
    "html": [
        ("element", "class"),
    ],
    "yaml": [
        ("block_mapping_pair", "variable"),
    ],
    "markdown": [
        ("headers", "class"),
        ("code_blocks", "function"),
        ("links", "import"),
    ],
}

# Capture names that represent the "whole definition" node.
# We only chunk on these to avoid duplicating sub-captures (like @function.name).
_DEFINITION_CAPTURES: set[str] = {
    # Python
    "function.definition", "function.async", "class.definition",
    "import.statement", "import.from", "import.from_aliased",
    "variable.assignment", "variable.multiple", "variable.augmented",
    # Go
    "function", "method", "struct", "interface", "import",
    # Rust
    "fn", "async_fn", "struct", "enum", "trait", "impl", "mod",
    # Java
    "class", "method", "constructor", "field",
    # JS/TS
    "function_declaration", "function_expression", "arrow_function",
    "class_declaration", "class_expression", "method_definition",
    "import_statement", "export_statement",
    # C/C++
    "function_definition", "class_definition", "struct_definition",
    "include_directive",
    # Generic fallbacks — capture names ending with common suffixes
}

# Maximum lines for a single chunk before splitting
MAX_CHUNK_LINES = 100
# Minimum lines — chunks smaller than this get grouped
MIN_CHUNK_LINES = 2


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def _is_definition_capture(capture_name: str) -> bool:
    """Check if a capture name represents a top-level definition node."""
    if capture_name in _DEFINITION_CAPTURES:
        return True
    # Heuristic: names containing "definition", "declaration", "statement",
    # or names that are a bare word (no dots = top-level capture)
    lower = capture_name.lower()
    if any(kw in lower for kw in ("definition", "declaration", "statement", "query")):
        return True
    # Bare capture names (no dots) are usually the top-level pattern
    if "." not in capture_name:
        return True
    return False


_NAME_NODE_TYPES: set[str] = {
    "identifier", "type_identifier", "field_identifier",
    "name", "property_identifier", "shorthand_property_identifier",
}


def _extract_name_from_captures(
    captures: list[tuple[Any, str]],
    definition_node: Any,
) -> str:
    """Try to find a name capture that belongs to the same definition node."""
    # 1. Check sibling captures for a "name" capture
    for node, cname in captures:
        if "name" in cname and node.parent and node.parent.id == definition_node.id:
            if node.text:
                return node.text.decode("utf-8", errors="replace")

    # 2. Direct children — look for any identifier-like type
    for child in definition_node.children:
        if child.type in _NAME_NODE_TYPES:
            if child.text:
                return child.text.decode("utf-8", errors="replace")

    # 3. Recurse one level deeper (e.g., Go: type_declaration → type_spec → type_identifier)
    for child in definition_node.children:
        for grandchild in child.children:
            if grandchild.type in _NAME_NODE_TYPES:
                if grandchild.text:
                    return grandchild.text.decode("utf-8", errors="replace")

    # 4. Try named child by field name
    for field_name in ("name", "declarator"):
        named = definition_node.child_by_field_name(field_name)
        if named and named.text:
            return named.text.decode("utf-8", errors="replace")

    return f"anonymous_{definition_node.start_point[0] + 1}"


def _find_parent_class(
    node: Any,
    class_ranges: list[tuple[int, int, str]],
) -> str | None:
    """Check if a node falls inside a known class/struct range."""
    start = node.start_point[0]
    for cls_start, cls_end, cls_name in class_ranges:
        if cls_start < start <= cls_end:
            return cls_name
    return None


def _format_chunk_text(
    file_path: str,
    language: str,
    element_type: str,
    name: str,
    start_line: int,
    end_line: int,
    code: str,
    parent: str | None = None,
) -> str:
    """Format a chunk with metadata header + code."""
    lines = [
        f"File: {file_path}",
        f"Language: {language}",
    ]
    if parent:
        lines.append(f"Parent: {parent}")
    type_label = element_type.capitalize()
    lines.append(f"{type_label}: {name}")
    lines.append(f"Lines: {start_line}-{end_line}")
    lines.append("")
    lines.append(code)
    return "\n".join(lines)


def _split_large_chunk(
    file_path: str,
    language: str,
    element_type: str,
    name: str,
    start_line: int,
    code: str,
    parent: str | None,
) -> list[Chunk]:
    """Split a chunk that exceeds MAX_CHUNK_LINES into parts."""
    code_lines = code.split("\n")
    total = len(code_lines)
    chunks: list[Chunk] = []
    part = 1
    # How many parts we need
    num_parts = (total + MAX_CHUNK_LINES - 1) // MAX_CHUNK_LINES

    for i in range(0, total, MAX_CHUNK_LINES):
        part_lines = code_lines[i : i + MAX_CHUNK_LINES]
        part_code = "\n".join(part_lines)
        part_start = start_line + i
        part_end = start_line + i + len(part_lines) - 1
        part_name = f"{name} (part {part}/{num_parts})" if num_parts > 1 else name

        text = _format_chunk_text(
            file_path, language, element_type,
            part_name, part_start, part_end, part_code, parent,
        )
        chunks.append(Chunk(
            text=text,
            file_path=file_path,
            language=language,
            element_type=element_type,
            name=part_name,
            start_line=part_start,
            end_line=part_end,
            parent=parent,
            raw_code=part_code,
        ))
        part += 1

    return chunks


def _build_file_overview(
    file_path: str,
    language: str,
    chunks: list[Chunk],
    total_lines: int,
) -> Chunk:
    """Build a file overview chunk summarizing all elements found."""
    classes = [c for c in chunks if c.element_type in ("class", "interface", "impl")]
    functions = [c for c in chunks if c.element_type == "function"]
    imports = [c for c in chunks if c.element_type == "import"]

    lines = [
        f"File: {file_path}",
        f"Language: {language}",
        f"Total lines: {total_lines}",
        "",
    ]

    if imports:
        lines.append(f"Imports ({len(imports)}):")
        for imp in imports:
            lines.append(f"  - {imp.name}")
        lines.append("")

    if classes:
        lines.append(f"Classes/Structs ({len(classes)}):")
        for cls in classes:
            # Find methods belonging to this class
            methods = [f for f in functions if f.parent == cls.name]
            method_names = ", ".join(m.name.split("(")[0].strip() for m in methods[:10])
            suffix = f" → [{method_names}]" if method_names else ""
            lines.append(f"  - {cls.name} (L{cls.start_line}-{cls.end_line}){suffix}")
        lines.append("")

    # Functions not inside a class
    top_level_funcs = [f for f in functions if f.parent is None]
    if top_level_funcs:
        lines.append(f"Functions ({len(top_level_funcs)}):")
        for fn in top_level_funcs[:20]:
            lines.append(f"  - {fn.name} (L{fn.start_line}-{fn.end_line})")
        if len(top_level_funcs) > 20:
            lines.append(f"  ... and {len(top_level_funcs) - 20} more")
        lines.append("")

    text = "\n".join(lines)
    return Chunk(
        text=text,
        file_path=file_path,
        language=language,
        element_type="file_overview",
        name=Path(file_path).name,
        start_line=1,
        end_line=total_lines,
        raw_code="",
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_file(file_path: str, source_bytes: bytes | None = None) -> list[Chunk]:
    """
    Parse a file and produce LLM-ready chunks.

    Args:
        file_path: Path to the source file.
        source_bytes: Optional pre-read file content. If None, reads from disk.

    Returns:
        List of Chunk objects ready for embedding.
    """
    file_path = file_path.replace("\\", "/")
    language = LanguageLoader.detect_language(file_path)
    if language is None:
        return []

    # Read file if not provided
    if source_bytes is None:
        try:
            with open(file_path, "rb") as f:
                source_bytes = f.read()
        except (OSError, IOError):
            return []

    if not source_bytes or not source_bytes.strip():
        return []

    # Parse → AST
    loader = get_loader()
    parser = loader.create_parser(language)
    if parser is None:
        return []
    lang_obj = loader.load_language(language)
    if lang_obj is None:
        return []

    tree = parser.parse(source_bytes)
    if tree is None or tree.root_node is None:
        return []

    total_lines = source_bytes.count(b"\n") + 1

    # Get query config for this language
    query_config = QUERY_MAP.get(language)
    if query_config is None:
        return []

    ql = get_query_loader()

    # --- First pass: collect class/struct ranges for parent detection ---
    class_ranges: list[tuple[int, int, str]] = []  # (start_line, end_line, name)
    all_captures_by_type: dict[str, list[tuple[Any, str]]] = {}

    for query_name, element_type in query_config:
        query_str = ql.get_query(language, query_name)
        if not query_str:
            continue
        captures = TreeSitterQueryCompat.safe_execute_query(
            lang_obj, query_str, tree.root_node
        )
        all_captures_by_type[query_name] = captures

        # Record class ranges
        if element_type in ("class", "interface"):
            for node, cname in captures:
                if _is_definition_capture(cname):
                    name = _extract_name_from_captures(captures, node)
                    class_ranges.append((
                        node.start_point[0],
                        node.end_point[0],
                        name,
                    ))

    # --- Second pass: build chunks ---
    chunks: list[Chunk] = []
    seen_ranges: set[tuple[int, int]] = set()  # deduplicate overlapping captures
    # Collect small imports/variables to group
    small_imports: list[tuple[str, int]] = []
    small_variables: list[tuple[str, int]] = []

    for query_name, element_type in query_config:
        captures = all_captures_by_type.get(query_name, [])
        if not captures:
            continue

        for node, cname in captures:
            if not _is_definition_capture(cname):
                continue

            start_line = node.start_point[0] + 1
            end_line = node.end_point[0] + 1
            range_key = (start_line, end_line)

            # Skip duplicates (some queries match the same node)
            if range_key in seen_ranges:
                continue
            seen_ranges.add(range_key)

            code = source_bytes[node.start_byte : node.end_byte].decode(
                "utf-8", errors="replace"
            )
            name = _extract_name_from_captures(captures, node)
            # For import nodes with no name, use the first line as label
            if name.startswith("anonymous_") and element_type == "import":
                first_line = code.split("\n")[0].strip()[:60]
                name = first_line or name
            parent = _find_parent_class(node, class_ranges)
            line_count = end_line - start_line + 1

            # Group tiny imports and variables
            if element_type == "import" and line_count < MIN_CHUNK_LINES:
                small_imports.append((code, start_line))
                continue
            if element_type == "variable" and line_count < MIN_CHUNK_LINES:
                small_variables.append((code, start_line))
                continue

            # Split large chunks
            if line_count > MAX_CHUNK_LINES:
                chunks.extend(_split_large_chunk(
                    file_path, language, element_type, name,
                    start_line, code, parent,
                ))
                continue

            # Normal chunk
            text = _format_chunk_text(
                file_path, language, element_type,
                name, start_line, end_line, code, parent,
            )
            chunks.append(Chunk(
                text=text,
                file_path=file_path,
                language=language,
                element_type=element_type,
                name=name,
                start_line=start_line,
                end_line=end_line,
                parent=parent,
                raw_code=code,
            ))

    # --- Group small imports into one chunk ---
    if small_imports:
        combined_code = "\n".join(code for code, _ in small_imports)
        first_line = min(line for _, line in small_imports)
        last_line = max(line for _, line in small_imports)
        text = _format_chunk_text(
            file_path, language, "import",
            f"imports ({len(small_imports)})",
            first_line, last_line, combined_code,
        )
        chunks.append(Chunk(
            text=text,
            file_path=file_path,
            language=language,
            element_type="import",
            name=f"imports ({len(small_imports)})",
            start_line=first_line,
            end_line=last_line,
            raw_code=combined_code,
        ))

    # --- Group small variables into one chunk ---
    if small_variables:
        combined_code = "\n".join(code for code, _ in small_variables)
        first_line = min(line for _, line in small_variables)
        last_line = max(line for _, line in small_variables)
        text = _format_chunk_text(
            file_path, language, "variable",
            f"variables ({len(small_variables)})",
            first_line, last_line, combined_code,
        )
        chunks.append(Chunk(
            text=text,
            file_path=file_path,
            language=language,
            element_type="variable",
            name=f"variables ({len(small_variables)})",
            start_line=first_line,
            end_line=last_line,
            raw_code=combined_code,
        ))

    # --- File overview chunk (always first) ---
    overview = _build_file_overview(file_path, language, chunks, total_lines)
    chunks.insert(0, overview)

    return chunks
