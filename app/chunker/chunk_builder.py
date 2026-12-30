#!/usr/bin/env python3
"""
Universal Chunk Builder

Takes raw tree-sitter AST nodes (from queries) or structured fallbacks
and produces LLM-ready text chunks with stable metadata for embedding and retrieval.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .language_loader import LanguageLoader, get_loader
from .query_loader import get_query_loader
from .utils.tree_sitter_compat import TreeSitterQueryCompat

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_CHUNK_LINES = 100
MIN_CHUNK_LINES = 2
MAX_GROUP_LINE_GAP = 3  # Only group adjacent imports/variables within 3 lines

# ---------------------------------------------------------------------------
# Chunk data model
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """A single embeddable unit of code or documentation with metadata."""

    text: str
    file_path: str
    language: str
    element_type: str
    name: str
    start_line: int
    end_line: int
    parent: str | None = None
    raw_code: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Per-language AST query config
# ---------------------------------------------------------------------------
# Note: Only languages with tested tree-sitter queries belong in QUERY_MAP.
# Languages without query modules (e.g., scala, swift, bash) use the documented
# line-based fallback chunker with chunk_strategy="line_fallback".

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
    "sql": [
        ("create_table", "class"),
        ("create_function", "function"),
        ("create_view", "class"),
        ("create_index", "variable"),
    ],
    "css": [
        ("rule_set", "style_rule"),
    ],
    "html": [
        ("element", "markup_section"),
    ],
    "yaml": [
        ("block_mapping_pair", "config_section"),
    ],
    "markdown": [
        ("headers", "doc_section"),
        ("code_blocks", "code_example"),
    ],
}

FALLBACK_LINE_LANGUAGES: set[str] = {"scala", "swift", "bash", "json", "jsonc", "json5", "toml", "dockerfile", "makefile"}

_DEFINITION_CAPTURES: set[str] = {
    "function.definition", "function.async", "class.definition",
    "import.statement", "import.from", "import.from_aliased",
    "variable.assignment", "variable.multiple", "variable.augmented",
    "variable.declaration", "variable.lexical",
    "function", "method", "struct", "interface", "import",
    "fn", "async_fn", "enum", "trait", "impl", "mod",
    "class", "constructor", "field",
    "function_declaration", "function_expression", "arrow_function",
    "class_declaration", "class_expression", "method_definition",
    "import_statement", "export_statement",
    "function_definition", "class_definition", "struct_definition",
    "include_directive",
}

_NAME_NODE_TYPES: set[str] = {
    "identifier", "type_identifier", "field_identifier",
    "name", "property_identifier", "shorthand_property_identifier",
}

_HTML_STRUCTURAL_TAGS: set[str] = {
    "html", "head", "body", "header", "nav", "main", "section",
    "article", "aside", "footer", "form", "table", "script", "style",
}


def _compute_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _infer_content_kind(language: str, element_type: str) -> str:
    if language == "markdown" or element_type in {"doc_section", "code_example"}:
        return "documentation"
    if language in {"yaml", "yml", "json", "jsonc", "json5", "toml"} or element_type == "config_section":
        return "config"
    if element_type == "file_overview":
        return "overview"
    return "code"


def _make_chunk(
    *,
    file_path: str,
    language: str,
    element_type: str,
    name: str,
    start_line: int,
    end_line: int,
    code: str,
    start_byte: int = 0,
    end_byte: int = 0,
    parent: str | None = None,
    chunk_strategy: str = "ast",
    text_override: str | None = None,
) -> Chunk:
    text = text_override or _format_chunk_text(
        file_path, language, element_type, name, start_line, end_line, code, parent
    )
    content_kind = _infer_content_kind(language, element_type)
    return Chunk(
        text=text,
        file_path=file_path,
        language=language,
        element_type=element_type,
        name=name,
        start_line=start_line,
        end_line=end_line,
        parent=parent,
        raw_code=code,
        metadata={
            "start_byte": start_byte,
            "end_byte": end_byte,
            "content_kind": content_kind,
            "chunk_strategy": chunk_strategy,
            "content_hash": _compute_hash(text),
        },
    )


def _is_definition_capture(capture_name: str) -> bool:
    if capture_name in _DEFINITION_CAPTURES:
        return True
    lower = capture_name.lower()
    if any(kw in lower for kw in ("definition", "declaration", "statement", "query")):
        return True
    return "." not in capture_name


def _extract_name_from_captures(
    captures: list[tuple[Any, str]],
    definition_node: Any,
) -> str:
    for node, cname in captures:
        if "name" in cname and node.parent and node.parent.id == definition_node.id:
            if node.text:
                return node.text.decode("utf-8", errors="replace")

    for child in definition_node.children:
        if child.type in _NAME_NODE_TYPES and child.text:
            return child.text.decode("utf-8", errors="replace")

    for child in definition_node.children:
        for grandchild in child.children:
            if grandchild.type in _NAME_NODE_TYPES and grandchild.text:
                return grandchild.text.decode("utf-8", errors="replace")

    for field_name in ("name", "declarator"):
        named = definition_node.child_by_field_name(field_name)
        if named and named.text:
            return named.text.decode("utf-8", errors="replace")

    return f"anonymous_{definition_node.start_point[0] + 1}"


def _find_parent_class(
    node: Any,
    class_ranges: list[tuple[int, int, str]],
) -> str | None:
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
    lines = [
        f"File: {file_path}",
        f"Language: {language}",
    ]
    if parent:
        lines.append(f"Parent: {parent}")
    type_label = element_type.replace("_", " ").capitalize()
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
    base_byte: int = 0,
    chunk_strategy: str = "ast",
) -> list[Chunk]:
    """Split a chunk that exceeds MAX_CHUNK_LINES into ordered parts with byte bounds."""
    code_lines = code.split("\n")
    total = len(code_lines)
    chunks: list[Chunk] = []
    part = 1
    num_parts = (total + MAX_CHUNK_LINES - 1) // MAX_CHUNK_LINES
    byte_cursor = base_byte

    for i in range(0, total, MAX_CHUNK_LINES):
        part_lines = code_lines[i : i + MAX_CHUNK_LINES]
        part_code = "\n".join(part_lines)
        part_bytes = len(part_code.encode("utf-8", errors="replace"))
        part_start = start_line + i
        part_end = start_line + i + len(part_lines) - 1
        part_name = f"{name} (part {part}/{num_parts})" if num_parts > 1 else name

        chunks.append(
            _make_chunk(
                file_path=file_path,
                language=language,
                element_type=element_type,
                name=part_name,
                start_line=part_start,
                end_line=part_end,
                code=part_code,
                start_byte=byte_cursor,
                end_byte=byte_cursor + part_bytes,
                parent=parent,
                chunk_strategy=chunk_strategy,
            )
        )
        byte_cursor += part_bytes + 1
        part += 1

    return chunks


def _group_contiguous_declarations(
    items: list[tuple[int, int, int, int, str]],
    *,
    file_path: str,
    language: str,
    element_type: str,
    label_prefix: str,
    max_gap: int = MAX_GROUP_LINE_GAP,
) -> list[Chunk]:
    """
    Group adjacent small imports or variables only when consecutive items
    are within `max_gap` lines of each other.
    Each item is (start_line, end_line, start_byte, end_byte, code).
    """
    if not items:
        return []

    sorted_items = sorted(items, key=lambda it: (it[0], it[2]))
    groups: list[list[tuple[int, int, int, int, str]]] = [[sorted_items[0]]]

    for item in sorted_items[1:]:
        prev_end = groups[-1][-1][1]
        if item[0] - prev_end <= max_gap:
            groups[-1].append(item)
        else:
            groups.append([item])

    chunks: list[Chunk] = []
    for grp in groups:
        combined_code = "\n".join(it[4] for it in grp)
        first_line = grp[0][0]
        last_line = max(it[1] for it in grp)
        first_byte = grp[0][2]
        last_byte = max(it[3] for it in grp)
        group_name = f"{label_prefix} ({len(grp)})"
        chunks.append(
            _make_chunk(
                file_path=file_path,
                language=language,
                element_type=element_type,
                name=group_name,
                start_line=first_line,
                end_line=last_line,
                code=combined_code,
                start_byte=first_byte,
                end_byte=last_byte,
            )
        )
    return chunks


def _build_file_overview(
    file_path: str,
    language: str,
    chunks: list[Chunk],
    total_lines: int,
    source_bytes: bytes = b"",
) -> Chunk:
    """Build a file overview chunk summarizing all extracted elements."""
    classes = [c for c in chunks if c.element_type in ("class", "interface", "impl")]
    functions = [c for c in chunks if c.element_type == "function"]
    imports = [c for c in chunks if c.element_type == "import"]
    docs = [c for c in chunks if c.element_type in ("doc_section", "config_section", "markup_section")]

    lines = [
        f"File: {file_path}",
        f"Language: {language}",
        f"Total lines: {total_lines}",
        "",
    ]

    if imports:
        lines.append(f"Imports ({len(imports)}):")
        for imp in imports[:15]:
            lines.append(f"  - {imp.name} (L{imp.start_line}-{imp.end_line})")
        lines.append("")

    if classes:
        lines.append(f"Classes/Structs ({len(classes)}):")
        for cls in classes:
            methods = [f for f in functions if f.parent == cls.name]
            method_names = ", ".join(m.name.split("(")[0].strip() for m in methods[:10])
            suffix = f" -> [{method_names}]" if method_names else ""
            lines.append(f"  - {cls.name} (L{cls.start_line}-{cls.end_line}){suffix}")
        lines.append("")

    top_level_funcs = [f for f in functions if f.parent is None]
    if top_level_funcs:
        lines.append(f"Functions ({len(top_level_funcs)}):")
        for fn in top_level_funcs[:20]:
            lines.append(f"  - {fn.name} (L{fn.start_line}-{fn.end_line})")
        if len(top_level_funcs) > 20:
            lines.append(f"  ... and {len(top_level_funcs) - 20} more")
        lines.append("")

    if docs:
        lines.append(f"Sections ({len(docs)}):")
        for sec in docs[:20]:
            lines.append(f"  - {sec.name} (L{sec.start_line}-{sec.end_line})")
        lines.append("")

    text = "\n".join(lines)
    return _make_chunk(
        file_path=file_path,
        language=language,
        element_type="file_overview",
        name=Path(file_path).name,
        start_line=1,
        end_line=total_lines,
        code="",
        start_byte=0,
        end_byte=len(source_bytes),
        text_override=text,
    )


def _chunk_markdown(
    file_path: str,
    source_bytes: bytes,
    captures_by_type: dict[str, list[tuple[Any, str]]],
) -> list[Chunk]:
    """Build semantic Markdown documentation chunks (sections + code examples)."""
    text_str = source_bytes.decode("utf-8", errors="replace")
    all_lines = text_str.splitlines()
    total_lines = max(1, len(all_lines))

    # Extract headings ordered by start_line
    headings: list[tuple[int, str]] = []
    seen_heading_bytes: set[tuple[int, int]] = set()
    for node, _ in captures_by_type.get("headers", []):
        key = (node.start_byte, node.end_byte)
        if key in seen_heading_bytes:
            continue
        seen_heading_bytes.add(key)
        heading_line = source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace").strip()
        heading_title = heading_line.lstrip("#").splitlines()[0].strip() or f"section_{node.start_point[0] + 1}"
        headings.append((node.start_point[0] + 1, heading_title))

    headings.sort(key=lambda h: h[0])
    chunks: list[Chunk] = []

    if headings:
        # Preamble before first heading if substantial
        if headings[0][0] > 1:
            preamble = "\n".join(all_lines[: headings[0][0] - 1]).strip()
            if preamble:
                chunks.extend(
                    _split_large_chunk(
                        file_path, "markdown", "doc_section", "preamble",
                        1, preamble, None,
                    )
                )

        for idx, (h_line, title) in enumerate(headings):
            next_line = headings[idx + 1][0] - 1 if idx + 1 < len(headings) else total_lines
            sec_code = "\n".join(all_lines[h_line - 1 : next_line]).strip()
            if not sec_code:
                continue
            chunks.extend(
                _split_large_chunk(
                    file_path, "markdown", "doc_section", title[:80],
                    h_line, sec_code, None,
                )
            )
    else:
        chunks.extend(
            _split_large_chunk(
                file_path, "markdown", "doc_section", Path(file_path).name,
                1, text_str, None,
            )
        )

    # Preserve fenced code examples explicitly tagged as documentation code_example
    seen_code_bytes: set[tuple[int, int]] = set()
    for node, _ in captures_by_type.get("code_blocks", []):
        key = (node.start_byte, node.end_byte)
        if key in seen_code_bytes:
            continue
        seen_code_bytes.add(key)
        code = source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
        s_line = node.start_point[0] + 1
        e_line = node.end_point[0] + 1
        if e_line - s_line + 1 > MAX_CHUNK_LINES:
            chunks.extend(
                _split_large_chunk(
                    file_path, "markdown", "code_example", f"example_L{s_line}",
                    s_line, code, None, base_byte=node.start_byte,
                )
            )
        else:
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    language="markdown",
                    element_type="code_example",
                    name=f"example_L{s_line}",
                    start_line=s_line,
                    end_line=e_line,
                    code=code,
                    start_byte=node.start_byte,
                    end_byte=node.end_byte,
                )
            )

    overview = _build_file_overview(file_path, "markdown", chunks, total_lines, source_bytes)
    chunks.insert(0, overview)
    return chunks


def _html_node_tag(node: Any, source_bytes: bytes) -> str:
    for child in node.children:
        if child.type in ("start_tag", "self_closing_tag"):
            for gc in child.children:
                if gc.type == "tag_name" and gc.text:
                    return gc.text.decode("utf-8", errors="replace").lower()
    snippet = source_bytes[node.start_byte : min(node.end_byte, node.start_byte + 32)].decode("utf-8", errors="replace")
    return snippet.split()[0].strip("<>") if snippet else "element"


def _chunk_html(
    file_path: str,
    source_bytes: bytes,
    captures: list[tuple[Any, str]],
) -> list[Chunk]:
    """Chunk meaningful structural HTML sections without per-leaf element noise."""
    total_lines = source_bytes.count(b"\n") + 1
    chunks: list[Chunk] = []
    seen_bytes: set[tuple[int, int]] = set()
    covered_spans: list[tuple[int, int]] = []

    # Sort shallowest / outermost structural blocks first
    nodes = [node for node, _ in captures]
    nodes.sort(key=lambda n: (n.start_byte, -(n.end_byte - n.start_byte)))

    for node in nodes:
        span = (node.start_byte, node.end_byte)
        if span in seen_bytes:
            continue
        tag = _html_node_tag(node, source_bytes)
        s_line = node.start_point[0] + 1
        e_line = node.end_point[0] + 1
        line_count = e_line - s_line + 1

        # Skip small nested inline tags already inside an emitted manageable block
        if tag not in _HTML_STRUCTURAL_TAGS and any(
            cs <= node.start_byte and node.end_byte <= ce for cs, ce in covered_spans
        ):
            continue
        # Also skip root <html> if it exceeds MAX_CHUNK_LINES and has structural children
        if tag == "html" and line_count > 10:
            continue

        seen_bytes.add(span)
        code = source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
        name = f"<{tag}>"
        if line_count <= MAX_CHUNK_LINES:
            covered_spans.append(span)
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    language="html",
                    element_type="markup_section",
                    name=name,
                    start_line=s_line,
                    end_line=e_line,
                    code=code,
                    start_byte=node.start_byte,
                    end_byte=node.end_byte,
                )
            )
        else:
            chunks.extend(
                _split_large_chunk(
                    file_path, "html", "markup_section", name,
                    s_line, code, None, base_byte=node.start_byte,
                )
            )

    if not chunks:
        text_str = source_bytes.decode("utf-8", errors="replace")
        chunks = _split_large_chunk(
            file_path, "html", "markup_section", Path(file_path).name,
            1, text_str, None, chunk_strategy="line_fallback",
        )

    overview = _build_file_overview(file_path, "html", chunks, total_lines, source_bytes)
    chunks.insert(0, overview)
    return chunks


def _is_top_level_yaml_pair(node: Any) -> bool:
    """Return True for top-level or second-level config blocks rather than leaf scalars."""
    # Top-level pair sits under root block_mapping -> block_node -> document
    depth = 0
    cur = node.parent
    while cur is not None:
        if cur.type == "block_mapping_pair":
            depth += 1
        cur = cur.parent
    # Emit top-level keys (depth==0) or top section entries (depth==1) only when multiline
    if depth == 0:
        return True
    if depth == 1 and (node.end_point[0] - node.start_point[0] + 1) >= 2:
        return True
    return False


def _chunk_yaml(
    file_path: str,
    source_bytes: bytes,
    captures: list[tuple[Any, str]],
) -> list[Chunk]:
    """Chunk YAML by meaningful configuration sections instead of every scalar key."""
    total_lines = source_bytes.count(b"\n") + 1
    chunks: list[Chunk] = []
    seen_bytes: set[tuple[int, int]] = set()
    scalar_items: list[tuple[int, int, int, int, str]] = []

    for node, _ in captures:
        if node.type != "block_mapping_pair" or not _is_top_level_yaml_pair(node):
            continue
        span = (node.start_byte, node.end_byte)
        if span in seen_bytes:
            continue
        seen_bytes.add(span)

        code = source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
        s_line = node.start_point[0] + 1
        e_line = node.end_point[0] + 1
        key_node = node.child_by_field_name("key")
        key_name = (
            source_bytes[key_node.start_byte:key_node.end_byte].decode("utf-8", errors="replace").strip()
            if key_node is not None
            else code.split(":", 1)[0].strip()
        ) or f"config_L{s_line}"

        if e_line - s_line + 1 < MIN_CHUNK_LINES:
            scalar_items.append((s_line, e_line, node.start_byte, node.end_byte, code))
        elif e_line - s_line + 1 > MAX_CHUNK_LINES:
            # Skip splitting monolithic root section if sub-sections at depth 1 cover it
            has_children = any(
                other is not node
                and other.start_byte >= node.start_byte
                and other.end_byte <= node.end_byte
                and _is_top_level_yaml_pair(other)
                for other, _ in captures
            )
            if not has_children:
                chunks.extend(
                    _split_large_chunk(
                        file_path, "yaml", "config_section", key_name,
                        s_line, code, None, base_byte=node.start_byte,
                    )
                )
        else:
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    language="yaml",
                    element_type="config_section",
                    name=key_name,
                    start_line=s_line,
                    end_line=e_line,
                    code=code,
                    start_byte=node.start_byte,
                    end_byte=node.end_byte,
                )
            )

    chunks.extend(
        _group_contiguous_declarations(
            scalar_items,
            file_path=file_path,
            language="yaml",
            element_type="config_section",
            label_prefix="config",
        )
    )

    chunks.sort(key=lambda c: (c.start_line, c.metadata.get("start_byte", 0)))
    overview = _build_file_overview(file_path, "yaml", chunks, total_lines, source_bytes)
    chunks.insert(0, overview)
    return chunks


def _chunk_line_fallback(
    file_path: str,
    language: str,
    source_bytes: bytes,
) -> list[Chunk]:
    """Documented line-based fallback chunking for languages/configs without AST queries."""
    text_str = source_bytes.decode("utf-8", errors="replace")
    total_lines = source_bytes.count(b"\n") + 1
    elem_type = "config_section" if language in {"json", "jsonc", "json5", "toml", "yaml"} else "code_block"
    chunks = _split_large_chunk(
        file_path,
        language,
        elem_type,
        Path(file_path).name,
        1,
        text_str,
        None,
        base_byte=0,
        chunk_strategy="line_fallback",
    )
    overview = _build_file_overview(file_path, language, chunks, total_lines, source_bytes)
    overview.metadata["chunk_strategy"] = "line_fallback"
    chunks.insert(0, overview)
    return chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_file(file_path: str, source_bytes: bytes | None = None) -> list[Chunk]:
    """
    Parse a file and produce LLM-ready chunks with stable line and byte metadata.
    """
    file_path = file_path.replace("\\", "/")
    language = LanguageLoader.detect_language(file_path)
    if language is None:
        return []

    if source_bytes is None:
        try:
            with open(file_path, "rb") as f:
                source_bytes = f.read()
        except (OSError, IOError):
            return []

    if not source_bytes or not source_bytes.strip():
        return []

    query_config = QUERY_MAP.get(language)
    if query_config is None:
        if language in FALLBACK_LINE_LANGUAGES:
            return _chunk_line_fallback(file_path, language, source_bytes)
        return []

    loader = get_loader()
    parser = loader.create_parser(language)
    if parser is None:
        return _chunk_line_fallback(file_path, language, source_bytes) if language in FALLBACK_LINE_LANGUAGES else []
    lang_obj = loader.load_language(language)
    if lang_obj is None:
        return []

    tree = parser.parse(source_bytes)
    if tree is None or tree.root_node is None:
        return []

    total_lines = source_bytes.count(b"\n") + 1
    ql = get_query_loader()

    class_ranges: list[tuple[int, int, str]] = []
    function_byte_ranges: list[tuple[int, int]] = []
    all_captures_by_type: dict[str, list[tuple[Any, str]]] = {}

    for query_name, element_type in query_config:
        query_str = ql.get_query(language, query_name)
        if not query_str:
            continue
        captures = TreeSitterQueryCompat.safe_execute_query(
            lang_obj, query_str, tree.root_node
        )
        all_captures_by_type[query_name] = captures

        if element_type in ("class", "interface"):
            for node, cname in captures:
                if _is_definition_capture(cname):
                    name = _extract_name_from_captures(captures, node)
                    class_ranges.append((node.start_point[0], node.end_point[0], name))
        elif element_type == "function":
            for node, cname in captures:
                if _is_definition_capture(cname):
                    function_byte_ranges.append((node.start_byte, node.end_byte))

    if language == "markdown":
        return _chunk_markdown(file_path, source_bytes, all_captures_by_type)
    if language == "html":
        return _chunk_html(file_path, source_bytes, all_captures_by_type.get("element", []))
    if language == "yaml":
        return _chunk_yaml(file_path, source_bytes, all_captures_by_type.get("block_mapping_pair", []))

    chunks: list[Chunk] = []
    # Deduplicate by exact AST byte span so distinct declarations on the same line are preserved
    seen_bytes: set[tuple[int, int]] = set()
    small_imports: list[tuple[int, int, int, int, str]] = []
    small_variables: list[tuple[int, int, int, int, str]] = []

    for query_name, element_type in query_config:
        captures = all_captures_by_type.get(query_name, [])
        if not captures:
            continue

        for node, cname in captures:
            if not _is_definition_capture(cname):
                continue

            start_line = node.start_point[0] + 1
            end_line = node.end_point[0] + 1
            span_key = (node.start_byte, node.end_byte)

            # Skip local variable assignments already enclosed inside a captured function chunk
            if element_type == "variable" and any(
                fs <= node.start_byte and node.end_byte <= fe
                for fs, fe in function_byte_ranges
            ):
                continue

            if span_key in seen_bytes:
                continue
            seen_bytes.add(span_key)

            code = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
            name = _extract_name_from_captures(captures, node)
            if name.startswith("anonymous_") and element_type == "import":
                first_line = code.split("\n")[0].strip()[:60]
                name = first_line or name
            parent = _find_parent_class(node, class_ranges)
            line_count = end_line - start_line + 1

            if element_type == "import" and line_count < MIN_CHUNK_LINES:
                small_imports.append((start_line, end_line, node.start_byte, node.end_byte, code))
                continue
            if element_type == "variable" and line_count < MIN_CHUNK_LINES:
                small_variables.append((start_line, end_line, node.start_byte, node.end_byte, code))
                continue

            if line_count > MAX_CHUNK_LINES:
                chunks.extend(
                    _split_large_chunk(
                        file_path, language, element_type, name,
                        start_line, code, parent, base_byte=node.start_byte,
                    )
                )
                continue

            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    language=language,
                    element_type=element_type,
                    name=name,
                    start_line=start_line,
                    end_line=end_line,
                    code=code,
                    start_byte=node.start_byte,
                    end_byte=node.end_byte,
                    parent=parent,
                )
            )

    chunks.extend(
        _group_contiguous_declarations(
            small_imports,
            file_path=file_path,
            language=language,
            element_type="import",
            label_prefix="imports",
        )
    )
    chunks.extend(
        _group_contiguous_declarations(
            small_variables,
            file_path=file_path,
            language=language,
            element_type="variable",
            label_prefix="variables",
        )
    )

    chunks.sort(key=lambda c: (c.start_line, c.metadata.get("start_byte", 0)))
    overview = _build_file_overview(file_path, language, chunks, total_lines, source_bytes)
    chunks.insert(0, overview)

    return chunks
