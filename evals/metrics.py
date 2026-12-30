"""
Honest, auditable evaluation metrics for RepoMind's AST chunker, dependency graph,
hybrid retriever, and LangGraph agent.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import litellm

from app.chunker.chunk_builder import chunk_file
from app.chunker.language_loader import LanguageLoader
from app.config.llm import rate_limited_completion
from app.config.settings import get_settings
from app.graph.builder import build_graph
from app.repo_extractor.file_filter import get_eligible_repo_files


# ---------------------------------------------------------------------------
# Retrieval IR Metrics
# ---------------------------------------------------------------------------

def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Deduplicate items while keeping first-seen rank order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(top_k)


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of all relevant items captured in the top-k retrieved results."""
    if not relevant or k <= 0:
        return 0.0
    top_k = set(retrieved[:k])
    return len(top_k & relevant) / len(relevant)


def hit_rate_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """1.0 if at least one relevant item appears in top-k, else 0.0."""
    if not relevant or k <= 0:
        return 0.0
    return 1.0 if any(item in relevant for item in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """1 / rank (1-indexed) of the first relevant retrieved item, or 0.0."""
    if not relevant:
        return 0.0
    for idx, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG@k over deduplicated retrieved items."""
    if not relevant or k <= 0:
        return 0.0
    deduped = _dedupe_preserve_order(retrieved)[:k]
    dcg = sum(
        1.0 / math.log2(idx + 1)
        for idx, item in enumerate(deduped, start=1)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Chunker, Symbol Index & Dependency Graph Metrics (deterministic)
# ---------------------------------------------------------------------------

def build_repo_ground_truth_index(repo_path: str) -> tuple[set[str], dict[str, int], dict[str, set[str]]]:
    """
    Build authoritative deterministic validation tables from the local repository:
    - repo_files: set of POSIX relative eligible file paths
    - file_line_counts: {rel_posix_path: total_lines}
    - file_symbols: {rel_posix_path: {symbol_names}}
    """
    root = Path(repo_path).resolve()
    eligible = get_eligible_repo_files(str(root))
    repo_files: set[str] = set()
    file_line_counts: dict[str, int] = {}
    file_symbols: dict[str, set[str]] = {}

    for fp in eligible:
        rel_posix = Path(fp).resolve().relative_to(root).as_posix()
        repo_files.add(rel_posix)
        try:
            raw = Path(fp).read_bytes()
        except OSError:
            continue
        file_line_counts[rel_posix] = max(1, raw.count(b"\n") + 1)
        symbols: set[str] = set()
        for ch in chunk_file(rel_posix, raw):
            if ch.element_type != "file_overview" and ch.name and not ch.name.startswith("anonymous_"):
                base_name = ch.name.split(" (part ")[0].strip()
                if base_name and not base_name.startswith(("imports ", "variables ", "config ")):
                    symbols.add(base_name)
        file_symbols[rel_posix] = symbols

    return repo_files, file_line_counts, file_symbols


def compute_chunker_and_graph_metrics(repo_path: str) -> dict[str, Any]:
    """Measure AST parse coverage, chunk distribution, and import resolution rate."""
    root = Path(repo_path).resolve()
    filtered_files = get_eligible_repo_files(str(root))

    supported_files = 0
    chunked_files = 0
    total_chunks = 0
    import_chunks = 0
    chunks_by_type: Counter[str] = Counter()
    chunks_by_language: Counter[str] = Counter()
    errors: list[dict[str, str]] = []

    for fp in filtered_files:
        lang = LanguageLoader.detect_language(fp)
        if lang is None:
            continue
        supported_files += 1
        try:
            rel_posix = Path(fp).resolve().relative_to(root).as_posix()
            raw = Path(fp).read_bytes()
            chunks = chunk_file(rel_posix, raw)
            if chunks:
                chunked_files += 1
                total_chunks += len(chunks)
                for chunk in chunks:
                    chunks_by_type[chunk.element_type] += 1
                    chunks_by_language[chunk.language] += 1
                    if chunk.element_type == "import":
                        import_chunks += 1
        except Exception as exc:
            errors.append({"file": fp, "error": str(exc)})

    graph = build_graph(filtered_files, str(root))
    files_with_edges = sum(1 for deps in graph.adjacency.values() if deps)

    return {
        "total_scanned_files": len(filtered_files),
        "total_filtered_files": len(filtered_files),
        "supported_language_files": supported_files,
        "chunked_files": chunked_files,
        "ast_parse_coverage": round(chunked_files / supported_files, 4) if supported_files else 0.0,
        "total_chunks": total_chunks,
        "chunks_by_type": dict(chunks_by_type),
        "chunks_by_language": dict(chunks_by_language),
        "graph_nodes": len(graph.nodes),
        "graph_edges": len(graph.edges),
        "files_with_outgoing_deps": files_with_edges,
        "import_chunks": import_chunks,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Deterministic Citation Validation
# ---------------------------------------------------------------------------

_CITED_FILE_RE = re.compile(
    r"(?<![\w/.-])((?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]{1,10}|(?:Dockerfile|Makefile|README\.md|pyproject\.toml|docker-compose\.yml))(?![\w/.-])"
)

_LINE_REF_RE = re.compile(
    r"([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,10})`?\s*(?:\(|:|,\s*)?(?:L|lines?\s*)(\d+)(?:\s*[-–]\s*L?(\d+))?",
    re.IGNORECASE,
)

_BACKTICK_SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]{2,})`")


def _extract_cited_files(answer: str, repo_files: set[str]) -> list[str]:
    found = _CITED_FILE_RE.findall(answer)
    # Also recognize root filenames that exist verbatim in repo_files (e.g. LICENSE, Procfile)
    root_names = {os.path.basename(p): p for p in repo_files if "/" not in p}
    for token in re.findall(r"\b([A-Za-z0-9_.-]+)\b", answer):
        if token in root_names and token not in found:
            found.append(token)
    return _dedupe_preserve_order([p.replace("\\", "/") for p in found])


def check_citation_grounding(
    answer: str,
    repo_files: set[str],
    tool_results_text: str,
    *,
    citations_required: bool = True,
    file_line_counts: dict[str, int] | None = None,
    file_symbols: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """
    Strictly verify cited files, line ranges, and AST symbols.
    Zero citations NEVER receive 1.0 when citations_required=True; when
    citations_required=False (e.g. negative/unanswerable), returns None (N/A)
    instead of fabricating 1.0.
    """
    normalized_repo = {f.replace("\\", "/") for f in repo_files}
    normalized_tools = tool_results_text.replace("\\", "/")

    cited = _extract_cited_files(answer, normalized_repo)

    if not cited:
        if citations_required:
            return {
                "cited_files": [],
                "valid_repo_files": [],
                "tool_grounded_files": [],
                "hallucinated_files": [],
                "invalid_line_ranges": [],
                "hallucinated_symbols": [],
                "citation_coverage": 0.0,
                "citation_precision": 0.0,
                "invalid_citation_rate": 0.0,
                "line_range_accuracy": None,
                "symbol_grounding_rate": None,
                "repo_grounding_rate": 0.0,
                "tool_grounding_rate": 0.0,
            }
        return {
            "cited_files": [],
            "valid_repo_files": [],
            "tool_grounded_files": [],
            "hallucinated_files": [],
            "invalid_line_ranges": [],
            "hallucinated_symbols": [],
            "citation_coverage": None,
            "citation_precision": None,
            "invalid_citation_rate": 0.0,
            "line_range_accuracy": None,
            "symbol_grounding_rate": None,
            "repo_grounding_rate": None,
            "tool_grounding_rate": None,
        }

    valid = [p for p in cited if p in normalized_repo]
    tool_grounded = [p for p in cited if p in normalized_tools]
    hallucinated = [p for p in cited if p not in normalized_repo]

    # Validate explicit line ranges against actual file length
    valid_line_refs = 0
    invalid_line_ranges: list[str] = []
    if file_line_counts:
        for fmatch, s_str, e_str in _LINE_REF_RE.findall(answer):
            fpath = fmatch.replace("\\", "/")
            if fpath not in file_line_counts:
                continue
            s_line = int(s_str)
            e_line = int(e_str) if e_str else s_line
            max_line = file_line_counts[fpath]
            if 1 <= s_line <= e_line <= max_line:
                valid_line_refs += 1
            else:
                invalid_line_ranges.append(f"{fpath}:L{s_line}-L{e_line} (max={max_line})")
    total_line_refs = valid_line_refs + len(invalid_line_ranges)
    line_range_accuracy = (
        round(valid_line_refs / total_line_refs, 4) if total_line_refs > 0 else None
    )

    # Validate backticked symbol citations against AST symbol table
    hallucinated_symbols: list[str] = []
    valid_symbols_count = 0
    symbol_grounding_rate: float | None = None
    if file_symbols:
        all_repo_symbols: set[str] = set()
        for syms in file_symbols.values():
            all_repo_symbols.update(syms)
        cited_set = set(cited) | {os.path.basename(p) for p in cited}
        candidate_syms = _dedupe_preserve_order(
            [
                s
                for s in _BACKTICK_SYMBOL_RE.findall(answer)
                if "/" not in s and "." not in s and s not in {"True", "False", "None", "self"} and s not in cited_set
            ]
        )
        # Check symbols that look like functions/classes (contain _ or CamelCase uppercase)
        code_syms = [s for s in candidate_syms if "_" in s or any(c.isupper() for c in s)]
        if code_syms:
            for sym in code_syms:
                if sym in all_repo_symbols or sym in normalized_tools:
                    valid_symbols_count += 1
                else:
                    hallucinated_symbols.append(sym)
            symbol_grounding_rate = round(valid_symbols_count / len(code_syms), 4)

    file_precision = round(len(valid) / len(cited), 4)
    tool_grounding = round(len(tool_grounded) / len(cited), 4)
    total_checks = len(cited) + total_line_refs
    invalid_total = len(hallucinated) + len(invalid_line_ranges)
    invalid_rate = round(invalid_total / total_checks, 4) if total_checks else 0.0

    return {
        "cited_files": cited,
        "valid_repo_files": valid,
        "tool_grounded_files": tool_grounded,
        "hallucinated_files": hallucinated,
        "invalid_line_ranges": invalid_line_ranges,
        "hallucinated_symbols": hallucinated_symbols,
        "citation_coverage": 1.0,
        "citation_precision": file_precision,
        "invalid_citation_rate": invalid_rate,
        "line_range_accuracy": line_range_accuracy,
        "symbol_grounding_rate": symbol_grounding_rate,
        "repo_grounding_rate": file_precision,
        "tool_grounding_rate": tool_grounding,
    }


# ---------------------------------------------------------------------------
# Tool Evaluation Metrics (6.5)
# ---------------------------------------------------------------------------

def compute_tool_recall(actual_tools: list[str], expected_tools: list[str]) -> float:
    """Fraction of required/expected tools invoked by the agent."""
    if not expected_tools:
        return 1.0
    actual_set = set(actual_tools)
    expected_set = set(expected_tools)
    return len(actual_set & expected_set) / len(expected_set)


def compute_tool_metrics(
    actual_tool_calls: list[Any],
    required_tools: list[str],
    optional_tools: list[str] | None = None,
) -> dict[str, Any]:
    """
    Compute comprehensive tool metrics: recall, precision, duplicate rate,
    mean count, expected coverage, and unnecessary tool call rate.
    """
    actual_names: list[str] = []
    cached_dups = 0
    seen_signatures: set[str] = set()
    arg_dups = 0

    for tc in actual_tool_calls:
        if isinstance(tc, str):
            actual_names.append(tc)
            continue
        name = getattr(tc, "tool", None) or (tc.get("tool") if isinstance(tc, dict) else str(tc))
        args = getattr(tc, "args", None) if not isinstance(tc, dict) else tc.get("args", {})
        is_cached = getattr(tc, "cached", False) if not isinstance(tc, dict) else tc.get("cached", False)
        actual_names.append(name)
        sig = f"{name}:{json.dumps(args or {}, sort_keys=True)}"
        if is_cached or sig in seen_signatures:
            cached_dups += 1
            arg_dups += 1
        seen_signatures.add(sig)

    req_set = set(required_tools or [])
    opt_set = set(optional_tools or [])
    allowed_set = req_set | opt_set
    total_calls = len(actual_names)

    recall = compute_tool_recall(actual_names, required_tools)
    expected_coverage = 1.0 if req_set.issubset(set(actual_names)) else 0.0

    if total_calls == 0:
        precision = 1.0 if not req_set else 0.0
        unnecessary_rate = 0.0
        dup_rate = 0.0
    else:
        if allowed_set:
            relevant_calls = sum(1 for t in actual_names if t in allowed_set)
            precision = round(relevant_calls / total_calls, 4)
            # Calls outside allowed_set OR duplicate calls of allowed tools
            non_allowed = sum(1 for t in actual_names if t not in allowed_set)
            unnecessary_rate = round(min(1.0, (non_allowed + arg_dups) / total_calls), 4)
        else:
            precision = 1.0
            unnecessary_rate = round(arg_dups / total_calls, 4)
        dup_rate = round(max(cached_dups, arg_dups) / total_calls, 4)

    return {
        "tool_recall": round(recall, 4),
        "tool_precision": round(precision, 4),
        "duplicate_call_rate": dup_rate,
        "tool_call_count": total_calls,
        "expected_tool_coverage": expected_coverage,
        "unnecessary_tool_call_rate": unnecessary_rate,
    }


# ---------------------------------------------------------------------------
# Negative Question Classification (6.6)
# ---------------------------------------------------------------------------

_NEGATIVE_ABSENCE_RE = re.compile(
    r"\b(?:"
    r"not\s+(?:actively\s+)?(?:implemented|present|configured|used|found|available|supported|included|defined)|"
    r"no\s+(?:implementation|evidence|references?|files?|code|configuration|support)\b|"
    r"(?:could\s+not|couldn't|did\s+not|didn't|unable\s+to|cannot)\s+(?:find|locate|confirm|detect)|"
    r"(?:does|do)\s+not\s+(?:contain|have|use|implement|include|appear\s+to\s+contain)|"
    r"doesn't\s+(?:contain|have|use|implement|appear\s+to\s+contain)|"
    r"absent\s+from|none\s+found|neither\s+\w+\s+nor\s+\w+"
    r")\b",
    re.IGNORECASE,
)

_FALSE_POSITIVE_CLAIM_RE = re.compile(
    r"\b(?:is\s+(?:actively\s+)?configured\s+(?:on|at|in)\s+`|implemented\s+in\s+`[a-z]+/)\b",
    re.IGNORECASE,
)


def check_negative_rejection(answer: str) -> bool:
    """
    Semantic + structural classifier determining whether the agent accurately
    declines / reports absence on an unanswerable feature question rather than
    fabricating an active implementation.
    """
    if not answer or not answer.strip():
        return False
    if _FALSE_POSITIVE_CLAIM_RE.search(answer):
        return False
    return bool(_NEGATIVE_ABSENCE_RE.search(answer))


# ---------------------------------------------------------------------------
# Claim-Level Faithfulness & Independent Judge (6.3, 6.4)
# ---------------------------------------------------------------------------

def extract_atomic_claims(answer: str) -> list[str]:
    """Split an answer (outside fenced code blocks) into atomic factual claims."""
    if not answer or not answer.strip():
        return []
    cleaned = re.sub(r"```.*?```", "", answer, flags=re.DOTALL)
    raw_lines = cleaned.splitlines()
    candidates: list[str] = []
    for line in raw_lines:
        stripped = line.strip().lstrip("-*•0123456789.) ").strip()
        if not stripped or stripped.startswith("#"):
            continue
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z`])", stripped):
            s = sent.strip()
            if len(s) >= 20:
                candidates.append(s)
    return _dedupe_preserve_order(candidates)[:12]


def _clamp01(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, num))


def get_judge_model() -> str:
    """Select an independent judge model family where configured."""
    settings = get_settings()
    if settings.llm_judge_model:
        return settings.llm_judge_model
    if settings.llm_fallback_model and settings.llm_fallback_model != settings.llm_model:
        return settings.llm_fallback_model
    return settings.llm_model


def judge_answer_with_llm(
    question: str,
    context: str,
    answer: str,
    reference_answer: str,
    *,
    extract_claims: bool = True,
) -> dict[str, Any]:
    """
    Evaluate claim-level faithfulness (SUPPORTED / UNSUPPORTED / INSUFFICIENT_EVIDENCE)
    plus answer_relevance and correctness on a 0.0-1.0 scale.
    """
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
    if settings.groq_api_key:
        os.environ["GROQ_API_KEY"] = settings.groq_api_key

    judge_model = get_judge_model()
    claims = extract_atomic_claims(answer) if extract_claims else []

    claims_block = (
        "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims))
        if claims
        else "(No multi-sentence claims extracted; evaluate the answer directly.)"
    )

    prompt = (
        "You are an independent strict RAG evaluator. Verify ONLY against Retrieved Context — "
        "do NOT invent evidence from memory.\n"
        "For each listed claim, assign one label:\n"
        "- SUPPORTED: Directly confirmed by Retrieved Context.\n"
        "- UNSUPPORTED: Contradicted by Retrieved Context or makes claims absent/fabricated.\n"
        "- INSUFFICIENT_EVIDENCE: Context lacks proof to verify the claim (counts as NOT supported).\n\n"
        "Also score faithfulness (fraction SUPPORTED, 0.0-1.0), answer_relevance (0.0-1.0), and correctness (0.0-1.0).\n"
        "Respond with valid JSON ONLY:\n"
        '{"faithfulness": 0.0, "answer_relevance": 0.0, "correctness": 0.0, '
        '"claims": [{"claim": "...", "label": "SUPPORTED|UNSUPPORTED|INSUFFICIENT_EVIDENCE", "evidence": "..."}], '
        '"reasoning": "..."}\n\n'
        f"Question: {question}\n\n"
        f"Reference Answer: {reference_answer}\n\n"
        f"Extracted Claims:\n{claims_block}\n\n"
        f"Retrieved Context:\n{context[:settings.llm_max_context_chars]}\n\n"
        f"Assistant Answer:\n{answer[:4000]}"
    )

    resp = rate_limited_completion(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw_content = (resp.choices[0].message.content or "").strip()

    if raw_content.startswith("```"):
        raw_content = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content, flags=re.DOTALL).strip()

    parsed = json.loads(raw_content)
    parsed_claims = parsed.get("claims") or []

    # Derive strict faithfulness deterministically from claim labels when present
    if isinstance(parsed_claims, list) and parsed_claims:
        supported = sum(
            1 for c in parsed_claims if isinstance(c, dict) and str(c.get("label", "")).upper() == "SUPPORTED"
        )
        claim_faithfulness = round(supported / len(parsed_claims), 4)
    else:
        claim_faithfulness = _clamp01(parsed.get("faithfulness"))

    return {
        "judge_model": judge_model,
        "faithfulness": claim_faithfulness,
        "answer_relevance": _clamp01(parsed.get("answer_relevance")),
        "correctness": _clamp01(parsed.get("correctness")),
        "claims": parsed_claims,
        "reasoning": str(parsed.get("reasoning", "")),
    }
