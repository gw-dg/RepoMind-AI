#!/usr/bin/env python3
"""
End-to-end auditable evaluation runner for RepoMind.

Computes deterministic chunker/graph metrics, retrieval IR metrics (dense vs hybrid),
strict citation grounding (files, lines, symbols), rich tool metrics, negative
question classification, and claim-level faithfulness via an independent judge.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from app.agent.agent import run_agent
from app.retriever.retriever import retrieve
from evals.metrics import (
    build_repo_ground_truth_index,
    check_citation_grounding,
    check_negative_rejection,
    compute_chunker_and_graph_metrics,
    compute_tool_metrics,
    hit_rate_at_k,
    judge_answer_with_llm,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _mean_optional(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    return round(sum(valid) / len(valid), 4) if valid else None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def load_dataset(dataset_path: str | Path, suite: str = "all") -> list[dict[str, Any]]:
    with open(dataset_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    if suite == "all":
        return items
    return [it for it in items if it.get("suite", "regression") == suite]


def evaluate_retrieval(
    dataset: list[dict[str, Any]],
    repo_id: str,
    k: int = 5,
    mode: str = "hybrid",
) -> dict[str, Any]:
    """Run vector/hybrid retrieval evaluation over all answerable dataset items."""
    answerable = [item for item in dataset if not item.get("is_unanswerable")]
    per_question: list[dict[str, Any]] = []

    file_precisions: list[float] = []
    file_recalls: list[float] = []
    file_hits: list[float] = []
    file_mrrs: list[float] = []
    file_ndcgs: list[float] = []

    symbol_precisions: list[float] = []
    symbol_recalls: list[float] = []
    symbol_hits: list[float] = []
    symbol_mrrs: list[float] = []
    latencies_ms: list[float] = []

    for idx, item in enumerate(answerable, start=1):
        print(f"[retrieval:{mode} {idx}/{len(answerable)}] {item['id']}", flush=True)
        t0 = time.perf_counter()
        results = retrieve(query=item["question"], repo_id=repo_id, top_k=k, mode=mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_files = [r.file_path.replace("\\", "/") for r in results]
        retrieved_symbols = [r.name.split(" (part ")[0] for r in results]

        expected_files = set(item.get("expected_files", []))
        expected_symbols = set(item.get("expected_symbols", []))

        fp = precision_at_k(retrieved_files, expected_files, k)
        fr = recall_at_k(retrieved_files, expected_files, k)
        fh = hit_rate_at_k(retrieved_files, expected_files, k)
        fm = reciprocal_rank(retrieved_files, expected_files)
        fn = ndcg_at_k(retrieved_files, expected_files, k)

        file_precisions.append(fp)
        file_recalls.append(fr)
        file_hits.append(fh)
        file_mrrs.append(fm)
        file_ndcgs.append(fn)

        row: dict[str, Any] = {
            "id": item["id"],
            "suite": item.get("suite", "regression"),
            "split": item.get("split", "dev"),
            "file_precision_at_k": round(fp, 4),
            "file_recall_at_k": round(fr, 4),
            "file_hit_at_k": fh,
            "file_mrr": round(fm, 4),
            "file_ndcg_at_k": round(fn, 4),
            "latency_ms": round(elapsed_ms, 2),
            "retrieved_files": retrieved_files,
        }

        if expected_symbols:
            sp = precision_at_k(retrieved_symbols, expected_symbols, k)
            sr = recall_at_k(retrieved_symbols, expected_symbols, k)
            sh = hit_rate_at_k(retrieved_symbols, expected_symbols, k)
            sm = reciprocal_rank(retrieved_symbols, expected_symbols)
            symbol_precisions.append(sp)
            symbol_recalls.append(sr)
            symbol_hits.append(sh)
            symbol_mrrs.append(sm)
            row["symbol_precision_at_k"] = round(sp, 4)
            row["symbol_recall_at_k"] = round(sr, 4)
            row["symbol_hit_at_k"] = sh
            row["symbol_mrr"] = round(sm, 4)

        per_question.append(row)

    return {
        "k": k,
        "retrieval_mode": mode,
        "num_queries": len(answerable),
        "summary": {
            f"file_precision@{k}": _mean(file_precisions),
            f"file_recall@{k}": _mean(file_recalls),
            f"file_hit_rate@{k}": _mean(file_hits),
            "file_mrr": _mean(file_mrrs),
            f"file_ndcg@{k}": _mean(file_ndcgs),
            f"symbol_precision@{k}": _mean(symbol_precisions),
            f"symbol_recall@{k}": _mean(symbol_recalls),
            f"symbol_hit_rate@{k}": _mean(symbol_hits),
            "symbol_mrr": _mean(symbol_mrrs),
            "latency_p50_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
            "latency_p95_ms": _percentile(latencies_ms, 95.0),
        },
        "per_question": per_question,
    }


def evaluate_agent(
    dataset: list[dict[str, Any]],
    repo_id: str,
    repo_files: set[str],
    use_llm_judge: bool = True,
    on_checkpoint=None,
    file_line_counts: dict[str, int] | None = None,
    file_symbols: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Run full LangGraph agent evaluation with strict grounding + claim-level faithfulness."""
    per_question: list[dict[str, Any]] = []
    tool_recalls: list[float] = []
    tool_precisions: list[float] = []
    dup_rates: list[float] = []
    tool_counts: list[float] = []
    expected_coverages: list[float] = []
    unnecessary_rates: list[float] = []

    citation_coverages: list[float | None] = []
    repo_groundings: list[float | None] = []
    tool_groundings: list[float | None] = []
    invalid_cit_rates: list[float] = []
    line_accuracies: list[float | None] = []
    sym_groundings: list[float | None] = []

    iterations_list: list[float] = []
    latencies_ms: list[float] = []
    total_tokens_list: list[int] = []
    negative_passes: list[float] = []
    faithfulness_scores: list[float] = []
    relevance_scores: list[float] = []
    correctness_scores: list[float] = []

    for idx, item in enumerate(dataset, start=1):
        print(f"[agent {idx}/{len(dataset)}] {item['id']}", flush=True)
        t0 = time.perf_counter()
        response = run_agent(repo_id=repo_id, question=item["question"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        iterations_list.append(float(response.iterations))

        req_tools = item.get("required_tools", item.get("expected_tools", []))
        opt_tools = item.get("optional_tools", [])
        tool_metrics = compute_tool_metrics(response.tool_calls, req_tools, opt_tools)
        actual_tools = [tc.tool for tc in response.tool_calls]
        tool_text = "\n".join(tc.result for tc in response.tool_calls)

        tool_recalls.append(tool_metrics["tool_recall"])
        tool_precisions.append(tool_metrics["tool_precision"])
        dup_rates.append(tool_metrics["duplicate_call_rate"])
        tool_counts.append(float(tool_metrics["tool_call_count"]))
        expected_coverages.append(tool_metrics["expected_tool_coverage"])
        unnecessary_rates.append(tool_metrics["unnecessary_tool_call_rate"])

        citations_required = not bool(item.get("is_unanswerable"))
        grounding = check_citation_grounding(
            response.answer,
            repo_files,
            tool_text,
            citations_required=citations_required,
            file_line_counts=file_line_counts,
            file_symbols=file_symbols,
        )
        citation_coverages.append(grounding["citation_coverage"])
        repo_groundings.append(grounding["repo_grounding_rate"])
        tool_groundings.append(grounding["tool_grounding_rate"])
        invalid_cit_rates.append(grounding["invalid_citation_rate"])
        line_accuracies.append(grounding["line_range_accuracy"])
        sym_groundings.append(grounding["symbol_grounding_rate"])

        usage = getattr(response, "token_usage", {}) or {}
        if usage.get("total_tokens"):
            total_tokens_list.append(int(usage["total_tokens"]))

        row: dict[str, Any] = {
            "id": item["id"],
            "suite": item.get("suite", "regression"),
            "split": item.get("split", "dev"),
            "category": item.get("category", ""),
            "trace_id": getattr(response, "trace_id", ""),
            "iterations": response.iterations,
            "tools_used": actual_tools,
            **tool_metrics,
            "cited_files": grounding["cited_files"],
            "citation_coverage": grounding["citation_coverage"],
            "repo_grounding_rate": grounding["repo_grounding_rate"],
            "tool_grounding_rate": grounding["tool_grounding_rate"],
            "invalid_citation_rate": grounding["invalid_citation_rate"],
            "line_range_accuracy": grounding["line_range_accuracy"],
            "symbol_grounding_rate": grounding["symbol_grounding_rate"],
            "hallucinated_files": grounding["hallucinated_files"],
            "invalid_line_ranges": grounding["invalid_line_ranges"],
            "hallucinated_symbols": grounding["hallucinated_symbols"],
            "token_usage": usage,
            "latency_ms": round(elapsed_ms, 2),
        }

        if item.get("is_unanswerable"):
            rejected = check_negative_rejection(response.answer)
            negative_passes.append(1.0 if rejected else 0.0)
            row["negative_rejected"] = rejected

        if use_llm_judge:
            try:
                judge = judge_answer_with_llm(
                    question=item["question"],
                    context=tool_text,
                    answer=response.answer,
                    reference_answer=item.get("reference_answer", ""),
                )
                faithfulness_scores.append(judge["faithfulness"])
                relevance_scores.append(judge["answer_relevance"])
                correctness_scores.append(judge["correctness"])
                row["llm_judge"] = judge
            except Exception as exc:
                row["llm_judge_error"] = str(exc)

        per_question.append(row)
        print(
            f"  -> tools={actual_tools} iter={response.iterations} "
            f"prec={tool_metrics['tool_precision']} grounding={grounding['repo_grounding_rate']} ({elapsed_ms:.0f}ms)",
            flush=True,
        )
        if on_checkpoint:
            on_checkpoint({"per_question": list(per_question)})

    summary: dict[str, Any] = {
        "num_queries": len(dataset),
        "avg_tool_recall": _mean(tool_recalls),
        "avg_tool_precision": _mean(tool_precisions),
        "duplicate_call_rate": _mean(dup_rates),
        "mean_tool_calls": _mean(tool_counts),
        "expected_tool_coverage": _mean(expected_coverages),
        "unnecessary_tool_call_rate": _mean(unnecessary_rates),
        "citation_coverage": _mean_optional(citation_coverages),
        "avg_repo_citation_grounding": _mean_optional(repo_groundings),
        "avg_tool_citation_grounding": _mean_optional(tool_groundings),
        "invalid_citation_rate": _mean(invalid_cit_rates),
        "line_range_accuracy": _mean_optional(line_accuracies),
        "symbol_grounding_rate": _mean_optional(sym_groundings),
        "negative_rejection_rate": _mean(negative_passes),
        "avg_iterations": _mean(iterations_list),
        "total_tokens": sum(total_tokens_list),
        "latency_p50_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
        "latency_p95_ms": _percentile(latencies_ms, 95.0),
    }

    if use_llm_judge and faithfulness_scores:
        summary["avg_faithfulness"] = _mean(faithfulness_scores)
        summary["avg_answer_relevance"] = _mean(relevance_scores)
        summary["avg_correctness"] = _mean(correctness_scores)

    return {"summary": summary, "per_question": per_question}


def run_evaluation(
    repo_id: str = "RepoMind-AI",
    repo_path: str = ".",
    dataset_path: str = "evals/dataset.json",
    mode: str = "all",
    k: int = 5,
    retrieval_mode: str = "hybrid",
    suite: str = "all",
    use_llm_judge: bool = True,
    output_path: str = "evals/results/latest.json",
) -> dict[str, Any]:
    """Run selected evaluation stages and save an auditable JSON report."""
    dataset = load_dataset(dataset_path, suite=suite)
    report: dict[str, Any] = {
        "repo_id": repo_id,
        "mode": mode,
        "retrieval_mode": retrieval_mode,
        "suite": suite,
        "k": k,
    }

    repo_root = Path(repo_path).resolve()
    repo_files: set[str] = set()
    file_line_counts: dict[str, int] = {}
    file_symbols: dict[str, set[str]] = {}
    if repo_root.exists():
        repo_files, file_line_counts, file_symbols = build_repo_ground_truth_index(str(repo_root))

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    def _save_report() -> None:
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if mode in ("chunker", "all"):
        report["chunker_and_graph"] = compute_chunker_and_graph_metrics(str(repo_root))
        _save_report()

    if mode in ("retrieval", "all"):
        report["retrieval"] = evaluate_retrieval(dataset, repo_id=repo_id, k=k, mode=retrieval_mode)
        _save_report()

    if mode in ("agent", "all"):
        def _ckpt(partial_agent: dict[str, Any]) -> None:
            report["agent"] = partial_agent
            _save_report()

        report["agent"] = evaluate_agent(
            dataset,
            repo_id=repo_id,
            repo_files=repo_files,
            use_llm_judge=use_llm_judge,
            on_checkpoint=_ckpt,
            file_line_counts=file_line_counts,
            file_symbols=file_symbols,
        )

    _save_report()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RepoMind RAG evaluations")
    parser.add_argument("--repo-id", default="RepoMind-AI", help="Qdrant collection name")
    parser.add_argument("--repo-path", default=".", help="Path to local repo checkout")
    parser.add_argument("--dataset", default="evals/dataset.json", help="Path to eval dataset JSON")
    parser.add_argument("--mode", choices=["chunker", "retrieval", "agent", "all"], default="all")
    parser.add_argument("--retrieval-mode", choices=["hybrid", "dense"], default="hybrid")
    parser.add_argument("--suite", choices=["all", "regression", "extended"], default="all")
    parser.add_argument("--k", type=int, default=5, help="Top-K cutoff for retrieval metrics")
    parser.add_argument("--no-judge", action="store_true", help="Disable LLM-as-a-Judge scoring")
    parser.add_argument("--output", default="evals/results/latest.json", help="Output report JSON path")
    args = parser.parse_args()

    report = run_evaluation(
        repo_id=args.repo_id,
        repo_path=args.repo_path,
        dataset_path=args.dataset,
        mode=args.mode,
        k=args.k,
        retrieval_mode=args.retrieval_mode,
        suite=args.suite,
        use_llm_judge=not args.no_judge,
        output_path=args.output,
    )

    print("\n=== RepoMind Evaluation Summary ===")
    for section in ("chunker_and_graph", "retrieval", "agent"):
        if section in report:
            data = report[section]
            summary = data.get("summary", data)
            print(f"\n[{section}]")
            print(json.dumps({k_: v_ for k_, v_ in summary.items() if k_ != "errors"}, indent=2))
    print(f"\nFull report written to: {args.output}")


if __name__ == "__main__":
    main()
