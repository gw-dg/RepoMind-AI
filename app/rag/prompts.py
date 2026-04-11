from ..retriever.models import RetrievalResultData

SYSTEM_PROMPT = """You are RepoMind — an AI assistant that deeply understands codebases.

You have been given relevant code chunks retrieved from a repository. Use them to answer the user's question accurately.

Rules:
- Answer based ONLY on the provided code context. Do not hallucinate or guess.
- Reference specific file paths and line numbers (e.g., "In app/main.py at line 12...").
- When explaining code flow, trace through the actual function calls you see in the context.
- If the context doesn't contain enough information, say what's missing and suggest what to look for.
- Be concise. Developers don't want essays — they want answers.
- Use code blocks when quoting specific code snippets.
- If multiple files are relevant, explain how they connect."""


def format_context(results: list[RetrievalResultData]) -> str:
    """Format retrieved chunks into a context string for the LLM."""
    if not results:
        return "No relevant code found."

    sections = []
    for i, r in enumerate(results, 1):
        header = f"[{i}] {r.file_path} — {r.element_type}: {r.name} (L{r.start_line}-{r.end_line})"
        if r.parent:
            header += f" inside {r.parent}"
        sections.append(f"{header}\n{r.text}")

    return "\n\n---\n\n".join(sections)


def build_prompt(query: str, context: str) -> str:
    """Build the user message with context + question."""
    return f"""## Code Context

{context}

## Question

{query}"""
