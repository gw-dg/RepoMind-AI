import os

import litellm

from ..config.llm import rate_limited_completion
from ..config.settings import get_settings
from ..retriever.retriever import retrieve
from .models import RAGResponse
from .prompts import SYSTEM_PROMPT, build_prompt, format_context


def ask(
    query: str,
    repo_id: str,
    top_k: int = 5,
    language: str | None = None,
    element_type: str | None = None,
) -> RAGResponse:
    """
    Full RAG pipeline: retrieve relevant chunks → LLM → answer.

    Args:
        query: User's question.
        repo_id: Qdrant collection name.
        top_k: Number of chunks to retrieve.
        language: Optional language filter.
        element_type: Optional element type filter.

    Returns:
        RAGResponse with answer and sources.
    """
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key
    if settings.groq_api_key:
        os.environ["GROQ_API_KEY"] = settings.groq_api_key

    # 1. Retrieve
    results = retrieve(
        query=query,
        repo_id=repo_id,
        top_k=top_k,
        language=language,
        element_type=element_type,
    )

    # 2. Build prompt
    context = format_context(results)
    user_message = build_prompt(query, context)

    # 3. Call LLM
    response = rate_limited_completion(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    answer = response.choices[0].message.content or ""

    return RAGResponse(
        answer=answer,
        sources=results,
        repo_id=repo_id,
        query=query,
    )