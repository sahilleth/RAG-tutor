import logging
import re

import google.generativeai as genai

from app.core.config import chat_settings, global_settings

logger = logging.getLogger(__name__)


def _gemini_generate(prompt: str) -> str:
    if not global_settings.GOOGLE_API_KEY:
        return ""

    try:
        genai.configure(api_key=global_settings.GOOGLE_API_KEY)
        model = genai.GenerativeModel(chat_settings.LLM_MODEL)
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.2, "max_output_tokens": 256},
        )
        return (response.text or "").strip()
    except Exception as exc:
        logger.warning("Query enhancement failed: %s", exc)
        return ""


def expand_query(query: str) -> list[str]:
    """Return paraphrased search queries for multi-query retrieval."""
    if not chat_settings.ENABLE_QUERY_EXPANSION:
        return []

    prompt = (
        "Rewrite this student question into 2 short search queries that would help "
        "retrieve relevant textbook passages. Return one query per line, no numbering.\n\n"
        f"Question: {query}"
    )
    text = _gemini_generate(prompt)
    if not text:
        return []

    queries = []
    for line in text.splitlines():
        line = re.sub(r"^\d+[\).\s-]+", "", line).strip(" -\"'")
        if line and line.lower() != query.lower():
            queries.append(line)

    return queries[: chat_settings.QUERY_EXPANSION_COUNT]


def generate_hyde_query(query: str) -> str:
    """Hypothetical document embedding — generate a passage that might answer the query."""
    if not chat_settings.ENABLE_HYDE:
        return ""

    prompt = (
        "Write a short factual textbook-style paragraph (3-5 sentences) that would "
        "answer the following student question. Use neutral academic tone.\n\n"
        f"Question: {query}"
    )
    return _gemini_generate(prompt)


def build_search_queries(query: str, history: list[dict] | None = None) -> list[str]:
    """Build all queries to run against the vector index."""
    queries = [query.strip()]
    history = history or []

    if history and chat_settings.CHAT_HISTORY_TURNS > 0:
        recent = history[-(chat_settings.CHAT_HISTORY_TURNS * 2) :]
        context_bits = [
            f"{item['role']}: {item['content']}"
            for item in recent
            if item.get("content")
        ]
        if context_bits:
            contextual = (
                "Conversation:\n"
                + "\n".join(context_bits)
                + f"\n\nLatest question: {query}\n"
                "Standalone search query:"
            )
            rewritten = _gemini_generate(contextual)
            if rewritten and rewritten.lower() != query.lower():
                queries.append(rewritten.strip())

    queries.extend(expand_query(query))

    hyde = generate_hyde_query(query)
    if hyde:
        queries.append(hyde)

    unique_queries = []
    seen = set()
    for item in queries:
        normalized = item.strip().lower()
        if item.strip() and normalized not in seen:
            seen.add(normalized)
            unique_queries.append(item.strip())

    if chat_settings.ENABLE_MULTI_QUERY:
        return unique_queries

    return unique_queries[:1]
