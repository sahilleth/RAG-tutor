import logging
from collections import defaultdict

from langchain_core.documents import Document

from app.core.config import chat_settings

logger = logging.getLogger(__name__)


def _doc_key(document: Document) -> str:
    metadata = document.metadata or {}
    return "|".join([
        str(metadata.get("source_file", "")),
        str(metadata.get("page", "")),
        str(metadata.get("page_chunk_index", "")),
        document.page_content[:80],
    ])


def merge_retrieval_results(result_lists: list[list[Document]]) -> list[Document]:
    merged: dict[str, Document] = {}

    for documents in result_lists:
        for document in documents:
            key = _doc_key(document)
            score = float((document.metadata or {}).get("score", 0.0))
            existing = merged.get(key)

            if existing is None or score > float(
                (existing.metadata or {}).get("score", 0.0)
            ):
                merged[key] = document

    return sorted(
        merged.values(),
        key=lambda doc: float((doc.metadata or {}).get("score", 0.0)),
        reverse=True,
    )


def apply_score_threshold(documents: list[Document]) -> list[Document]:
    threshold = chat_settings.RETRIEVAL_SCORE_THRESHOLD
    if threshold <= 0:
        return documents

    filtered = [
        document
        for document in documents
        if float((document.metadata or {}).get("score", 0.0)) >= threshold
    ]
    return filtered or documents[: chat_settings.RETRIEVAL_K]


def filter_by_relative_score(documents: list[Document]) -> list[Document]:
    """Drop weakly related chunks from other PDFs that slipped into retrieval."""
    if not documents:
        return []

    scores = []
    for document in documents:
        metadata = document.metadata or {}
        if metadata.get("rerank_score") is not None:
            scores.append(float(metadata["rerank_score"]))
        else:
            scores.append(float(metadata.get("score", 0.0)))
    max_score = max(scores)
    min_relative = chat_settings.RETRIEVAL_MIN_RELATIVE_SCORE

    if max_score <= 0 or min_relative <= 0:
        return documents

    threshold = max_score * min_relative
    relevant = [
        document
        for document, score in zip(documents, scores)
        if score >= threshold
    ]

    return relevant or documents[:1]


def extract_source_citations(documents: list[Document]) -> list[str]:
    """Return unique source labels only for chunks kept in the final context."""
    labels = []

    for document in documents:
        label = format_source_citation(document.metadata or {})
        if label not in labels:
            labels.append(label)

    return labels


def diversify_by_page(documents: list[Document], k: int) -> list[Document]:
    """Page-level MMR-lite: prefer diverse pages before repeating the same page."""
    if not chat_settings.ENABLE_MMR or not documents:
        return documents[:k]

    selected: list[Document] = []
    seen_pages: set[tuple] = set()
    remaining = list(documents)

    while remaining and len(selected) < k:
        best_index = 0
        best_score = float("-inf")

        for index, document in enumerate(remaining):
            metadata = document.metadata or {}
            page_key = (metadata.get("source_file"), metadata.get("page"))
            base_score = float(metadata.get("score", 0.0))
            penalty = 0.15 if page_key in seen_pages else 0.0

            if selected:
                primary_source = (selected[0].metadata or {}).get("source_file")
                current_source = metadata.get("source_file")
                top_score = float((selected[0].metadata or {}).get("score", 0.0))

                if (
                    current_source != primary_source
                    and base_score < top_score * chat_settings.RETRIEVAL_MIN_RELATIVE_SCORE
                ):
                    penalty += 0.35

            mmr_score = (
                chat_settings.MMR_LAMBDA * base_score
                - (1 - chat_settings.MMR_LAMBDA) * penalty
            )

            if mmr_score > best_score:
                best_score = mmr_score
                best_index = index

        chosen = remaining.pop(best_index)
        selected.append(chosen)
        metadata = chosen.metadata or {}
        seen_pages.add((metadata.get("source_file"), metadata.get("page")))

    return selected


from app.rag.reranker import rerank_documents

__all__ = [
    "merge_retrieval_results",
    "apply_score_threshold",
    "filter_by_relative_score",
    "extract_source_citations",
    "diversify_by_page",
    "rerank_documents",
    "enrich_context_documents",
    "compress_context_documents",
    "format_source_citation",
]


def enrich_context_documents(documents: list[Document]) -> list[Document]:
    """Prefer parent page context when available for generation."""
    enriched = []

    for document in documents:
        metadata = dict(document.metadata or {})
        page_context = metadata.get("page_context")

        if page_context and len(page_context) > len(document.page_content):
            enriched.append(
                Document(
                    page_content=page_context,
                    metadata={
                        **metadata,
                        "context_strategy": "page_context",
                    },
                )
            )
        else:
            enriched.append(document)

    return enriched


def compress_context_documents(documents: list[Document]) -> list[Document]:
    max_chars = chat_settings.MAX_CONTEXT_CHARS
    if max_chars <= 0:
        return documents

    compressed = []
    used = 0

    for document in documents:
        content = document.page_content
        remaining = max_chars - used

        if remaining <= 0:
            break

        if len(content) > remaining:
            content = content[:remaining].rstrip() + "..."

        compressed.append(
            Document(page_content=content, metadata=dict(document.metadata or {}))
        )
        used += len(content)

    return compressed


def format_source_citation(metadata: dict) -> str:
    source = (
        metadata.get("source_name")
        or metadata.get("source_file")
        or metadata.get("source")
        or "unknown"
    )
    page = metadata.get("page")

    if isinstance(page, int):
        return f"{source} (p. {page + 1})"

    return str(source)
