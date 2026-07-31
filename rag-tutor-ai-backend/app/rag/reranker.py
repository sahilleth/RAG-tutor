import logging
from functools import lru_cache

import requests
from langchain_core.documents import Document

from app.core.config import chat_settings

logger = logging.getLogger(__name__)


def _annotate_reranked_document(
    document: Document,
    rerank_score: float,
) -> Document:
    metadata = dict(document.metadata or {})
    if "retrieval_score" not in metadata:
        metadata["retrieval_score"] = float(metadata.get("score", 0.0))
    metadata["rerank_score"] = float(rerank_score)
    metadata["score"] = metadata["retrieval_score"]
    return Document(page_content=document.page_content, metadata=metadata)


def _apply_rerank_threshold(documents: list[Document], k: int) -> list[Document]:
    min_score = chat_settings.RERANK_MIN_SCORE
    filtered = [
        document
        for document in documents
        if float((document.metadata or {}).get("rerank_score", min_score))
        >= min_score
    ]

    if not filtered:
        logger.info(
            "No chunks passed rerank threshold %.2f for query.",
            min_score,
        )
        return []

    return filtered[:k]


def _keyword_rerank(query: str, documents: list[Document], k: int) -> list[Document]:
    query_terms = set(query.lower().split())

    def rerank_score(document: Document) -> float:
        metadata = document.metadata or {}
        base = float(metadata.get("score", 0.0))
        content = document.page_content.lower()
        overlap = sum(1 for term in query_terms if term in content)
        return base + (0.12 * overlap)

    ranked = sorted(documents, key=rerank_score, reverse=True)
    results = []

    for document in ranked[:k]:
        metadata = dict(document.metadata or {})
        metadata["retrieval_score"] = float(metadata.get("score", 0.0))
        metadata["rerank_score"] = metadata["retrieval_score"]
        results.append(
            Document(page_content=document.page_content, metadata=metadata)
        )

    return results


@lru_cache(maxsize=1)
def _get_cross_encoder():
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for cross-encoder reranking. "
            "Install it with: pip install sentence-transformers"
        ) from exc

    return CrossEncoder(chat_settings.RERANKER_MODEL)


def _cross_encoder_rerank(
    query: str,
    documents: list[Document],
    k: int,
) -> list[Document]:
    if not documents:
        return []

    try:
        model = _get_cross_encoder()
        pairs = [(query, document.page_content) for document in documents]
        scores = model.predict(pairs)

        ranked = sorted(
            zip(documents, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        results = [
            _annotate_reranked_document(document, float(score))
            for document, score in ranked
        ]
        return _apply_rerank_threshold(results, k)
    except Exception as exc:
        logger.warning(
            "Cross-encoder rerank failed (%s). Falling back to keyword rerank.",
            exc,
        )
        return _keyword_rerank(query, documents, k)


def _cohere_rerank(query: str, documents: list[Document], k: int) -> list[Document]:
    api_key = chat_settings.COHERE_API_KEY
    if not api_key:
        logger.warning("COHERE_API_KEY is not configured. Using keyword rerank.")
        return _keyword_rerank(query, documents, k)

    response = requests.post(
        "https://api.cohere.com/v1/rerank",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": chat_settings.COHERE_RERANK_MODEL,
            "query": query,
            "documents": [document.page_content for document in documents],
            "top_n": k,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()

    ranked: list[Document] = []
    for item in payload.get("results", []):
        index = int(item["index"])
        document = documents[index]
        ranked.append(
            _annotate_reranked_document(
                document,
                float(item.get("relevance_score", 0.0)),
            )
        )

    return _apply_rerank_threshold(ranked, k)


def rerank_documents(query: str, documents: list[Document], k: int) -> list[Document]:
    if not chat_settings.ENABLE_RERANKING or not documents:
        return documents[:k]

    candidates = documents[: chat_settings.RERANK_TOP_N]
    backend = chat_settings.RERANKER_BACKEND.lower()

    if backend == "cross_encoder":
        return _cross_encoder_rerank(query, candidates, k)

    if backend == "cohere":
        try:
            return _cohere_rerank(query, candidates, k)
        except Exception as exc:
            logger.warning(
                "Cohere rerank failed (%s). Falling back to keyword rerank.",
                exc,
            )
            return _keyword_rerank(query, candidates, k)

    return _keyword_rerank(query, candidates, k)
