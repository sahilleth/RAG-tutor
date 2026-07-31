import json
from pathlib import Path

import pytest

from app.rag.retrieval import (
    diversify_by_page,
    format_source_citation,
    merge_retrieval_results,
    filter_by_relative_score,
)
from app.rag.text_processing import clean_pdf_text, fix_hyphenation
from langchain_core.documents import Document


def test_fix_hyphenation():
    text = "This is a docu-\nment about learning."
    assert "document" in fix_hyphenation(text)


def test_clean_pdf_text_removes_page_footer():
    text = "Intro content Page 3 of 120 more content"
    cleaned = clean_pdf_text(text)
    assert "Page 3 of 120" not in cleaned
    assert "Intro content" in cleaned


def test_merge_retrieval_results_keeps_best_score():
    doc_a = Document(page_content="a", metadata={"score": 0.4})
    doc_b = Document(page_content="a", metadata={"score": 0.9})
    merged = merge_retrieval_results([[doc_a], [doc_b]])
    assert len(merged) == 1
    assert merged[0].metadata["score"] == 0.9


def test_diversify_by_page_prefers_unique_pages():
    docs = [
        Document(page_content="one", metadata={"score": 0.9, "source_file": "a.pdf", "page": 1}),
        Document(page_content="two", metadata={"score": 0.85, "source_file": "a.pdf", "page": 1}),
        Document(page_content="three", metadata={"score": 0.8, "source_file": "a.pdf", "page": 2}),
    ]
    selected = diversify_by_page(docs, k=2)
    pages = {(doc.metadata or {}).get("page") for doc in selected}
    assert len(selected) == 2
    assert 1 in pages and 2 in pages


def test_format_source_citation_includes_page_number():
    label = format_source_citation({"source_name": "book.pdf", "page": 11})
    assert label == "book.pdf (p. 12)"


def test_rerank_documents_prefers_keyword_overlap(monkeypatch):
    from app.core.config import chat_settings
    from app.rag.reranker import rerank_documents

    monkeypatch.setattr(chat_settings, "RERANKER_BACKEND", "keyword")

    docs = [
        Document(page_content="unrelated content", metadata={"score": 0.8}),
        Document(page_content="photosynthesis chlorophyll sunlight", metadata={"score": 0.7}),
    ]
    ranked = rerank_documents("photosynthesis sunlight", docs, k=1)
    assert "photosynthesis" in ranked[0].page_content


def test_extract_cited_pages_from_sources_line():
    from app.rag.citation_grounding import extract_cited_pages

    answer = "RAG uses retrieval.\n\nSources: p. 4, page 12"
    assert extract_cited_pages(answer) == [4, 12]


def test_validate_answer_citations_flags_invalid_pages():
    from app.rag.citation_grounding import validate_answer_citations

    docs = [
        Document(page_content="chunk", metadata={"page": 2}),
    ]
    validation = validate_answer_citations(
        "Answer text.\n\nSources: p. 3, p. 9",
        docs,
    )
    assert validation.grounded is False
    assert 9 in validation.invalid_pages
    assert 3 in validation.valid_pages


def test_apply_citation_grounding_rewrites_invalid_sources():
    from app.rag.citation_grounding import apply_citation_grounding

    docs = [
        Document(page_content="chunk", metadata={"page": 2}),
    ]
    answer = "Answer text.\n\nSources: p. 9"
    cleaned, validation = apply_citation_grounding(answer, docs)
    assert validation.invalid_pages == [9]
    assert "Removed unverified" in cleaned


def test_cross_encoder_rerank_drops_irrelevant_negative_scores(monkeypatch):
    from app.core.config import chat_settings
    from app.rag.reranker import _apply_rerank_threshold, _annotate_reranked_document

    monkeypatch.setattr(chat_settings, "RERANK_MIN_SCORE", 0.0)

    docs = [
        _annotate_reranked_document(
            Document(page_content="unrelated", metadata={"score": 0.8}),
            -9.13,
        ),
        _annotate_reranked_document(
            Document(page_content="also unrelated", metadata={"score": 0.7}),
            -9.5,
        ),
    ]
    filtered = _apply_rerank_threshold(docs, k=5)
    assert filtered == []


def test_resolve_namespace_sanitizes_values():
    from app.core.namespace import resolve_namespace

    assert resolve_namespace("user_123") == "user_123"
    assert resolve_namespace("bad namespace!") == "bad-namespace"
    assert resolve_namespace("") == ""
    from app.core.namespace import resolve_namespace

    assert resolve_namespace("user_123") == "user_123"
    assert resolve_namespace("bad namespace!") == "bad-namespace"
    assert resolve_namespace("") == ""


def test_filter_by_relative_score_drops_weak_cross_document_match():
    from app.rag.retrieval import filter_by_relative_score

    docs = [
        Document(
            page_content="rag architecture",
            metadata={"score": 0.9, "source_name": "RAG.pdf"},
        ),
        Document(
            page_content="attention mechanism",
            metadata={"score": 0.45, "source_name": "ATTENTIONisyouNEED.pdf"},
        ),
    ]
    filtered = filter_by_relative_score(docs)
    assert len(filtered) == 1
    assert filtered[0].metadata["source_name"] == "RAG.pdf"


def test_extract_source_citations_returns_unique_labels():
    from app.rag.retrieval import extract_source_citations

    docs = [
        Document(page_content="a", metadata={"source_name": "RAG.pdf", "page": 1, "score": 0.9}),
        Document(page_content="b", metadata={"source_name": "RAG.pdf", "page": 2, "score": 0.85}),
    ]
    assert extract_source_citations(docs) == ["RAG.pdf (p. 2)", "RAG.pdf (p. 3)"]


def test_bm25_corpus_roundtrip(tmp_path, monkeypatch):
    from app.core.config import ingestion_settings
    from app.db.bm25 import CorpusBM25Store

    monkeypatch.setattr(ingestion_settings, "DATA_DIR", str(tmp_path))
    store = CorpusBM25Store()
    texts = [
        "The Battle of Cannae was fought in 216 BC.",
        "Hannibal used a double envelopment tactic.",
    ]
    store.fit_corpus(texts)
    sparse = store.encode_query("Battle of Cannae")
    assert sparse["indices"]
    assert sparse["values"]

    store2 = CorpusBM25Store()
    assert store2.load() is True
    assert len(store2._corpus_texts) == 2
