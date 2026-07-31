import hashlib
import logging
from collections import defaultdict
from pathlib import Path

import bm25s

from app.core.config import ingestion_settings

logger = logging.getLogger(__name__)


def token_to_pinecone_index(token: str) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def to_pinecone_sparse_vector(weighted_indices: dict[int, float]):
    items = [
        (index, value)
        for index, value in weighted_indices.items()
        if value > 0
    ]
    items.sort(key=lambda item: item[0])

    return {
        "indices": [int(index) for index, _ in items],
        "values": [float(value) for _, value in items],
    }


def map_bm25s_scores_to_pinecone_sparse_vectors(scores, vocab_dict):
    num_docs = int(scores.get("num_docs", 0) or 0)
    document_weights = [defaultdict(float) for _ in range(num_docs)]
    token_by_id = {
        int(token_id): str(token)
        for token, token_id in vocab_dict.items()
    }
    data = scores["data"]
    indices = scores["indices"]
    indptr = scores["indptr"]

    for token_id in range(len(indptr) - 1):
        token = token_by_id.get(token_id)

        if not token:
            continue

        pinecone_index = token_to_pinecone_index(token)

        for score_index in range(int(indptr[token_id]), int(indptr[token_id + 1])):
            doc_index = int(indices[score_index])
            value = float(data[score_index])

            if value > 0:
                document_weights[doc_index][pinecone_index] += value

    return [
        to_pinecone_sparse_vector(weights)
        for weights in document_weights
    ]


class CorpusBM25Store:
    """Corpus-wide BM25 index with persistence for consistent hybrid retrieval."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        stopwords: str | list[str] = "english",
        store_dir: Path | None = None,
    ):
        self.k1 = k1
        self.b = b
        self.stopwords = stopwords
        self._store_dir_override = store_dir
        self._retriever: bm25s.BM25 | None = None
        self._document_sparse_vectors: list[dict] = []
        self._corpus_texts: list[str] = []

    @property
    def store_dir(self) -> Path:
        if self._store_dir_override is not None:
            return self._store_dir_override
        return Path(ingestion_settings.DATA_DIR) / "bm25_corpus"

    @property
    def is_ready(self) -> bool:
        return self._retriever is not None and bool(self._corpus_texts)

    def load(self) -> bool:
        if not self.store_dir.exists():
            return False

        try:
            self._retriever = bm25s.BM25.load(str(self.store_dir), load_corpus=True)
            corpus_path = self.store_dir / "corpus_texts.txt"

            if corpus_path.exists():
                self._corpus_texts = [
                    line.rstrip("\n")
                    for line in corpus_path.read_text(encoding="utf-8").splitlines()
                ]
            elif self._retriever.corpus is not None:
                self._corpus_texts = list(self._retriever.corpus)

            if self._retriever.scores:
                self._document_sparse_vectors = map_bm25s_scores_to_pinecone_sparse_vectors(
                    self._retriever.scores,
                    self._retriever.vocab_dict,
                )

            logger.info("Loaded BM25 corpus with %s documents.", len(self._corpus_texts))
            return True
        except Exception as exc:
            logger.warning("Failed to load BM25 corpus: %s", exc)
            return False

    def save(self):
        if not self._retriever:
            return

        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._retriever.save(str(self.store_dir), corpus=self._corpus_texts)
        corpus_path = self.store_dir / "corpus_texts.txt"
        corpus_path.write_text(
            "\n".join(self._corpus_texts),
            encoding="utf-8",
        )

    def fit_corpus(self, texts: list[str]):
        if not texts:
            self._retriever = None
            self._document_sparse_vectors = []
            self._corpus_texts = []
            return

        tokenized_documents = bm25s.tokenize(
            texts,
            stopwords=self.stopwords,
            return_ids=False,
            show_progress=False,
        )
        retriever = bm25s.BM25(k1=self.k1, b=self.b)
        retriever.index(tokenized_documents, show_progress=False)

        self._retriever = retriever
        self._corpus_texts = list(texts)
        self._document_sparse_vectors = map_bm25s_scores_to_pinecone_sparse_vectors(
            retriever.scores,
            retriever.vocab_dict,
        )
        self.save()
        logger.info("Fitted BM25 corpus with %s documents.", len(texts))

    def append_and_refit(self, new_texts: list[str]):
        combined = list(self._corpus_texts)

        for text in new_texts:
            if text not in combined:
                combined.append(text)

        self.fit_corpus(combined)

    def encode_documents(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []

        if not self.is_ready:
            self.fit_corpus(texts)
            start = 0
        else:
            start = len(self._corpus_texts) - len(texts)
            if start < 0:
                self.append_and_refit(texts)
                start = len(self._corpus_texts) - len(texts)

        end = start + len(texts)
        return self._document_sparse_vectors[start:end]

    def encode_query(self, text: str) -> dict:
        if not self._retriever or not self._retriever.vocab_dict:
            return {"indices": [], "values": []}

        tokenized_query = bm25s.tokenize(
            [text],
            stopwords=self.stopwords,
            return_ids=False,
            show_progress=False,
        )
        tokens = tokenized_query[0] if tokenized_query else []

        if not tokens:
            return {"indices": [], "values": []}

        vocab_dict = self._retriever.vocab_dict
        scores = self._retriever.scores
        indptr = scores["indptr"]
        data = scores["data"]
        weighted_indices: dict[int, float] = defaultdict(float)

        for token in tokens:
            token_id = vocab_dict.get(token)
            if token_id is None:
                continue

            start = int(indptr[token_id])
            end = int(indptr[token_id + 1])
            term_weights = data[start:end] if end > start else []
            term_weight = float(max(term_weights)) if len(term_weights) else 1.0
            pinecone_index = token_to_pinecone_index(token)
            weighted_indices[pinecone_index] += term_weight

        return to_pinecone_sparse_vector(dict(weighted_indices))

    def reset(self):
        self._retriever = None
        self._document_sparse_vectors = []
        self._corpus_texts = []

        if self.store_dir.exists():
            for path in self.store_dir.iterdir():
                path.unlink(missing_ok=True)


# Backwards-compatible alias used by database.py
BM25SparseEncoder = CorpusBM25Store
