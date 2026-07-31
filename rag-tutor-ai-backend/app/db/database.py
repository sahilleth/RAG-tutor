import hashlib
import json
import logging
from pathlib import Path
from threading import RLock
from typing import Any

import requests
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore

from app.core.config import chat_settings, ingestion_settings, global_settings
from app.core.namespace import get_current_namespace, namespace_storage_key, resolve_namespace
from app.db.bm25 import CorpusBM25Store
from app.rag.query_enhancement import build_search_queries
from app.rag.retrieval import (
    apply_score_threshold,
    compress_context_documents,
    diversify_by_page,
    enrich_context_documents,
    filter_by_relative_score,
    merge_retrieval_results,
    rerank_documents,
)

logger = logging.getLogger(__name__)


class HuggingFaceRouterEmbeddings(Embeddings):
    def __init__(
        self,
        api_key: str,
        model_name: str,
        api_base_url: str,
        dimensions: int
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.dimensions = dimensions
        self.api_url = (
            f"{api_base_url.rstrip('/')}/models/"
            f"{model_name}/pipeline/feature-extraction"
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        response = self._post({"inputs": [self._clean_text(text) for text in texts]})

        if self._is_vector(response):
            response = [response]

        return [self._normalize(self._coerce_vector(item)) for item in response]

    def embed_query(self, text: str) -> list[float]:
        response = self._post({"inputs": self._clean_text(text)})
        return self._normalize(self._coerce_vector(response))

    def _post(self, payload: dict[str, Any]):
        from app.core.retry import retry_call

        def send_request():
            response = requests.post(
                self.api_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=60,
            )
            response.raise_for_status()
            return response

        try:
            response = retry_call(
                send_request,
                operation_name="Hugging Face embedding request",
            )
        except requests.exceptions.HTTPError as exc:
            response = exc.response
            status_code = response.status_code if response is not None else "unknown"
            response_text = response.text[:500] if response is not None else str(exc)
            permission_hint = (
                " The token was accepted, but it is not allowed to call "
                "Inference Providers. Create a Hugging Face fine-grained "
                "user access token with 'Make calls to Inference Providers' "
                "permission and set it as HUGGINGFACEHUB_API_TOKEN."
                if status_code == 403
                else ""
            )
            raise RuntimeError(
                "Hugging Face embedding request failed "
                f"with status {status_code}: {response_text}{permission_hint}"
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                "Hugging Face embedding request failed. "
                "Check HUGGINGFACEHUB_API_TOKEN, outbound network/DNS access, "
                f"and that {self.api_url} is reachable. Root cause: {exc}"
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError(
                "Hugging Face returned a non-JSON embedding response: "
                f"{response.text[:500]}"
            ) from exc

        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"Hugging Face embedding error: {data['error']}")

        if isinstance(data, dict) and "embeddings" in data:
            return data["embeddings"]

        if isinstance(data, dict):
            raise RuntimeError(f"Unexpected Hugging Face embedding response: {data}")

        return data

    def _coerce_vector(self, value):
        if not isinstance(value, list) or not value:
            raise RuntimeError("Hugging Face returned an invalid embedding response.")

        if self._is_vector(value):
            return [float(item) for item in value]

        if all(isinstance(item, list) for item in value):
            token_vectors = [self._coerce_vector(item) for item in value]
            vector_length = len(token_vectors[0])
            return [
                sum(vector[index] for vector in token_vectors) / len(token_vectors)
                for index in range(vector_length)
            ]

        raise RuntimeError("Hugging Face returned an unsupported embedding shape.")

    def _is_vector(self, value):
        return (
            isinstance(value, list)
            and len(value) > 0
            and all(isinstance(item, (int, float)) for item in value)
        )

    def _normalize(self, vector: list[float]) -> list[float]:
        if len(vector) != self.dimensions:
            raise RuntimeError(
                f"Embedding dimension mismatch: expected {self.dimensions}, "
                f"got {len(vector)}. Recreate the Pinecone index or update "
                "EMBEDDING_DIMENSIONS."
            )

        magnitude = sum(value * value for value in vector) ** 0.5

        if magnitude == 0:
            return vector

        return [value / magnitude for value in vector]

    def _clean_text(self, text: str) -> str:
        return text.replace("\n", " ")


class VectorDatabase:
    def __init__(self):
        self.embeddings = None
        self.db = None
        self._bm25_stores: dict[str, CorpusBM25Store] = {}
        self._lock = RLock()

    def _resolve_namespace(self, namespace: str | None = None) -> str:
        return resolve_namespace(namespace or get_current_namespace())

    def _namespace_dir(self, namespace: str | None = None) -> Path:
        storage_key = namespace_storage_key(namespace)
        return Path(ingestion_settings.DATA_DIR) / "namespaces" / storage_key

    def _indexed_files_path(self, namespace: str | None = None) -> Path:
        return self._namespace_dir(namespace) / "indexed_files.json"

    def get_sparse_encoder(self, namespace: str | None = None) -> CorpusBM25Store:
        resolved = self._resolve_namespace(namespace)

        if resolved not in self._bm25_stores:
            store = CorpusBM25Store(
                store_dir=self._namespace_dir(resolved) / "bm25_corpus",
            )
            store.load()
            self._bm25_stores[resolved] = store

        return self._bm25_stores[resolved]

    @property
    def sparse_encoder(self) -> CorpusBM25Store:
        return self.get_sparse_encoder()

    def get_embeddings(self):
        if self.embeddings is None:
            with self._lock:
                if self.embeddings is None:
                    if not global_settings.HUGGINGFACEHUB_API_TOKEN:
                        raise RuntimeError(
                            "HUGGINGFACEHUB_API_TOKEN is not configured."
                        )

                    self.embeddings = HuggingFaceRouterEmbeddings(
                        api_key=global_settings.HUGGINGFACEHUB_API_TOKEN,
                        model_name=ingestion_settings.EMBEDDING_MODEL,
                        api_base_url=ingestion_settings.HUGGINGFACE_EMBEDDING_API_URL,
                        dimensions=ingestion_settings.EMBEDDING_DIMENSIONS
                    )
        return self.embeddings

    def get_db(self):
        if self.db is None:
            with self._lock:
                if self.db is None:
                    self.db = PineconeVectorStore(
                        index_name=ingestion_settings.PINECONE_INDEX_NAME,
                        embedding=self.get_embeddings(),
                        pinecone_api_key=global_settings.PINECONE_API_KEY
                    )
        return self.db

    def get_index(self):
        index = getattr(self.get_db(), "_index", None)

        if index is None:
            raise RuntimeError("No underlying Pinecone index found.")

        return index

    def warm_up(self, namespace: str | None = None):
        db = self.get_db()
        index = getattr(db, "_index", None)
        resolved = self._resolve_namespace(namespace)

        if index is None:
            return {
                "namespace": resolved,
                "total_vector_count": 0,
                "has_embeddings": False,
            }

        stats = index.describe_index_stats()
        total_vector_count = self._extract_namespace_vector_count(stats, resolved)

        return {
            "namespace": resolved,
            "total_vector_count": total_vector_count,
            "has_embeddings": total_vector_count > 0,
            "bm25_corpus_ready": self.get_sparse_encoder(resolved).is_ready,
        }

    def _extract_namespace_vector_count(self, stats, namespace: str) -> int:
        if isinstance(stats, dict):
            namespaces = stats.get("namespaces") or {}
            if namespace in namespaces:
                namespace_stats = namespaces[namespace] or {}
                return int(namespace_stats.get("vector_count", 0) or 0)
            if not namespace and "" in namespaces:
                return int((namespaces[""] or {}).get("vector_count", 0) or 0)
            return self._extract_total_vector_count_from_dict(stats)

        namespaces = getattr(stats, "namespaces", None)
        if namespaces and namespace in namespaces:
            namespace_stats = namespaces[namespace]
            if isinstance(namespace_stats, dict):
                return int(namespace_stats.get("vector_count", 0) or 0)
            return int(getattr(namespace_stats, "vector_count", 0) or 0)

        return self._extract_total_vector_count(stats)

    def _extract_total_vector_count(self, stats):
        if isinstance(stats, dict):
            return self._extract_total_vector_count_from_dict(stats)

        to_dict = getattr(stats, "to_dict", None)
        if callable(to_dict):
            return self._extract_total_vector_count_from_dict(to_dict())

        return int(getattr(stats, "total_vector_count", 0) or 0)

    def _extract_total_vector_count_from_dict(self, stats):
        total = stats.get("total_vector_count")

        if total is not None:
            return int(total or 0)

        namespaces = stats.get("namespaces") or {}
        return sum(
            int(namespace_stats.get("vector_count", 0) or 0)
            for namespace_stats in namespaces.values()
        )

    def _load_indexed_files(self, namespace: str | None = None) -> set[str]:
        indexed_files_path = self._indexed_files_path(namespace)
        if not indexed_files_path.exists():
            return set()

        try:
            return set(json.loads(indexed_files_path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            return set()

    def _save_indexed_files(self, files: set[str], namespace: str | None = None):
        indexed_files_path = self._indexed_files_path(namespace)
        indexed_files_path.parent.mkdir(parents=True, exist_ok=True)
        indexed_files_path.write_text(
            json.dumps(sorted(files), indent=2),
            encoding="utf-8",
        )

    def mark_files_indexed(self, source_files: list[str], namespace: str | None = None):
        indexed = self._load_indexed_files(namespace)
        indexed.update(source_file for source_file in source_files if source_file)
        self._save_indexed_files(indexed, namespace)

    def get_existing_files(self, namespace: str | None = None):
        resolved = self._resolve_namespace(namespace)
        indexed = self._load_indexed_files(resolved)

        if indexed:
            logger.info(
                "Found %s indexed files from manifest for namespace %s.",
                len(indexed),
                resolved,
            )
            return indexed

        try:
            index = self.get_index()
            dummy_vector = [0.0] * ingestion_settings.EMBEDDING_DIMENSIONS
            results = index.query(
                vector=dummy_vector,
                top_k=10000,
                include_metadata=True,
                namespace=resolved,
            )
            matches = getattr(results, "matches", None)
            if matches is None and isinstance(results, dict):
                matches = results.get("matches", [])

            existing_files = set()
            for match in (matches or []):
                metadata = getattr(match, "metadata", None)
                if metadata is None and isinstance(match, dict):
                    metadata = match.get("metadata", {})

                source_file = metadata.get("source_file")
                if source_file:
                    existing_files.add(source_file)

            self._save_indexed_files(existing_files, resolved)
            logger.info(
                "Found %s unique files already in Pinecone namespace %s.",
                len(existing_files),
                resolved,
            )
            return existing_files
        except Exception as exc:
            logger.warning(
                "Error fetching existing files from Pinecone namespace %s: %s",
                resolved,
                exc,
            )
            return set()

    def check_file_exists(self, filename: str, namespace: str | None = None) -> bool:
        resolved = self._resolve_namespace(namespace)

        if filename in self._load_indexed_files(resolved):
            return True

        index = self.get_index()
        results = index.query(
            vector=[1.0] + [0.0] * (ingestion_settings.EMBEDDING_DIMENSIONS - 1),
            top_k=1,
            filter={"source_file": filename},
            include_metadata=False,
            namespace=resolved,
        )
        matches = getattr(results, "matches", None)

        if matches is None and isinstance(results, dict):
            matches = results.get("matches", [])

        return len(matches or []) > 0

    def add_documents(self, chunks, batch_size: int = 100, namespace: str | None = None):
        if not chunks:
            return

        resolved = self._resolve_namespace(namespace)
        sparse_encoder = self.get_sparse_encoder(resolved)
        texts = [chunk.page_content for chunk in chunks]
        start_index = len(sparse_encoder._corpus_texts)
        sparse_encoder.append_and_refit(texts)
        sparse_vectors = sparse_encoder._document_sparse_vectors[start_index:]
        index = self.get_index()

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start:start + batch_size]
            batch_texts = texts[start:start + batch_size]
            dense_vectors = self.get_embeddings().embed_documents(batch_texts)
            vectors = []

            for offset, chunk in enumerate(batch_chunks):
                chunk_index = start + offset
                metadata = dict(chunk.metadata or {})
                metadata["text"] = chunk.page_content
                metadata["retrieval_strategy"] = "hybrid_dense_bm25_v2"

                vector = {
                    "id": self._document_id(chunk, chunk_index),
                    "values": dense_vectors[offset],
                    "metadata": metadata
                }

                if sparse_vectors[chunk_index]["indices"]:
                    vector["sparse_values"] = sparse_vectors[chunk_index]

                vectors.append(vector)

            from app.core.retry import retry_call

            retry_call(
                lambda vectors=vectors: index.upsert(vectors=vectors, namespace=resolved),
                operation_name="Pinecone upsert",
            )
            logger.info(
                "Uploaded hybrid batch %s to namespace %s...",
                start // batch_size + 1,
                resolved,
            )

        indexed_sources = {
            (chunk.metadata or {}).get("source_file")
            for chunk in chunks
            if (chunk.metadata or {}).get("source_file")
        }
        self.mark_files_indexed(list(indexed_sources), resolved)

    def hybrid_search(
        self,
        query: str,
        k: int,
        alpha: float = 0.5,
        metadata_filter: dict | None = None,
        namespace: str | None = None,
    ):
        resolved = self._resolve_namespace(namespace)
        sparse_encoder = self.get_sparse_encoder(resolved)
        dense_query = self.get_embeddings().embed_query(query)
        sparse_query = sparse_encoder.encode_query(query)
        alpha = min(max(alpha, 0), 1)
        query_kwargs = {
            "vector": [value * alpha for value in dense_query],
            "top_k": k,
            "include_metadata": True
        }

        if metadata_filter:
            query_kwargs["filter"] = metadata_filter

        if sparse_query["indices"]:
            query_kwargs["sparse_vector"] = {
                "indices": sparse_query["indices"],
                "values": [
                    value * (1 - alpha)
                    for value in sparse_query["values"]
                ]
            }

        results = self.get_index().query(**query_kwargs, namespace=resolved)
        return self._matches_to_documents(results)

    def enhanced_search(
        self,
        query: str,
        history: list[dict] | None = None,
        source_file: str | None = None,
        include_debug: bool = False,
        namespace: str | None = None,
    ) -> list[Document] | tuple[list[Document], dict]:
        resolved = self._resolve_namespace(namespace)
        queries = build_search_queries(query, history=history)
        metadata_filter = {"source_file": source_file} if source_file else None
        candidate_k = max(chat_settings.RERANK_TOP_N, chat_settings.RETRIEVAL_K)

        result_lists = [
            self.hybrid_search(
                search_query,
                k=candidate_k,
                alpha=chat_settings.HYBRID_ALPHA,
                metadata_filter=metadata_filter,
                namespace=resolved,
            )
            for search_query in queries
        ]

        merged = merge_retrieval_results(result_lists)
        filtered = apply_score_threshold(merged)
        diversified = diversify_by_page(filtered, chat_settings.RERANK_TOP_N)
        reranked = rerank_documents(query, diversified, chat_settings.RETRIEVAL_K)
        relevant = filter_by_relative_score(reranked)
        enriched = enrich_context_documents(relevant)
        compressed = compress_context_documents(enriched)

        if include_debug:
            debug = {
                "namespace": resolved,
                "queries": queries,
                "candidate_count": len(merged),
                "selected_count": len(compressed),
                "chunks": [
                    {
                        "source": (doc.metadata or {}).get("source_name"),
                        "page": (doc.metadata or {}).get("page"),
                        "score": (doc.metadata or {}).get("score"),
                        "preview": doc.page_content[:180],
                    }
                    for doc in compressed
                ],
            }
            return compressed, debug

        return compressed

    def _matches_to_documents(self, results):
        matches = getattr(results, "matches", None)

        if matches is None and isinstance(results, dict):
            matches = results.get("matches", [])

        documents = []

        for match in matches or []:
            metadata = getattr(match, "metadata", None)
            score = getattr(match, "score", None)

            if metadata is None and isinstance(match, dict):
                metadata = match.get("metadata", {})
                score = match.get("score")

            metadata = dict(metadata or {})
            page_content = (
                metadata.pop("text", None)
                or metadata.pop("page_content", None)
                or ""
            )

            if score is not None:
                metadata["score"] = float(score)

            documents.append(Document(
                page_content=page_content,
                metadata=metadata
            ))

        return documents

    def _document_id(self, document, fallback_index: int):
        metadata = document.metadata or {}
        raw_id = "|".join([
            str(metadata.get("source_file", "")),
            str(metadata.get("page", "")),
            str(metadata.get("page_chunk_index", fallback_index)),
            document.page_content
        ])
        return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()

    def delete_documents_by_source_files(
        self,
        source_files: list[str],
        namespace: str | None = None,
    ):
        resolved = self._resolve_namespace(namespace)
        unique_source_files = [
            source_file
            for source_file in dict.fromkeys(source_files)
            if source_file
        ]

        if not unique_source_files:
            return []

        index = self.get_index()
        deleted_sources = []

        for source_file in unique_source_files:
            index.delete(filter={"source_file": source_file}, namespace=resolved)
            deleted_sources.append(source_file)

        indexed = self._load_indexed_files(resolved)
        indexed.difference_update(unique_source_files)
        self._save_indexed_files(indexed, resolved)

        return deleted_sources

    def reset_db(self, namespace: str | None = None):
        resolved = self._resolve_namespace(namespace)
        logger.warning("Wiping Pinecone namespace %s and local BM25 manifest.", resolved)
        self.get_index().delete(delete_all=True, namespace=resolved)
        self.get_sparse_encoder(resolved).reset()
        self._save_indexed_files(set(), resolved)
        indexed_files_path = self._indexed_files_path(resolved)
        if indexed_files_path.exists():
            indexed_files_path.unlink(missing_ok=True)


vector_db = VectorDatabase()
