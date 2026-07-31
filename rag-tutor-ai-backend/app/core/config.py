import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def env_value(name, default=""):
    return os.getenv(name, default).strip()


def env_int(name, default):
    value = env_value(name, str(default))
    return int(value) if value else default


def env_float(name, default):
    value = env_value(name, str(default))
    return float(value) if value else default


class GlobalSettings(BaseSettings):
    PROJECT_NAME: str = "Personalized RAG Tutor"
    GOOGLE_API_KEY: str = env_value("GOOGLE_API_KEY")
    HUGGINGFACEHUB_API_TOKEN: str = env_value(
        "HUGGINGFACEHUB_API_TOKEN")
    CORS_ORIGINS: str = env_value(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000"
    )
    PINECONE_API_KEY: str = env_value("PINECONE_API_KEY")
    LANGCHAIN_TRACING_V2: bool = env_value(
        "LANGCHAIN_TRACING_V2", "false"
    ).lower() in {"1", "true", "yes"}
    LANGCHAIN_API_KEY: str = env_value("LANGCHAIN_API_KEY")
    LANGCHAIN_PROJECT: str = env_value("LANGCHAIN_PROJECT", "rag-tutor")

    @property
    def cors_origins(self):
        return [
            origin.strip()
            for origin in self.CORS_ORIGINS.split(",")
            if origin.strip()
        ]


class IngestionSettings(BaseSettings):
    DATA_DIR: str = "data"
    PINECONE_INDEX_NAME: str = env_value("PINECONE_INDEX_NAME")
    EMBEDDING_MODEL: str = env_value(
        "EMBEDDING_MODEL",
        "ibm-granite/granite-embedding-97m-multilingual-r2"
    )
    EMBEDDING_DIMENSIONS: int = env_int("EMBEDDING_DIMENSIONS", 384)
    HUGGINGFACE_EMBEDDING_API_URL: str = env_value(
        "HUGGINGFACE_EMBEDDING_API_URL",
        "https://router.huggingface.co/hf-inference"
    )
    CHUNK_SIZE: int = env_int("CHUNK_SIZE", 1000)
    CHUNK_OVERLAP: int = env_int("CHUNK_OVERLAP", 120)
    SEMANTIC_BREAKPOINT_PERCENTILE: int = env_int("SEMANTIC_BREAKPOINT_PERCENTILE", 70)
    SEMANTIC_PAGE_BATCH_SIZE: int = env_int("SEMANTIC_PAGE_BATCH_SIZE", 10)
    SHORT_PAGE_CHAR_THRESHOLD: int = env_int("SHORT_PAGE_CHAR_THRESHOLD", 600)
    MIN_CHUNK_SIZE: int = env_int("MIN_CHUNK_SIZE", 450)
    OCR_ENABLED: bool = env_value("OCR_ENABLED", "true").lower() in {"1", "true", "yes"}
    PAGE_CONTEXT_MAX_CHARS: int = env_int("PAGE_CONTEXT_MAX_CHARS", 3000)
    FAST_INGEST_MODE: bool = env_value(
        "FAST_INGEST_MODE", "false"
    ).lower() in {"1", "true", "yes"}
    MAX_UPLOAD_FILE_MB: int = env_int("MAX_UPLOAD_FILE_MB", 25)
    MAX_UPLOAD_TOTAL_MB: int = env_int("MAX_UPLOAD_TOTAL_MB", 50)
    MAX_FILES_PER_REQUEST: int = env_int("MAX_FILES_PER_REQUEST", 5)
    ASK_RATE_LIMIT: str = env_value("ASK_RATE_LIMIT", "30/minute")
    UPLOAD_RATE_LIMIT: str = env_value("UPLOAD_RATE_LIMIT", "10/minute")
    PINECONE_DEFAULT_NAMESPACE: str = env_value("PINECONE_DEFAULT_NAMESPACE", "")


class ChatSettings(BaseSettings):
    LLM_MODEL: str = env_value("LLM_MODEL", "gemini-2.0-flash")
    RETRIEVAL_K: int = env_int("RETRIEVAL_K", 0) or env_int("RETRIVAL_K", 6)
    RETRIEVAL_CANDIDATE_K: int = env_int("RETRIEVAL_CANDIDATE_K", 20)
    RETRIEVAL_SCORE_THRESHOLD: float = env_float("RETRIEVAL_SCORE_THRESHOLD", 0.0)
    RETRIEVAL_MIN_RELATIVE_SCORE: float = env_float(
        "RETRIEVAL_MIN_RELATIVE_SCORE", 0.75
    )
    HYBRID_ALPHA: float = env_float("HYBRID_ALPHA", 0.5)
    TEMPERATURE: float = env_float("TEMPERATURE", 0.4)
    MAX_CONTEXT_CHARS: int = env_int("MAX_CONTEXT_CHARS", 12000)
    CHAT_HISTORY_TURNS: int = env_int("CHAT_HISTORY_TURNS", 4)
    ENABLE_QUERY_EXPANSION: bool = env_value(
        "ENABLE_QUERY_EXPANSION", "true"
    ).lower() in {"1", "true", "yes"}
    QUERY_EXPANSION_COUNT: int = env_int("QUERY_EXPANSION_COUNT", 2)
    ENABLE_HYDE: bool = env_value("ENABLE_HYDE", "true").lower() in {"1", "true", "yes"}
    ENABLE_MULTI_QUERY: bool = env_value(
        "ENABLE_MULTI_QUERY", "true"
    ).lower() in {"1", "true", "yes"}
    ENABLE_MMR: bool = env_value("ENABLE_MMR", "true").lower() in {"1", "true", "yes"}
    MMR_LAMBDA: float = env_float("MMR_LAMBDA", 0.7)
    ENABLE_RERANKING: bool = env_value(
        "ENABLE_RERANKING", "true"
    ).lower() in {"1", "true", "yes"}
    RERANKER_BACKEND: str = env_value("RERANKER_BACKEND", "keyword")
    RERANKER_MODEL: str = env_value(
        "RERANKER_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    RERANK_TOP_N: int = env_int("RERANK_TOP_N", 15)
    RERANK_MIN_SCORE: float = env_float("RERANK_MIN_SCORE", 0.0)
    COHERE_API_KEY: str = env_value("COHERE_API_KEY")
    COHERE_RERANK_MODEL: str = env_value("COHERE_RERANK_MODEL", "rerank-english-v3.0")
    ENABLE_CITATION_GROUNDING: bool = env_value(
        "ENABLE_CITATION_GROUNDING", "true"
    ).lower() in {"1", "true", "yes"}
    ENABLE_ANSWER_CACHE: bool = env_value(
        "ENABLE_ANSWER_CACHE", "true"
    ).lower() in {"1", "true", "yes"}
    ANSWER_CACHE_TTL_SECONDS: int = env_int("ANSWER_CACHE_TTL_SECONDS", 300)


class S3Settings(BaseSettings):
    AWS_ACCESS_KEY_ID: str = env_value("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: str = env_value("AWS_SECRET_ACCESS_KEY")
    AWS_SESSION_TOKEN: str = env_value("AWS_SESSION_TOKEN")
    AWS_REGION: str = env_value("AWS_REGION", "us-east-1")
    AWS_S3_BUCKET: str = env_value("AWS_S3_BUCKET")
    AWS_S3_PREFIX: str = env_value("AWS_S3_PREFIX", "materials")


class RedisSettings(BaseSettings):
    REDIS_URL: str = env_value("REDIS_URL", "redis://localhost:6379/0")
    REDIS_SOCKET_CONNECT_TIMEOUT: int = env_int(
        "REDIS_SOCKET_CONNECT_TIMEOUT", 5)
    REDIS_SOCKET_TIMEOUT: int = env_int("REDIS_SOCKET_TIMEOUT", 5)
    REDIS_HEALTH_CHECK_INTERVAL: int = env_int(
        "REDIS_HEALTH_CHECK_INTERVAL", 30)


class CelerySettings(BaseSettings):
    CELERY_BROKER_URL: str = env_value(
        "CELERY_BROKER_URL", env_value("REDIS_URL", "redis://localhost:6379/0"))
    CELERY_RESULT_BACKEND: str = env_value(
        "CELERY_RESULT_BACKEND", env_value("REDIS_URL", "redis://localhost:6379/0"))


global_settings = GlobalSettings()
ingestion_settings = IngestionSettings()
chat_settings = ChatSettings()
s3_settings = S3Settings()
redis_settings = RedisSettings()
celery_settings = CelerySettings()
