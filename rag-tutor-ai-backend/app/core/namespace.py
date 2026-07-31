import re
from contextvars import ContextVar

from app.core.config import ingestion_settings

_NAMESPACE_HEADER = "X-RAG-Namespace"
_NAMESPACE_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

_current_namespace: ContextVar[str] = ContextVar(
    "current_namespace",
    default=ingestion_settings.PINECONE_DEFAULT_NAMESPACE,
)


def resolve_namespace(value: str | None) -> str:
    if value is None:
        candidate = ingestion_settings.PINECONE_DEFAULT_NAMESPACE
    else:
        candidate = value.strip()

    if not candidate:
        return ""

    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "-", candidate).strip("-_")
    if not sanitized or not _NAMESPACE_PATTERN.match(sanitized):
        return ingestion_settings.PINECONE_DEFAULT_NAMESPACE

    return sanitized


def namespace_storage_key(namespace: str | None = None) -> str:
    resolved = resolve_namespace(namespace)
    return resolved or "default"


def get_current_namespace() -> str:
    return _current_namespace.get()


def set_current_namespace(value: str | None) -> str:
    resolved = resolve_namespace(value)
    _current_namespace.set(resolved)
    return resolved


def namespace_header_name() -> str:
    return _NAMESPACE_HEADER
