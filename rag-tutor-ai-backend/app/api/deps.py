from fastapi import Request

from app.core.namespace import resolve_namespace, set_current_namespace


def bind_request_namespace(request: Request) -> str:
    header_value = request.headers.get("x-rag-namespace")
    query_value = request.query_params.get("namespace")
    return set_current_namespace(header_value or query_value)
