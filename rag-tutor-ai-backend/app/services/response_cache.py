import hashlib
import json
import logging

import redis

from app.core.config import chat_settings, redis_settings

logger = logging.getLogger(__name__)

_sync_redis = redis.from_url(
    redis_settings.REDIS_URL,
    encoding="utf-8",
    decode_responses=True,
    socket_connect_timeout=redis_settings.REDIS_SOCKET_CONNECT_TIMEOUT,
    socket_timeout=redis_settings.REDIS_SOCKET_TIMEOUT,
)


def _cache_key(
    message: str,
    source_file: str | None,
    history: list[dict],
    namespace: str | None = None,
) -> str:
    payload = {
        "message": message.strip().lower(),
        "source_file": source_file or "",
        "namespace": namespace or "",
        "history": history[-(chat_settings.CHAT_HISTORY_TURNS * 2) :],
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return f"rag-tutor:answer:{digest}"


def get_cached_answer(
    message: str,
    source_file: str | None,
    history: list[dict],
    namespace: str | None = None,
) -> dict | None:
    if not chat_settings.ENABLE_ANSWER_CACHE:
        return None

    try:
        raw = _sync_redis.get(
            _cache_key(message, source_file, history, namespace)
        )
        if raw:
            return json.loads(raw)
    except Exception as exc:
        logger.warning("Answer cache read failed: %s", exc)

    return None


def set_cached_answer(
    message: str,
    source_file: str | None,
    history: list[dict],
    payload: dict,
    namespace: str | None = None,
) -> None:
    if not chat_settings.ENABLE_ANSWER_CACHE:
        return

    try:
        _sync_redis.setex(
            _cache_key(message, source_file, history, namespace),
            chat_settings.ANSWER_CACHE_TTL_SECONDS,
            json.dumps(payload),
        )
    except Exception as exc:
        logger.warning("Answer cache write failed: %s", exc)
