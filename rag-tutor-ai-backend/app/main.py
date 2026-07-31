import logging
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.deps import bind_request_namespace
from app.api.v1.router import api_v1_router
from app.core.config import global_settings
from app.core.celery_app import celery_app
from app.core.namespace import get_current_namespace
from app.core.rate_limit import limiter
from app.db.redis_client import ping_redis, close_redis
from app.db.database import vector_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

if global_settings.LANGCHAIN_TRACING_V2 and global_settings.LANGCHAIN_API_KEY:
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_API_KEY", global_settings.LANGCHAIN_API_KEY)
    os.environ.setdefault("LANGCHAIN_PROJECT", global_settings.LANGCHAIN_PROJECT)


def celery_workers_available() -> bool:
    try:
        ping = celery_app.control.inspect(timeout=2.0).ping()
        return bool(ping)
    except Exception:
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await close_redis()


app = FastAPI(title=global_settings.PROJECT_NAME, lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=global_settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_v1_router, prefix="/api/v1")


@app.middleware("http")
async def namespace_middleware(request: Request, call_next):
    bind_request_namespace(request)
    return await call_next(request)


@app.get("/")
def read_root():
    return {"status": "Tutor is Online"}


@app.get("/health")
async def health_check():
    redis_ok = await ping_redis()
    pinecone_ok = False
    s3_ok = False
    celery_ok = celery_workers_available()
    alerts = []
    details = {}

    try:
        stats = vector_db.warm_up()
        pinecone_ok = True
        details["pinecone_vectors"] = stats.get("total_vector_count", 0)
    except Exception as exc:
        details["pinecone_error"] = str(exc)
        alerts.append("pinecone_unavailable")

    try:
        from app.services.s3_storage import s3_storage_service
        s3_storage_service.list_pdfs()
        s3_ok = True
    except Exception as exc:
        details["s3_error"] = str(exc)
        alerts.append("s3_unavailable")

    if not celery_ok:
        alerts.append("celery_worker_unavailable")

    if not redis_ok:
        raise HTTPException(status_code=503, detail="Redis is not available")

    status = "ok" if not alerts else "degraded"

    return {
        "status": status,
        "namespace": get_current_namespace(),
        "redis": redis_ok,
        "pinecone": pinecone_ok,
        "s3": s3_ok,
        "celery": celery_ok,
        "bm25_corpus_ready": vector_db.sparse_encoder.is_ready,
        "alerts": alerts,
        **details,
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    is_dev = os.getenv("ENVIRONMENT", "development") == "development"
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=is_dev)
