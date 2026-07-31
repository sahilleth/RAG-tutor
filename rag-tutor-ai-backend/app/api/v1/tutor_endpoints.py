import json
import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.core.config import chat_settings, ingestion_settings
from app.core.rate_limit import limiter
from app.db.database import vector_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.tutor_service import tutor_service

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/ask", response_model=ChatResponse)
@limiter.limit(lambda: ingestion_settings.ASK_RATE_LIMIT)
async def ask_tutor(request: Request, body: ChatRequest):
    try:
        result = await run_in_threadpool(tutor_service.ask_question, body)
        return ChatResponse(**result)
    except Exception as exc:
        logger.exception("Tutor request failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/ask/stream")
@limiter.limit(lambda: ingestion_settings.ASK_RATE_LIMIT)
async def ask_tutor_stream(request: Request, body: ChatRequest):
    try:
        result = await run_in_threadpool(tutor_service.ask_question, body)

        def event_stream():
            answer = result.get("answer", "")
            chunk_size = 48
            for index in range(0, len(answer), chunk_size):
                payload = {"type": "token", "content": answer[index:index + chunk_size]}
                yield f"data: {json.dumps(payload)}\n\n"

            final_payload = {
                "type": "done",
                "answer": answer,
                "sources": result.get("sources", []),
                "citations": [
                    citation.model_dump() if hasattr(citation, "model_dump") else citation
                    for citation in result.get("citations", [])
                ],
                "citation_validation": (
                    result.get("citation_validation").model_dump()
                    if result.get("citation_validation")
                    and hasattr(result.get("citation_validation"), "model_dump")
                    else result.get("citation_validation")
                ),
            }
            yield f"data: {json.dumps(final_payload)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")
    except Exception as exc:
        logger.exception("Streaming tutor request failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/retrieve-debug")
async def retrieve_debug(body: ChatRequest):
    try:
        history = [
            {"role": item.role, "content": item.content}
            for item in body.history
        ]

        def run_search():
            return vector_db.enhanced_search(
                query=body.message,
                history=history,
                source_file=body.source_file,
                include_debug=True,
            )

        documents, debug_payload = await run_in_threadpool(run_search)
        from app.rag.retrieval import format_source_citation

        return {
            "queries": debug_payload.get("queries", []),
            "chunks": debug_payload.get("chunks", []),
            "citations": [
                {
                    "label": format_source_citation(doc.metadata or {}),
                    "page": (doc.metadata or {}).get("page"),
                    "score": (doc.metadata or {}).get("score"),
                    "preview": doc.page_content[:220],
                }
                for doc in documents
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
