from app.core.config import chat_settings
from app.core.engine import get_rag_chat
from app.db.database import vector_db
from app.rag.citation_grounding import apply_citation_grounding
from app.rag.retrieval import extract_source_citations, format_source_citation
from app.schemas.chat import (
    ChatRequest,
    CitationValidationResult,
    RetrievalDebug,
    RetrievalDebugChunk,
    SourceCitation,
)
from app.services.response_cache import get_cached_answer, set_cached_answer


def _display_score(metadata: dict) -> float | None:
    rerank_score = metadata.get("rerank_score")
    retrieval_score = metadata.get("retrieval_score", metadata.get("score"))

    if rerank_score is not None and float(rerank_score) >= chat_settings.RERANK_MIN_SCORE:
        return float(rerank_score)

    if retrieval_score is not None:
        return float(retrieval_score)

    return None


def _friendly_llm_error(exc: Exception) -> str:
    message = str(exc)
    lowered = message.lower()

    if "429" in message or "quota" in lowered or "rate limit" in lowered:
        return (
            "The tutor hit the Gemini API free-tier limit (about 20 requests/day "
            "for this model). Wait a few minutes and try again, or disable "
            "ENABLE_HYDE and ENABLE_QUERY_EXPANSION in .env to use fewer API calls."
        )

    return message


class TutorService:
    def ask_question(self, request: ChatRequest):
        history = [
            {"role": item.role, "content": item.content}
            for item in request.history
        ]

        cached = get_cached_answer(
            request.message,
            request.source_file,
            history,
            request.namespace,
        )
        if cached:
            return cached

        debug_payload = None
        preloaded_context = None

        if request.debug:
            preloaded_context, debug_payload = vector_db.enhanced_search(
                query=request.message,
                history=history,
                source_file=request.source_file,
                include_debug=True,
                namespace=request.namespace,
            )

        rag_chain = get_rag_chat(
            history=history,
            source_file=request.source_file,
            preloaded_context=preloaded_context,
            namespace=request.namespace,
        )

        try:
            response = rag_chain.invoke({"input": request.message})
        except Exception as exc:
            raise RuntimeError(_friendly_llm_error(exc)) from exc

        context_documents = response.get("context", [])
        answer = response["answer"]

        citation_validation = None
        if chat_settings.ENABLE_CITATION_GROUNDING:
            answer, validation = apply_citation_grounding(answer, context_documents)
            citation_validation = CitationValidationResult(
                grounded=validation.grounded,
                cited_pages=validation.cited_pages,
                valid_pages=validation.valid_pages,
                invalid_pages=validation.invalid_pages,
                available_pages=validation.available_pages,
            )

        citations = []
        for document in context_documents:
            metadata = getattr(document, "metadata", {}) or {}
            citations.append(
                SourceCitation(
                    label=format_source_citation(metadata),
                    source_file=metadata.get("source_file"),
                    page=metadata.get("page"),
                    score=_display_score(metadata),
                    preview=document.page_content[:220],
                )
            )

        debug = None
        if debug_payload:
            debug = RetrievalDebug(
                queries=debug_payload.get("queries", []),
                candidate_count=debug_payload.get("candidate_count", 0),
                selected_count=debug_payload.get("selected_count", 0),
                chunks=[
                    RetrievalDebugChunk(**chunk)
                    for chunk in debug_payload.get("chunks", [])
                ],
            )

        result = {
            "answer": answer,
            "sources": extract_source_citations(context_documents),
            "citations": citations,
            "debug": debug,
            "citation_validation": citation_validation,
        }
        set_cached_answer(
            request.message,
            request.source_file,
            history,
            {
                "answer": result["answer"],
                "sources": result["sources"],
                "citations": [citation.model_dump() for citation in citations],
                "debug": debug.model_dump() if debug else None,
                "citation_validation": (
                    citation_validation.model_dump()
                    if citation_validation
                    else None
                ),
            },
            request.namespace,
        )
        return result


tutor_service = TutorService()
