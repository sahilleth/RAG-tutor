import logging
from io import BytesIO
from typing import List

import fitz
from celery.result import AsyncResult
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.core.celery_app import celery_app
from app.core.config import ingestion_settings
from app.core.rate_limit import limiter
from app.db.database import vector_db
from app.services.ingest import ingest_service
from app.services.s3_storage import s3_storage_service
from app.core.namespace import get_current_namespace
from app.tasks.ingestion_tasks import run_ingestion_task

logger = logging.getLogger(__name__)
router = APIRouter()


def warm_vector_database():
    stats = vector_db.warm_up()
    logger.info("Vector database warm-up complete")
    return stats


def compress_and_upload_pdf(file_data: bytes, filename: str):
    doc = fitz.open(stream=file_data, filetype="pdf")

    for page in doc:
        page.clean_contents()

    compressed_buffer = BytesIO()
    doc.save(compressed_buffer, deflate=True, garbage=4, clean=True)
    compressed_pdf = compressed_buffer.getvalue()
    doc.close()

    uploaded = s3_storage_service.upload_pdf(
        BytesIO(compressed_pdf),
        filename or "material.pdf",
    )
    return uploaded


def verify_pdf(file_data: bytes) -> bool:
    try:
        doc = fitz.open(stream=file_data, filetype="pdf")

        if doc.page_count == 0:
            doc.close()
            return False

        has_content = False
        for page_num in range(min(doc.page_count, 10)):
            text = doc[page_num].get_text().strip()
            if text:
                has_content = True
                break

        doc.close()
        return has_content
    except Exception as exc:
        logger.warning("PDF verification failed: %s", exc)
        return False


async def clear_all_materials():
    pdfs = s3_storage_service.list_pdfs()
    source_files = [pdf.key for pdf in pdfs]

    if source_files:
        vector_db.delete_documents_by_source_files(source_files)
        s3_storage_service.delete_pdfs(source_files)


@router.post("/upload-multiple-pdf", status_code=201)
@limiter.limit(lambda: ingestion_settings.UPLOAD_RATE_LIMIT)
async def upload_multiple_pdfs(
    request: Request,
    files: List[UploadFile] = File(None),
    replace_library: bool = Query(False),
):
    if not files:
        raise HTTPException(
            status_code=400,
            detail="No files provided. Send files in 'files' field.",
        )

    if len(files) > ingestion_settings.MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {ingestion_settings.MAX_FILES_PER_REQUEST} files allowed.",
        )

    if replace_library:
        await run_in_threadpool(clear_all_materials)

    uploaded_pdf = []
    failed_files = []
    total_bytes = 0
    max_file_bytes = ingestion_settings.MAX_UPLOAD_FILE_MB * 1024 * 1024
    max_total_bytes = ingestion_settings.MAX_UPLOAD_TOTAL_MB * 1024 * 1024

    for file in files:
        filename = file.filename or "material.pdf"

        try:
            if not filename.lower().endswith(".pdf"):
                failed_files.append({
                    "filename": filename,
                    "error": "Only PDF files are supported.",
                })
                continue

            file_data = await file.read()
            total_bytes += len(file_data)

            if len(file_data) > max_file_bytes:
                failed_files.append({
                    "filename": filename,
                    "error": (
                        f"File exceeds {ingestion_settings.MAX_UPLOAD_FILE_MB}MB limit."
                    ),
                })
                continue

            if total_bytes > max_total_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Total upload exceeds "
                        f"{ingestion_settings.MAX_UPLOAD_TOTAL_MB}MB limit."
                    ),
                )

            is_valid = await run_in_threadpool(verify_pdf, file_data)
            if not is_valid:
                failed_files.append({
                    "filename": filename,
                    "error": "This PDF cannot be scanned or has no readable text.",
                })
                continue

            uploaded = await run_in_threadpool(
                compress_and_upload_pdf,
                file_data,
                filename,
            )
            uploaded_pdf.append({
                "filename": uploaded.filename,
                "s3_key": uploaded.key,
                "s3_uri": uploaded.s3_uri,
                "size": uploaded.size,
            })
        except HTTPException:
            raise
        except Exception as exc:
            failed_files.append({
                "filename": filename,
                "error": str(exc),
            })
        finally:
            await file.close()

    if not uploaded_pdf and failed_files:
        raise HTTPException(status_code=400, detail={
            "message": "No PDFs were uploaded.",
            "failed_files": failed_files,
        })

    status_code = 207 if failed_files else 201
    status = "Partial Success" if failed_files else "Success"

    return JSONResponse(
        status_code=status_code,
        content={
            "status": status,
            "message": f"Uploaded {len(uploaded_pdf)} PDF file(s) to S3.",
            "files_uploaded": uploaded_pdf,
            "files_failed": failed_files,
            "uploaded_count": len(uploaded_pdf),
            "failed_count": len(failed_files),
            "replace_library": replace_library,
        },
    )


@router.get("/s3-pdfs")
async def list_s3_pdfs():
    try:
        pdfs = await run_in_threadpool(s3_storage_service.list_pdfs)
        return {
            "status": "Success",
            "count": len(pdfs),
            "files": [
                {
                    "filename": pdf.filename,
                    "s3_key": pdf.key,
                }
                for pdf in pdfs
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"S3 list failed: {exc}") from exc


@router.post("/warmup")
async def warmup_vector_db():
    try:
        stats = await run_in_threadpool(warm_vector_database)
        return {
            "status": "Success",
            "message": "Vector database is ready",
            **stats,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Vector database warm-up failed: {exc}",
        ) from exc


@router.delete("/materials")
async def delete_materials():
    try:
        pdfs = await run_in_threadpool(s3_storage_service.list_pdfs)
        source_files = [pdf.key for pdf in pdfs]

        deleted_vector_sources = await run_in_threadpool(
            vector_db.delete_documents_by_source_files,
            source_files,
        )
        s3_result = await run_in_threadpool(
            s3_storage_service.delete_pdfs,
            source_files,
        )

        failed_files = s3_result["errors"]
        status_code = 207 if failed_files else 200
        status = "Partial Success" if failed_files else "Success"

        return JSONResponse(
            status_code=status_code,
            content={
                "status": status,
                "message": (
                    f"Deleted {len(s3_result['deleted'])} PDF file(s) from S3 "
                    "and cleared matching Pinecone vectors."
                ),
                "files_deleted": [
                    {
                        "filename": pdf.filename,
                        "s3_key": pdf.key,
                    }
                    for pdf in pdfs
                    if pdf.key in s3_result["deleted"]
                ],
                "files_failed": failed_files,
                "deleted_count": len(s3_result["deleted"]),
                "failed_count": len(failed_files),
                "vector_sources_deleted": deleted_vector_sources,
                "vector_sources_deleted_count": len(deleted_vector_sources),
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Delete failed: {exc}") from exc


@router.post("/run-ingestion")
async def run_ingestion(reset_db: bool = Query(False)):
    namespace = get_current_namespace()
    task = run_ingestion_task.delay(reset_db, namespace)

    return {
        "status": "queued",
        "task_id": task.id,
        "namespace": namespace,
        "message": "Ingestion task queued.",
    }


@router.get("/ingestion-tasks/{task_id}")
async def get_ingestion_task_status(task_id: str):
    task = AsyncResult(task_id, app=celery_app)

    response = {
        "task_id": task_id,
        "state": task.state,
    }

    if task.state == "SUCCESS":
        response["result"] = task.result
    elif task.state == "FAILURE":
        response["error"] = str(task.info)
    elif task.info:
        response["meta"] = task.info

    return response
