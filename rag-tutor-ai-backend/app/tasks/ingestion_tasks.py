import asyncio
import logging

from app.core.celery_app import celery_app
from app.core.namespace import set_current_namespace
from app.services.ingest import ingest_service

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="ingestion.run_ingestion")
def run_ingestion_task(self, reset_db: bool = False, namespace: str | None = None):
    set_current_namespace(namespace)
    def progress_callback(**meta):
        self.update_state(state="STARTED", meta=meta)

    self.update_state(
        state="STARTED",
        meta={"stage": "starting", "message": "Ingestion task started."},
    )

    try:
        files, page_count = asyncio.run(
            ingest_service.run_ingestion(
                reset_db=reset_db,
                progress_callback=progress_callback,
            )
        )
    except Exception as exc:
        logger.exception("Ingestion task failed")
        raise

    return {
        "status": "Success",
        "files_processed": files,
        "total_pages_extracted": page_count,
    }
