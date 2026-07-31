import asyncio
import logging
import re
from concurrent.futures import ThreadPoolExecutor

import fitz
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker

from app.core.config import ingestion_settings
from app.db.database import vector_db
from app.rag.text_processing import clean_pdf_text, extract_page_text
from app.services.s3_storage import s3_storage_service

logger = logging.getLogger(__name__)


class IngestService:
    PREVIEW_CHUNK_COUNT = 10

    @property
    def semantic_breakpoint_percentile(self) -> int:
        return ingestion_settings.SEMANTIC_BREAKPOINT_PERCENTILE

    @property
    def semantic_page_batch_size(self) -> int:
        return ingestion_settings.SEMANTIC_PAGE_BATCH_SIZE

    @property
    def short_page_char_threshold(self) -> int:
        return ingestion_settings.SHORT_PAGE_CHAR_THRESHOLD

    def clean_text(self, text: str) -> str:
        return clean_pdf_text(text)

    def overlap_split_page(self, page_document: Document) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=ingestion_settings.CHUNK_SIZE,
            chunk_overlap=ingestion_settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents([page_document])

        for chunk in chunks:
            chunk.metadata = dict(chunk.metadata or {})
            chunk.metadata["chunking_strategy"] = "recursive_overlap"

        return chunks

    def semantic_chunk_pages(self, page_documents):
        logger.info("Starting semantic chunking for %s pages...", len(page_documents))
        splitter = SemanticChunker(
            embeddings=vector_db.get_embeddings(),
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=self.semantic_breakpoint_percentile,
            min_chunk_size=ingestion_settings.MIN_CHUNK_SIZE,
        )
        chunks = []

        for start in range(0, len(page_documents), self.semantic_page_batch_size):
            page_batch = page_documents[start:start + self.semantic_page_batch_size]
            page_chunks_by_key = {}

            for page_document in page_batch:
                page_key = self.page_chunk_key(page_document.metadata)
                content_length = len(page_document.page_content)

                if content_length < self.short_page_char_threshold:
                    page_chunks_by_key[page_key] = [self.short_page_chunk(page_document)]
                elif content_length < ingestion_settings.CHUNK_SIZE:
                    page_chunks_by_key[page_key] = self.overlap_split_page(page_document)
                else:
                    page_chunks_by_key[page_key] = None

            semantic_page_documents = [
                page_document
                for page_document in page_batch
                if page_chunks_by_key.get(self.page_chunk_key(page_document.metadata)) is None
            ]

            if semantic_page_documents:
                page_chunks = splitter.split_documents(semantic_page_documents)

                for chunk in page_chunks:
                    chunk.metadata = dict(chunk.metadata or {})
                    chunk.metadata["chunking_strategy"] = "langchain_page_semantic"
                    page_key = self.page_chunk_key(chunk.metadata)
                    if page_chunks_by_key.get(page_key) is None:
                        page_chunks_by_key[page_key] = []
                    page_chunks_by_key[page_key].append(chunk)

            for page_document in page_batch:
                page_key = self.page_chunk_key(page_document.metadata)
                page_chunks = page_chunks_by_key.get(page_key, [])
                page_chunk_count = len(page_chunks)
                page_context = page_document.page_content[
                    : ingestion_settings.PAGE_CONTEXT_MAX_CHARS
                ]

                for index, chunk in enumerate(page_chunks):
                    chunk.metadata = dict(chunk.metadata or {})
                    chunk.metadata.update({
                        "page_chunk_index": index,
                        "page_chunk_count": page_chunk_count,
                        "page_context": page_context,
                        "parent_chunk_index": 0,
                    })

                chunks.extend(page_chunks)

        logger.info(
            "Generated %s chunks from %s pages.",
            len(chunks),
            len(page_documents),
        )
        return chunks

    def short_page_chunk(self, page_document):
        metadata = dict(page_document.metadata or {})
        metadata["chunking_strategy"] = "short_page_skip"
        metadata["page_context"] = page_document.page_content[
            : ingestion_settings.PAGE_CONTEXT_MAX_CHARS
        ]

        return Document(
            page_content=page_document.page_content,
            metadata=metadata
        )

    def page_chunk_key(self, metadata):
        return (
            metadata.get("source_file"),
            metadata.get("source_name"),
            metadata.get("page")
        )

    def print_top_chunks(self, chunks):
        if not chunks:
            logger.info("No semantic chunks generated.")
            return

        logger.info(
            "Top %s chunks:",
            min(self.PREVIEW_CHUNK_COUNT, len(chunks)),
        )

        for index, chunk in enumerate(chunks[: self.PREVIEW_CHUNK_COUNT], start=1):
            metadata = chunk.metadata or {}
            source_name = (
                metadata.get("source_name")
                or metadata.get("source_file")
                or "unknown"
            )
            page = metadata.get("page")
            page_label = page + 1 if isinstance(page, int) else page
            preview = self.clean_text(chunk.page_content)

            if len(preview) > 500:
                preview = f"{preview[:500]}..."

            logger.info(
                "%s. source=%s page=%s chunk=%s/%s chars=%s strategy=%s",
                index,
                source_name,
                page_label,
                metadata.get("page_chunk_index", 0) + 1,
                metadata.get("page_chunk_count", 1),
                len(chunk.page_content),
                metadata.get("chunking_strategy"),
            )
            logger.debug(preview)

    async def run_ingestion(
        self,
        reset_db: bool = False,
        progress_callback=None,
    ):
        if reset_db:
            vector_db.reset_db()

        all_pages = []
        processed_files = []
        logger.info("Starting ingestion process...")

        pdf_objects = s3_storage_service.list_pdfs()
        logger.info(
            "Found %s PDFs in S3: %s",
            len(pdf_objects),
            [pdf.filename for pdf in pdf_objects],
        )

        existing_files = vector_db.get_existing_files()
        pdfs_to_process = [pdf for pdf in pdf_objects if pdf.key not in existing_files]
        logger.info("Need to process %s new PDFs.", len(pdfs_to_process))

        if progress_callback:
            progress_callback(
                stage="queued",
                total_files=len(pdfs_to_process),
                processed_files=0,
                message=f"Queued {len(pdfs_to_process)} PDF(s) for ingestion.",
            )

        def process_single_pdf(pdf):
            logger.info("Processing PDF: %s", pdf.key)

            try:
                pdf_bytes = s3_storage_service.download_pdf_bytes(pdf.key)
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                pages = []

                for page_num, page in enumerate(doc):
                    cleaned_text, extraction_meta = extract_page_text(
                        page,
                        ocr_enabled=ingestion_settings.OCR_ENABLED,
                    )

                    if len(cleaned_text) > 0:
                        pages.append(Document(
                            page_content=cleaned_text,
                            metadata={
                                "source_file": pdf.key,
                                "source_name": pdf.filename,
                                "page": page_num,
                                "ocr_applied": extraction_meta.get("ocr_applied", False),
                            }
                        ))

                doc.close()
                return pdf.filename, pdf.key, pages
            except Exception as exc:
                logger.exception("Error processing %s: %s", pdf.filename, exc)
                return pdf.filename, pdf.key, []

        if pdfs_to_process:
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=5) as executor:
                tasks = [
                    loop.run_in_executor(executor, process_single_pdf, pdf)
                    for pdf in pdfs_to_process
                ]
                results = await asyncio.gather(*tasks)

            for index, (filename, source_key, pages) in enumerate(results, start=1):
                if pages:
                    all_pages.extend(pages)
                    processed_files.append(filename)

                if progress_callback:
                    progress_callback(
                        stage="extracting",
                        total_files=len(pdfs_to_process),
                        processed_files=index,
                        current_file=filename,
                        current_source=source_key,
                        pages_extracted=len(pages),
                        message=(
                            f"Extracted {len(pages)} page(s) from {filename} "
                            f"({index}/{len(pdfs_to_process)})."
                        ),
                    )

                logger.info("Processed PDF: %s", filename)

        if all_pages:
            logger.info("Total pages to be chunked: %s", len(all_pages))

            if progress_callback:
                progress_callback(
                    stage="chunking",
                    total_pages=len(all_pages),
                    message=f"Chunking {len(all_pages)} page(s)...",
                )

            chunks = self.chunk_pages(all_pages)
            self.print_top_chunks(chunks)

            batch_size = 100
            logger.info(
                "Uploading %s chunks in batches of %s...",
                len(chunks),
                batch_size,
            )

            if progress_callback:
                progress_callback(
                    stage="embedding",
                    total_chunks=len(chunks),
                    message=f"Embedding {len(chunks)} chunk(s)...",
                )

            vector_db.add_documents(chunks, batch_size=batch_size)

            if progress_callback:
                progress_callback(
                    stage="completed",
                    files_processed=processed_files,
                    total_pages=len(all_pages),
                    total_chunks=len(chunks),
                    message="Ingestion completed.",
                )

        return processed_files, len(all_pages)

    def chunk_pages(self, page_documents: list[Document]) -> list[Document]:
        if ingestion_settings.FAST_INGEST_MODE:
            logger.info("Fast ingest mode enabled — using fixed-size chunks.")
            chunks: list[Document] = []

            for page_document in page_documents:
                page_chunks = self.overlap_split_page(page_document)
                page_context = page_document.page_content[
                    : ingestion_settings.PAGE_CONTEXT_MAX_CHARS
                ]

                for index, chunk in enumerate(page_chunks):
                    chunk.metadata = dict(chunk.metadata or {})
                    chunk.metadata.update({
                        "page_chunk_index": index,
                        "page_chunk_count": len(page_chunks),
                        "page_context": page_context,
                        "parent_chunk_index": 0,
                    })

                chunks.extend(page_chunks)

            logger.info(
                "Generated %s fast chunks from %s pages.",
                len(chunks),
                len(page_documents),
            )
            return chunks

        return self.semantic_chunk_pages(page_documents)


ingest_service = IngestService()
