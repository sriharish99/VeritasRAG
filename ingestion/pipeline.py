"""Coordinate parsing, section-aware chunking, embedding, and index updates.

The API caller owns job status, registry updates, and corpus-version invalidation.
Source text remains unredacted locally; cloud-bound screening is handled separately.
Vector and keyword writes are ordered but are not a cross-store transaction.
"""
import hashlib
import time
import uuid as _uuid
from pathlib import Path
from typing import List

from config.settings import get_settings
from ingestion.bm25_index import BM25Index
from ingestion.chunker import chunk_document
from ingestion.embedder import embed_batch
from ingestion.normalizer import remove_repeated_headers_footers
from ingestion.parsers.pymupdf_parser import PyMuPDFParser
from ingestion.parsers.unstructured_parser import UnstructuredParser
from ingestion.schemas import IngestionResult, ParsedPage
from ingestion.vector_store import VectorStore
from observability.structured_logger import get_logger

logger = get_logger(__name__)


def _compute_doc_id(file_path: str) -> str:
    """Derive a stable document UUID from the first 128 bits of the file's SHA-256 digest."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha.update(block)
    return str(_uuid.UUID(sha.hexdigest()[:32]))


def ingest_document(
    file_path: str,
    doc_name: str,
    vector_store: VectorStore,
    bm25_index: BM25Index,
) -> IngestionResult:
    """Ingest one file, replacing older content stored under the same document name.

    Store vectors before removing obsolete chunk IDs, then rebuild and save BM25.
    Failures propagate to the caller; earlier storage operations are not rolled back.
    Return a zero-chunk result when no usable content is extracted.
    """
    start_ms = time.monotonic() * 1000
    settings = get_settings()

    doc_id = _compute_doc_id(file_path)
    logger.info(
        "ingestion_started",
        extra={"doc_id": doc_id, "doc_name": doc_name, "file": Path(file_path).name},
    )

    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        parser = PyMuPDFParser()
        parser_type, source_type = "pymupdf", "pdf"
    elif suffix in (".html", ".htm"):
        parser = UnstructuredParser()
        parser_type, source_type = "unstructured", "html"
    else:
        parser = UnstructuredParser()
        parser_type, source_type = "unstructured", "text"

    raw_pages: List[ParsedPage] = parser.parse(file_path)

    if not raw_pages:
        logger.warning("ingestion_empty_document", extra={"doc_name": doc_name})
        return IngestionResult(
            doc_id=doc_id,
            doc_name=doc_name,
            chunks_created=0,
            ingestion_time_ms=int(time.monotonic() * 1000 - start_ms),
        )

    logger.info("ingestion_parsed", extra={"doc_name": doc_name, "pages": len(raw_pages)})

    pages: List[ParsedPage] = [
        ParsedPage(text=p.text, page_no=p.page_no, doc_id=doc_id) for p in raw_pages
    ]

    # Preserve Markdown structure until section spans have been identified.
    cleaned_texts: List[str] = remove_repeated_headers_footers(
        [page.text for page in pages]
    )
    cleaned_pages: List[ParsedPage] = [
        ParsedPage(text=t, page_no=page.page_no, doc_id=doc_id)
        for page, t in zip(pages, cleaned_texts)
    ]

    chunks = chunk_document(
        pages=cleaned_pages,
        doc_name=doc_name,
        parser_type=parser_type,
        source_type=source_type,
    )

    if not chunks:
        logger.warning("ingestion_no_chunks", extra={"doc_name": doc_name})
        return IngestionResult(
            doc_id=doc_id,
            doc_name=doc_name,
            chunks_created=0,
            ingestion_time_ms=int(time.monotonic() * 1000 - start_ms),
        )

    logger.info("ingestion_embedding_start", extra={"doc_name": doc_name, "chunks": len(chunks)})
    embeddings = embed_batch([chunk.text for chunk in chunks])
    for chunk, embedding in zip(chunks, embeddings):
        chunk.embedding = embedding

    # Write replacement vectors before removing older content.
    vector_store.store_chunks(chunks)

    vector_store.delete_doc_chunks(
        doc_name, preserve_chunk_ids=[chunk.chunk_id for chunk in chunks]
    )

    bm25_index.update(chunks)
    bm25_index.save(Path(settings.bm25_index_path))

    elapsed_ms = int(time.monotonic() * 1000 - start_ms)
    logger.info(
        "ingestion_complete",
        extra={
            "doc_id": doc_id,
            "doc_name": doc_name,
            "pages": len(pages),
            "chunks": len(chunks),
            "elapsed_ms": elapsed_ms,
        },
    )

    return IngestionResult(
        doc_id=doc_id,
        doc_name=doc_name,
        chunks_created=len(chunks),
        ingestion_time_ms=elapsed_ms,
    )
