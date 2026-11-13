"""Page, chunk, and ingestion-result contracts shared across ingestion and retrieval."""
from datetime import datetime, timezone
from typing import List, Optional
from pydantic import BaseModel, Field


class ParsedPage(BaseModel):
    """Extracted page text and its source page number; ingestion assigns document identity."""
    text: str
    page_no: int

    # Ingestion assigns file-derived identity; individual parsers leave it empty.
    doc_id: str = ""


class DocumentChunk(BaseModel):
    """A section-labelled fragment with source metadata and an optional embedding.

    Text includes the contextual header used for embedding. Metadata is stored
    separately so retrieval can construct citations without parsing that header.
    Identifiers are UUID-formatted prefixes of SHA-256 digests.
    """
    # Identity uses the document name and complete header-prefixed text.
    chunk_id: str
    text: str
    doc_id: str
    doc_name: str
    section: str
    # Source page for PDFs; non-paged formats may use a synthetic page number.
    page_no: int
    contextual_header: str
    source_type: str = "pdf"
    parser_type: str = "pymupdf"
    ingestion_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    embedding: Optional[List[float]] = None


class IngestionResult(BaseModel):
    """Summary of a completed ingestion call; zero chunks does not imply usable content."""
    doc_id: str
    doc_name: str
    chunks_created: int
    ingestion_time_ms: int
