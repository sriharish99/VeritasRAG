"""Split page-local section spans into overlapping, token-sized fragments.

Heading detection precedes normalisation so Markdown structure remains available.
Each chunk retains its page number and nearest parent/child section label.
The tokenizer must remain aligned with the local embedding model. The body budget
does not include the contextual header added before embedding.
"""
import hashlib
import uuid
from typing import Dict, List, Optional, Tuple

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from langchain.text_splitter import RecursiveCharacterTextSplitter

from config.constants import CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS
from ingestion.normalizer import normalise
from ingestion.schemas import DocumentChunk, ParsedPage
from ingestion.section_detector import find_heading_positions
from observability.structured_logger import get_logger

logger = get_logger(__name__)


# Resolve tokenizer assets at import time; a populated cache supports offline reuse.
_tokenizer_path = hf_hub_download(
    repo_id="nomic-ai/nomic-embed-text-v1.5",
    filename="tokenizer.json",
)
_nomic_tokenizer = Tokenizer.from_file(_tokenizer_path)


def _count_tokens(text: str) -> int:
    """Count with the embedding tokenizer, including its configured special tokens."""
    return len(_nomic_tokenizer.encode(text).ids)


def _make_chunk_id(doc_name: str, text: str) -> str:
    """Derive a UUID from the document name and complete header-prefixed chunk text.

    Full text distinguishes fragments with shared openings. Identical text and metadata
    share an ID; file identity is not included in this calculation.
    """
    raw = f"{doc_name}:{text}".encode("utf-8")
    hex_digest = hashlib.sha256(raw).hexdigest()
    return str(uuid.UUID(hex_digest[:32]))


def _make_contextual_header(doc_name: str, section: str, page_no: int) -> str:
    """Build the source-context prefix; keep its format compatible with downstream consumers."""
    clean_section = " ".join(section.split())
    return f"[Document: {doc_name} | Section: {clean_section} | Page: {page_no}]"


def _chunk_text_segment(
    raw_text: str,
    doc_name: str,
    section: str,
    page_no: int,
    doc_id: str,
    parser_type: str,
    source_type: str,
) -> List[DocumentChunk]:
    """Normalise one section span and split its body using the configured token budget.

    Overlap stays within this span. Retain short fragments and add the contextual
    header after splitting, so the embedding input exceeds the body-only budget.
    """
    text = normalise(raw_text)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
        length_function=_count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    header = _make_contextual_header(doc_name, section, page_no)
    chunks: List[DocumentChunk] = []
    for split_text in splitter.split_text(text):
        clean_text = split_text.strip()
        if not clean_text:
            continue
        full_text = f"{header}\n{clean_text}"
        chunks.append(
            DocumentChunk(
                chunk_id=_make_chunk_id(doc_name, full_text),
                text=full_text,
                doc_id=doc_id,
                doc_name=doc_name,
                section=section,
                page_no=page_no,
                contextual_header=header,
                source_type=source_type,
                parser_type=parser_type,
            )
        )
    return chunks


def _has_content_beyond_heading(span_text: str) -> bool:
    """Whether a heading span contains non-whitespace content after its first line."""
    lines = span_text.splitlines()
    return any(l.strip() for l in lines[1:])


def _chunk_page_with_spans(
    page: ParsedPage,
    doc_name: str,
    carried_section: str,
    ancestry: Dict[int, str],
    parser_type: str,
    source_type: str,
) -> Tuple[List[DocumentChunk], str]:
    """Split a page at detected headings, preserving the incoming label for any preamble.

    Heading detection mutates ancestry for subsequent pages. Heading-only spans create
    no chunk but still update the carried label.
    """
    heading_positions = find_heading_positions(page.text, ancestry)

    if not heading_positions:
        chunks = _chunk_text_segment(
            page.text, doc_name, carried_section, page.page_no,
            page.doc_id, parser_type, source_type,
        )
        return chunks, carried_section

    all_chunks: List[DocumentChunk] = []

    first_offset = heading_positions[0][0]
    if first_offset > 0:
        pre_text = page.text[:first_offset]
        if pre_text.strip():
            all_chunks.extend(_chunk_text_segment(
                pre_text, doc_name, carried_section, page.page_no,
                page.doc_id, parser_type, source_type,
            ))

    for i, (offset, label) in enumerate(heading_positions):
        end = heading_positions[i + 1][0] if i + 1 < len(heading_positions) else len(page.text)
        seg_text = page.text[offset:end]
        if seg_text.strip() and _has_content_beyond_heading(seg_text):
            all_chunks.extend(_chunk_text_segment(
                seg_text, doc_name, label, page.page_no,
                page.doc_id, parser_type, source_type,
            ))

    return all_chunks, heading_positions[-1][1]


def chunk_document(
    pages: List[ParsedPage],
    doc_name: str,
    parser_type: str = "pymupdf",
    source_type: str = "pdf",
) -> List[DocumentChunk]:
    """Chunk cleaned pages in order, retaining heading ancestry across page boundaries.

    Repeated-line removal must precede this call; normalisation happens within each
    span. Chunks never cross page boundaries, preserving a single citation page.
    """
    all_chunks: List[DocumentChunk] = []
    carried_section: Optional[str] = None
    ancestry: Dict[int, str] = {}

    for page in pages:
        if carried_section is None:
            carried_section = f"Page {page.page_no}"

        page_chunks, carried_section = _chunk_page_with_spans(
            page, doc_name, carried_section, ancestry, parser_type, source_type,
        )
        all_chunks.extend(page_chunks)

    logger.info(
        "chunking_complete",
        extra={"doc_name": doc_name, "pages": len(pages), "chunks_created": len(all_chunks)},
    )
    return all_chunks
