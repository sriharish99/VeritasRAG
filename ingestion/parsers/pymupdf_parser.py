"""PDF extraction preserving page metadata and Markdown structure."""

import re
from pathlib import Path
from typing import List, Set

import pymupdf

from ingestion.parsers.base_parser import BaseParser
from ingestion.schemas import ParsedPage
from observability.structured_logger import get_logger

logger = get_logger(__name__)

_MD_HEADING_LINE_RE = re.compile(r'^(#{1,6}) (.+?)(\n?)$')


def _collect_literal_hash_lines(page: pymupdf.Page) -> Set[str]:
    """Collect extracted source lines beginning with a literal hash character."""
    result: Set[str] = set()
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for line_obj in block.get("lines", []):
            line_text = "".join(s.get("text", "") for s in line_obj.get("spans", []))
            stripped = line_text.strip()
            if stripped.startswith("#"):
                result.add(stripped)
    return result


def _escape_literal_hash_headings(md_text: str, literal_hash_lines: Set[str]) -> str:
    """Escape Markdown heading candidates that exactly match literal source hash lines.

    Matching uses extracted text, so wrapping or other extraction differences may leave
    some literal markers unmatched.
    """
    result = []
    for line in md_text.splitlines(keepends=True):
        m = _MD_HEADING_LINE_RE.match(line)
        if m:
            hashes, text, newline = m.group(1), m.group(2), m.group(3)
            if f"{hashes} {text}".rstrip() in literal_hash_lines:
                line = f"\\{hashes} {text}{newline}"
        result.append(line)
    return "".join(result)


class PyMuPDFParser(BaseParser):
    """Extract PDF Markdown with layout analysis and OCR disabled.

    Heading and table quality depends on the source layout. Image-only content requires
    a separate OCR path; this parser retains non-empty extracted pages only.
    """

    def parse(self, file_path: str) -> List[ParsedPage]:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info("parsing_pdf", extra={"file": path.name})

        # Enable layout analysis; scanned text is not OCR-processed.
        pymupdf.use_layout(True)

        pages: List[ParsedPage] = []
        with pymupdf.open(str(path)) as doc:
            page_chunks = doc.to_markdown(page_chunks=True, use_ocr = False)

            for chunk in page_chunks:
                text = chunk["text"]

                if not text.strip():
                    continue
                page_no = chunk["metadata"]["page_number"]

                literal_hashes = _collect_literal_hash_lines(doc[page_no - 1])
                if literal_hashes:
                    text = _escape_literal_hash_headings(text, literal_hashes)
                pages.append(ParsedPage(text=text, page_no=page_no))

        logger.info(
            "parsing_complete",
            extra={"file": path.name, "pages_extracted": len(pages)},
        )
        return pages
