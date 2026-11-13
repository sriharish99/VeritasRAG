"""Element-based extraction for supported non-PDF inputs."""

from pathlib import Path
from typing import List

from ingestion.parsers.base_parser import BaseParser
from ingestion.schemas import ParsedPage
from observability.structured_logger import get_logger

logger = get_logger(__name__)


class UnstructuredParser(BaseParser):
    """Extract non-PDF document elements through the shared page interface.

    Group elements by supplied page metadata, defaulting to page 1 when unavailable.
    This grouping does not reconstruct Markdown heading levels from element types.
    """

    def parse(self, file_path: str) -> List[ParsedPage]:
        """Partition a file and combine non-empty elements within each page group."""

        from unstructured.partition.auto import partition

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info("parsing_unstructured", extra={"file": path.name})

        elements = partition(filename=str(path))

        pages_dict: dict[int, List[str]] = {}

        for el in elements:
            page_no = 1
            if hasattr(el, "metadata") and el.metadata.page_number:
                page_no = el.metadata.page_number

            pages_dict.setdefault(page_no, [])
            text = str(el).strip()
            if text:
                pages_dict[page_no].append(text)

        pages: List[ParsedPage] = []

        for page_no in sorted(pages_dict.keys()):
            combined_text = "\n".join(pages_dict[page_no])

            if combined_text.strip():
                pages.append(ParsedPage(text=combined_text, page_no=page_no))

        logger.info(
            "parsing_complete",
            extra={"file": path.name, "pages_extracted": len(pages)},
        )
        return pages
