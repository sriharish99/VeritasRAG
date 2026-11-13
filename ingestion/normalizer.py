"""Text cleanup after structural detection and repeated-line filtering before it."""

import re
import unicodedata
from typing import List
from collections import Counter

from observability.structured_logger import get_logger

logger = get_logger(__name__)


_HYPHEN_BREAK = re.compile(r"(\w)-\r?\n\s*(\w)")
_WHITESPACE = re.compile(r"[ \t]+")
_NEWLINES = re.compile(r"\n{3,}")
_MARKDOWN_HEADING = re.compile(r"^\\?#{1,6}\s+", re.MULTILINE)
_MARKDOWN_BOLD_ITALIC = re.compile(r"\*{1,2}([^*\n]+)\*{1,2}")
_DECORATIVE_FILL = re.compile(r"[.\-_=*─━]{3,}")


# Count distinct pages, not repeated occurrences within one page.
_MIN_REPEAT_COUNT = 3

def _remove_ligatures_and_normalize(text: str) -> str:
    """Apply compatibility normalisation, including common extracted ligatures."""
    return unicodedata.normalize("NFKC", text)


def _fix_hyphen_breaks(text: str) -> str:
    return _HYPHEN_BREAK.sub(r"\1\2", text)


def _collapse_whitespace(text: str) -> str:
    text = _WHITESPACE.sub(" ", text)

    text = _NEWLINES.sub("\n\n", text)

    # Preserve table separators when removing decorative text.
    lines = text.split("\n")
    text = "\n".join(
        line if line.strip().startswith("|") else _DECORATIVE_FILL.sub(" ", line)
        for line in lines
    )
    return text


def _remove_non_printable(text: str) -> str:
    return "".join(
        ch for ch in text
        if unicodedata.category(ch) != "Cc" or ch in ("\n", "\t")
    )

def _clean_markdown_artifacts(text: str) -> str:
    text = _MARKDOWN_HEADING.sub("", text)

    text = _MARKDOWN_BOLD_ITALIC.sub(r"\1", text)
    return text


def remove_repeated_headers_footers(pages: List[str]) -> List[str]:
    """Remove repeated non-table lines using cross-page frequency.

    This heuristic also removes genuine content repeated on enough pages; inspect
    representative documents before relying on the cleaned corpus.
    """
    line_counts: Counter = Counter()
    for page_text in pages:
        unique_lines = {
            line.strip() for line in page_text.splitlines()
            if line.strip() and not line.strip().startswith("|")
        }
        line_counts.update(unique_lines)

    boilerplate = {
        line for line, count in line_counts.items()
        if count >= _MIN_REPEAT_COUNT and len(line) > 5
    }

    if boilerplate:
        logger.info("removing_boilerplate", extra={"lines_removed": len(boilerplate)})

    cleaned = []
    for page_text in pages:
        lines = page_text.splitlines()
        filtered = [
            line for line in lines

            if line.strip().startswith("|") or line.strip() not in boilerplate
        ]
        cleaned.append("\n".join(filtered))

    return cleaned


def normalise(text: str) -> str:
    """Normalise a section span after heading detection.

    Remove controls and presentation markers, repair hyphenated line breaks, and
    reduce whitespace while preserving paragraph breaks and Markdown table rows.
    """
    text = _remove_non_printable(text)
    text = _remove_ligatures_and_normalize(text)
    text = _fix_hyphen_breaks(text)
    text = _clean_markdown_artifacts(text)
    text = _collapse_whitespace(text)
    return text.strip()
