"""Heuristic heading recognition and cross-page ancestry for citation labels."""

import re
from typing import Dict, List, Optional, Tuple


_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_EMPHASIS_RE = re.compile(r"^\*{1,2}(.*?)\*{1,2}$|^_{1,2}(.*?)_{1,2}$", re.DOTALL)
_ALL_CAPS_HEADING = re.compile(r"^[A-Z][A-Z0-9\s\-&/:()]{3,}$")


def _strip_emphasis(text: str) -> str:
    """Remove enclosing emphasis markers before heading-pattern matching."""
    m = _EMPHASIS_RE.match(text.strip())
    if m:
        return (m.group(1) or m.group(2) or "").strip()
    return text.strip()


def _parse_heading_line(line: str) -> Optional[Tuple[str, int]]:
    """Recognise Markdown headings and conservative numbered-heading fallbacks.

    Numbered titles must be uppercase, even when Markdown marks them as headings.
    Fallback levels come from numeric depth, parenthesised labels, or section/article
    patterns. These are structural heuristics, not a semantic heading classifier.
    """
    stripped = line.strip()
    if not stripped:
        return None

    m = _MARKDOWN_HEADING_RE.match(stripped)
    if m:
        hashes = m.group(1)
        text = _strip_emphasis(m.group(2))
        if not text:
            return None

        num_m = re.match(r"^(\d[\d.]*)\s+", text)
        if num_m:
            rest = text[num_m.end():].strip()
            if not _ALL_CAPS_HEADING.match(rest):
                return None
        return text, len(hashes)

    candidate = _strip_emphasis(stripped)
    if not candidate:
        return None

    m = re.match(r"^(\d+(?:\.\d+)*\.?)\s+", candidate)
    if m:
        num_part = m.group(1).rstrip(".")
        rest = candidate[m.end():].strip()
        if _ALL_CAPS_HEADING.match(rest):
            level = 1 + num_part.count(".")
            return candidate, level
        return None

    m = re.match(r"^\((\d+(?:\.\d+)*|[a-zA-Z])\)\s+", candidate)
    if m:
        inner = m.group(1)
        rest = candidate[m.end():].strip()
        if _ALL_CAPS_HEADING.match(rest):
            if re.match(r"^\d", inner):
                level = 1 + inner.rstrip(".").count(".")
            else:
                level = 2
            return candidate, level

    if re.match(r"^(Section\s+[IVXLC]+|ARTICLE\s+\d+)", candidate, re.IGNORECASE):
        return candidate, 2

    return None


def _build_section_label(heading_text: str, level: int, ancestry: Dict[int, str]) -> str:
    """Combine the nearest recorded ancestor with the current heading to disambiguate labels."""
    for parent_level in range(level - 1, 0, -1):
        if parent_level in ancestry:
            return f"{ancestry[parent_level]} > {heading_text}"
    return heading_text


def _update_ancestry(ancestry: Dict[int, str], level: int, heading_text: str) -> None:
    """Record this heading and discard descendants belonging to the previous branch."""
    ancestry[level] = heading_text
    for k in [k for k in ancestry if k > level]:
        del ancestry[k]


def find_heading_positions(
    text: str,
    ancestry: Dict[int, str],
) -> List[Tuple[int, str]]:
    """Return heading offsets and section labels in source order.

    Mutate the supplied ancestry mapping so callers can carry hierarchy across pages.
    Labels use the parent context recorded before the current heading is applied.
    """
    results: List[Tuple[int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        parsed = _parse_heading_line(line)
        if parsed is not None:
            heading_text, level = parsed
            label = _build_section_label(heading_text, level, ancestry)
            _update_ancestry(ancestry, level, heading_text)
            results.append((offset, label))
        offset += len(line)
    return results
