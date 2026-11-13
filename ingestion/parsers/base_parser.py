"""Shared interface for page-oriented document extraction."""

from abc import ABC, abstractmethod
from typing import List

from ingestion.schemas import ParsedPage


class BaseParser(ABC):
    """Common page-oriented interface for format-specific document extraction."""

    @abstractmethod
    def parse(self, file_path: str) -> List[ParsedPage]:
        """Return non-empty extracted pages in source order.

        Page numbers should describe the source where available. Formats without physical
        pages may use a synthetic page number. Document identity is assigned by ingestion.
        """
        ...
