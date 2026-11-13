"""Persistent in-process keyword indexing over document chunks."""

import os
import pickle
from pathlib import Path
from threading import RLock
from typing import List, Optional, Tuple

from rank_bm25 import BM25Okapi

from ingestion.schemas import DocumentChunk
from observability.structured_logger import get_logger


# Increment when persisted tokenisation or scoring settings become incompatible.
_INDEX_VERSION = 1

logger = get_logger(__name__)


class BM25Index:
    """In-process keyword retrieval complementing dense vector search.

    Corpus changes rebuild term statistics. A shared lock keeps the model and parallel
    metadata lists consistent during searches, updates, and persistence.
    Persisted state is a trusted local pickle, not an accepted document-upload format.
    """

    def __init__(self) -> None:
        # Searches may consult readiness while already holding the index lock.
        self._lock = RLock()
        self._bm25: Optional[BM25Okapi] = None

        # Parallel metadata lists share the same chunk positions.
        self._chunk_ids: List[str] = []
        self._doc_ids: List[str] = []
        self._doc_names: List[str] = []
        self._texts: List[str] = []

    @property
    def is_ready(self) -> bool:
        """Whether a keyword model is currently available."""
        with self._lock:
            return self._bm25 is not None

    @property
    def corpus_size(self) -> int:
        """Number of stored chunk entries."""
        with self._lock:
            return len(self._chunk_ids)

    def _tokenize(self, text: str) -> List[str]:
        """Use the same lowercase whitespace tokenisation for indexing and queries."""
        return text.lower().split()

    def _rebuild(self) -> None:
        """Recompute term statistics across the current corpus."""
        tokenized = [self._tokenize(t) for t in self._texts]
        self._bm25 = BM25Okapi(tokenized)

    def build(self, chunks: List[DocumentChunk]) -> None:
        """Replace the full corpus; empty input clears the index."""
        with self._lock:
            if not chunks:
                self._chunk_ids = []
                self._doc_ids = []
                self._doc_names = []
                self._texts = []
                self._bm25 = None
                logger.info("bm25_index_built", extra={"corpus_size": 0})
                return

            self._chunk_ids = [chunk.chunk_id for chunk in chunks]
            self._doc_ids = [chunk.doc_id for chunk in chunks]
            self._doc_names = [chunk.doc_name for chunk in chunks]
            self._texts = [chunk.text for chunk in chunks]
            self._rebuild()
            logger.info("bm25_index_built", extra={"corpus_size": len(self._texts)})

    def update(self, new_chunks: List[DocumentChunk]) -> None:
        """Replace documents by name, then rebuild corpus-wide term statistics.

        Document names identify logical replacements even when file-derived IDs change.
        Empty input leaves the existing index unchanged.
        """
        with self._lock:
            if not new_chunks:
                return

            incoming_doc_names = {chunk.doc_name for chunk in new_chunks}

            original_count = len(self._chunk_ids)

            keep = [
                i for i, dname in enumerate(self._doc_names)
                if dname not in incoming_doc_names
            ]
            self._chunk_ids = [self._chunk_ids[i] for i in keep]
            self._doc_ids = [self._doc_ids[i] for i in keep]
            self._doc_names = [self._doc_names[i] for i in keep]
            self._texts = [self._texts[i] for i in keep]

            removed = original_count - len(self._chunk_ids)
            if removed > 0:
                logger.info(
                    "bm25_entries_replaced",
                    extra={"doc_names": list(incoming_doc_names), "removed": removed},
                )

            self._chunk_ids.extend(chunk.chunk_id for chunk in new_chunks)
            self._doc_ids.extend(chunk.doc_id for chunk in new_chunks)
            self._doc_names.extend(chunk.doc_name for chunk in new_chunks)
            self._texts.extend(chunk.text for chunk in new_chunks)

            self._rebuild()
            logger.info(
                "bm25_index_updated",
                extra={"corpus_size": len(self._texts), "new_chunks": len(new_chunks)},
            )

    def remove_doc(self, doc_id: str) -> int:
        """Remove a document by content-derived ID; clear the model if no chunks remain."""
        with self._lock:
            keep = [i for i, did in enumerate(self._doc_ids) if did != doc_id]
            removed = len(self._chunk_ids) - len(keep)

            if removed == 0:
                logger.info("bm25_remove_doc_noop", extra={"doc_id": doc_id})
                return 0

            self._chunk_ids = [self._chunk_ids[i] for i in keep]
            self._doc_ids = [self._doc_ids[i] for i in keep]
            self._doc_names = [self._doc_names[i] for i in keep]
            self._texts = [self._texts[i] for i in keep]

            if self._texts:
                self._rebuild()
            else:
                self._bm25 = None

            logger.info("bm25_doc_removed", extra={"doc_id": doc_id, "removed": removed})
            return removed

    def search(
        self,
        query: str,
        top_k: int,
        doc_name_filter: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """Return positive-scoring chunk IDs in descending keyword-score order.

        Apply the optional document-name restriction before selecting the result limit.
        Scores are retrieval signals, not probabilities of relevance.
        """
        with self._lock:
            if not self.is_ready:
                logger.warning("bm25_search_skipped", extra={"reason": "index_not_ready"})
                return []

            tokenized_query = self._tokenize(query)
            if not tokenized_query:
                return []

            scores = list(self._bm25.get_scores(tokenized_query))

            if doc_name_filter:
                scores = [
                    score if self._doc_names[i] == doc_name_filter else 0.0
                    for i, score in enumerate(scores)
                ]

            top_indices = sorted(
                range(len(scores)), key=lambda i: scores[i], reverse=True
            )[:top_k]

            return [
                (self._chunk_ids[i], float(scores[i]))
                for i in top_indices
                if scores[i] > 0
            ]

    def save(self, path: Path) -> None:
        """Save model and metadata through a same-directory temporary file and atomic rename.

        A failed write preserves the previous destination. This does not make vector-store
        and keyword-index updates atomic together.
        """
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            state = {
                "version": _INDEX_VERSION,
                "bm25": self._bm25,
                "chunk_ids": self._chunk_ids,
                "doc_ids": self._doc_ids,
                "doc_names": self._doc_names,
                "texts": self._texts,
            }

            # Saves share the index lock and replace the destination on the same filesystem.
            tmp_path = path.with_suffix(".tmp")
            try:
                with open(tmp_path, "wb") as f:
                    pickle.dump(state, f)
                    f.flush()
                    os.fsync(f.fileno())
                tmp_path.replace(path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

            logger.info(
                "bm25_index_saved",
                extra={"path": str(path), "corpus_size": len(self._texts)},
            )

    def load(self, path: Path) -> bool:
        """Restore a trusted local pickle with a matching index version.

        Return False for a missing file or version mismatch; other read errors propagate.
        Missing document metadata receives empty defaults. Never load untrusted pickles.
        """
        with self._lock:
            if not path.exists():
                logger.info("bm25_index_not_found", extra={"path": str(path)})
                return False

            with open(path, "rb") as f:
                state = pickle.load(f)

            saved_version = state.get("version")
            if saved_version != _INDEX_VERSION:
                logger.warning(
                    "bm25_index_version_mismatch",
                    extra={"saved": saved_version, "current": _INDEX_VERSION, "path": str(path)},
                )
                return False

            self._bm25 = state["bm25"]
            self._chunk_ids = state["chunk_ids"]
            self._doc_ids = state.get("doc_ids", ["" for _ in self._chunk_ids])
            self._doc_names = state.get("doc_names", ["" for _ in self._chunk_ids])
            self._texts = state["texts"]

            logger.info(
                "bm25_index_loaded",
                extra={"path": str(path), "corpus_size": len(self._texts)},
            )
            return True
