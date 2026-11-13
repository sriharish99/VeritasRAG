"""Request dependencies exposing application resources and database sessions."""
from fastapi import Request

from db.session import get_db as _get_db  # noqa: F401 — re-exported for router use
from ingestion.bm25_index import BM25Index
from ingestion.vector_store import VectorStore
from pipeline.cache import SemCache


get_db = _get_db


def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_bm25_index(request: Request) -> BM25Index:
    return request.app.state.bm25_index


def get_sem_cache(request: Request) -> SemCache:
    return request.app.state.sem_cache


def get_pipeline_graph(request: Request):
    return request.app.state.pipeline_graph
