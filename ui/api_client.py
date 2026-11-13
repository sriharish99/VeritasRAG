"""
HTTP client for the VeritasRAG FastAPI backend.

All authenticated endpoints take a `token` argument (the raw Bearer token).
Tokens are sent as "Authorization: Bearer <token>" - never in the URL.
"""
import os
from typing import Any, Dict, List, Optional

import requests

_BASE = os.getenv("FASTAPI_URL", "http://localhost:8000")
_TIMEOUT_SHORT = 10       # health, metadata, admin reads
_TIMEOUT_MEDIUM = 60      # admin writes - delete, BM25 rebuild (may touch large corpora)
_TIMEOUT_QUERY = 180      # query execution, including optional planning and repair
_TIMEOUT_INGEST = 300     # upload and job submission; ingestion continues in the backend


def _auth(token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}"}



def post_query(
    token: str,
    query: str,
    conversation_id: Optional[str] = None,
    session_id: Optional[str] = None,
    mode: str = "standard",
) -> Dict[str, Any]:
    body: Dict[str, Any] = {"query": query, "mode": mode}
    if conversation_id:
        body["conversation_id"] = conversation_id
    if session_id:
        body["session_id"] = session_id
    resp = requests.post(
        f"{_BASE}/query",
        json=body,
        headers=_auth(token),
        timeout=_TIMEOUT_QUERY,
    )
    resp.raise_for_status()
    return resp.json()


def create_conversation(
    token: str,
    session_id: str,
    doc_filter: Optional[str] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {"session_id": session_id}
    if doc_filter:
        body["doc_filter"] = doc_filter
    resp = requests.post(
        f"{_BASE}/conversations",
        json=body,
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()


def list_conversations(
    token: str,
    session_id: str,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    resp = requests.get(
        f"{_BASE}/conversations",
        params={"session_id": session_id, "limit": limit},
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()


def get_conversation_messages(
    token: str,
    conversation_id: str,
) -> List[Dict[str, Any]]:
    resp = requests.get(
        f"{_BASE}/conversations/{conversation_id}/messages",
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()



def get_identity(token: str) -> Dict[str, Any]:
    """Resolve the authenticated role without probing an administrative endpoint."""
    resp = requests.get(
        f"{_BASE}/auth/me", headers=_auth(token), timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()


def get_admin_status(token: str) -> Dict[str, Any]:
    resp = requests.get(
        f"{_BASE}/admin/status",
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()


def get_metrics(token: str, days: int = 7) -> Dict[str, Any]:
    resp = requests.get(
        f"{_BASE}/admin/metrics",
        params={"days": days},
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()


def get_traces(token: str, n: int = 50) -> List[Dict[str, Any]]:
    resp = requests.get(
        f"{_BASE}/admin/traces",
        params={"limit": n},
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()


def clear_cache(token: str) -> Dict[str, Any]:
    resp = requests.delete(
        f"{_BASE}/admin/cache",
        headers=_auth(token),
        timeout=_TIMEOUT_MEDIUM,
    )
    resp.raise_for_status()
    return resp.json()


def get_documents(token: str) -> List[Dict[str, Any]]:
    resp = requests.get(
        f"{_BASE}/admin/documents",
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()


def delete_document(token: str, doc_id: str) -> Dict[str, Any]:
    resp = requests.delete(
        f"{_BASE}/admin/documents/{doc_id}",
        headers=_auth(token),
        timeout=_TIMEOUT_MEDIUM,
    )
    resp.raise_for_status()
    return resp.json()


def post_ingest(
    token: str,
    file_bytes: bytes,
    filename: str,
    doc_name: str,
) -> Dict[str, Any]:
    resp = requests.post(
        f"{_BASE}/admin/ingest",
        files={"file": (filename, file_bytes)},
        data={"doc_name": doc_name},
        headers=_auth(token),
        timeout=_TIMEOUT_INGEST,
    )
    resp.raise_for_status()
    return resp.json()


def get_job_status(token: str, job_id: str) -> Dict[str, Any]:
    resp = requests.get(
        f"{_BASE}/admin/jobs/{job_id}",
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()


def rebuild_bm25(token: str) -> Dict[str, Any]:
    resp = requests.post(
        f"{_BASE}/admin/bm25/rebuild",
        headers=_auth(token),
        timeout=_TIMEOUT_MEDIUM,
    )
    resp.raise_for_status()
    return resp.json()


def get_admin_config(token: str) -> Dict[str, Any]:
    resp = requests.get(
        f"{_BASE}/admin/config",
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()


def set_rewrite_backend(token: str, value: str) -> Dict[str, Any]:
    resp = requests.put(
        f"{_BASE}/admin/config/rewrite-backend",
        params={"value": value},
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()


def get_document_names(token: str) -> List[str]:
    """Return document names for scope selection. Works with any valid user or admin token."""
    resp = requests.get(
        f"{_BASE}/conversations/document-names",
        headers=_auth(token),
        timeout=_TIMEOUT_SHORT,
    )
    resp.raise_for_status()
    return resp.json()
