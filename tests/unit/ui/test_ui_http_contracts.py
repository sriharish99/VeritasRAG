"""Protect authentication transport, request scope and timeout/error handling."""
from unittest.mock import Mock

import pytest
import requests

from ui import api_client


def test_query_sends_credentials_in_header_and_preserves_conversation_and_mode(monkeypatch):
    response = Mock()
    response.json.return_value = {"answer": "answer"}
    post = Mock(return_value=response)
    monkeypatch.setattr(api_client.requests, "post", post)
    assert api_client.post_query("secret-token", "follow-up?", "chat", "session", "agent") == {"answer": "answer"}
    args = post.call_args
    assert args.args == (f"{api_client._BASE}/query",)
    assert args.kwargs["json"] == {"query": "follow-up?", "conversation_id": "chat", "session_id": "session", "mode": "agent"}
    assert args.kwargs["headers"] == {"Authorization": "Bearer secret-token"}
    assert args.kwargs["timeout"] == 180
    response.raise_for_status.assert_called_once()


def test_conversation_creation_persists_scope_and_rewrite_setting_uses_query_parameter(monkeypatch):
    response = Mock()
    post, put = Mock(return_value=response), Mock(return_value=response)
    monkeypatch.setattr(api_client.requests, "post", post)
    monkeypatch.setattr(api_client.requests, "put", put)
    api_client.create_conversation("token", "session", "Policy")
    assert post.call_args.kwargs["json"] == {"session_id": "session", "doc_filter": "Policy"}
    api_client.set_rewrite_backend("token", "cloud")
    assert put.call_args.kwargs["params"] == {"value": "cloud"}
    assert put.call_args.kwargs["headers"] == {"Authorization": "Bearer token"}


def test_upload_uses_multipart_and_maintenance_has_longer_timeout(monkeypatch):
    post, delete = Mock(), Mock()
    monkeypatch.setattr(api_client.requests, "post", post)
    monkeypatch.setattr(api_client.requests, "delete", delete)
    api_client.post_ingest("token", b"document", "policy.pdf", "Policy")
    assert post.call_args.kwargs["files"] == {"file": ("policy.pdf", b"document")}
    assert post.call_args.kwargs["data"] == {"doc_name": "Policy"}
    assert post.call_args.kwargs["timeout"] == 300
    api_client.clear_cache("token")
    assert delete.call_args.kwargs["timeout"] == 60


@pytest.mark.parametrize("error", [requests.Timeout("unknown outcome"), requests.HTTPError("failed")])
def test_query_errors_propagate_without_automatic_resubmission(monkeypatch, error):
    response = Mock()
    if isinstance(error, requests.Timeout):
        post = Mock(side_effect=error)
    else:
        response.raise_for_status.side_effect = error
        post = Mock(return_value=response)
    monkeypatch.setattr(api_client.requests, "post", post)
    with pytest.raises(type(error)):
        api_client.post_query("token", "question")
    assert post.call_count == 1
