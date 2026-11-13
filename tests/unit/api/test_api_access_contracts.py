"""Exercise real authentication dependencies without live credentials or databases."""
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("authorization", [None, "Bearer malformed", "Bearer vr_" + "3" * 32])
def test_missing_malformed_and_unknown_credentials_are_rejected(api_client, authorization):
    response = api_client.client.get("/auth/me", headers={"Authorization": authorization} if authorization else {})
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize("role", ["user", "admin"])
def test_identity_reports_validated_role_and_both_roles_can_query(api_client, role):
    response = api_client.client.get("/auth/me", headers=api_client.headers[role])
    assert response.status_code == 200 and response.json() == {"role": role}
    assert api_client.client.post("/query", json={"query": "leave?"}, headers=api_client.headers[role]).status_code == 200


@pytest.mark.parametrize("path", ["/admin/config", "/admin/metrics", "/admin/traces"])
def test_user_cannot_read_admin_information(api_client, path):
    assert api_client.client.get(path, headers=api_client.headers["user"]).status_code == 403


def test_only_admin_can_change_rewrite_backend_and_values_are_validated(api_client):
    path = "/admin/config/rewrite-backend"
    assert api_client.client.put(path, params={"value": "local"}, headers=api_client.headers["user"]).status_code == 403
    assert api_client.client.put(path, params={"value": "unknown"}, headers=api_client.headers["admin"]).status_code == 422
    response = api_client.client.put(path, params={"value": "local"}, headers=api_client.headers["admin"])
    assert response.status_code == 200 and response.json() == {"rewrite_backend": "local"}
    assert api_client.client.get("/admin/config", headers=api_client.headers["admin"]).json()["rewrite_backend"] == "local"


def test_conversation_messages_are_owner_checked_before_reading(api_client, monkeypatch):
    lookup, messages = Mock(return_value=None), Mock()
    monkeypatch.setattr(api_client.modules.conversations, "get_conversation", lookup)
    monkeypatch.setattr(api_client.modules.conversations, "get_recent_messages", messages)
    response = api_client.client.get("/conversations/other-chat/messages", headers=api_client.headers["user"])
    assert response.status_code == 404
    assert lookup.call_args.kwargs["owner_token_hash"]
    messages.assert_not_called()


def test_cache_maintenance_reports_failure_instead_of_success(api_client):
    api_client.cache.clear_all.side_effect = RuntimeError("storage unavailable")
    response = api_client.client.delete("/admin/cache", headers=api_client.headers["admin"])
    assert response.status_code == 500
    api_client.cache.clear_all.assert_called_once()
