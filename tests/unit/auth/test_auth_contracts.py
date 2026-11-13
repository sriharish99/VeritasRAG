"""Test credential hashing and role decisions independently of HTTP routes."""
import hashlib
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from auth import bearer


@pytest.mark.parametrize("role", ["user", "admin"])
def test_valid_credential_is_looked_up_by_hash_and_allows_user_operations(monkeypatch, role):
    token = "vr_" + "a" * 32
    lookup = Mock(return_value=role)
    monkeypatch.setattr(bearer, "verify_api_key", lookup)
    db = Mock()
    principal = bearer.require_principal(HTTPAuthorizationCredentials(scheme="Bearer", credentials=token), db)
    expected_hash = hashlib.sha256(token.encode()).hexdigest()
    lookup.assert_called_once_with(db, expected_hash)
    assert principal.token_hash == expected_hash and principal.role == role
    assert bearer.require_user(principal) == role


@pytest.mark.parametrize("role", [None, "unsupported"])
def test_unknown_key_or_unsupported_stored_role_is_unauthorized(monkeypatch, role):
    monkeypatch.setattr(bearer, "verify_api_key", Mock(return_value=role))
    with pytest.raises(HTTPException) as error:
        bearer.require_principal(HTTPAuthorizationCredentials(scheme="Bearer", credentials="vr_" + "a" * 32), Mock())
    assert error.value.status_code == 401 and error.value.headers == {"WWW-Authenticate": "Bearer"}


def test_malformed_token_is_rejected_without_database_lookup(monkeypatch):
    lookup = Mock()
    monkeypatch.setattr(bearer, "verify_api_key", lookup)
    with pytest.raises(HTTPException) as error:
        bearer.require_principal(HTTPAuthorizationCredentials(scheme="Bearer", credentials="invalid"), Mock())
    assert error.value.status_code == 401
    lookup.assert_not_called()


def test_administrative_permission_requires_admin_role():
    assert bearer.require_admin(bearer.Principal(token_hash="admin-hash", role="admin")) == "admin"
    with pytest.raises(HTTPException) as error:
        bearer.require_admin(bearer.Principal(token_hash="user-hash", role="user"))
    assert error.value.status_code == 403
