"""Validate opaque bearer credentials and enforce endpoint roles.

Only token hashes are persisted. The authenticated hash identifies conversation
ownership; session IDs only group conversations. Tokens have no time-based expiry.
"""
import hashlib
import re
from dataclasses import dataclass
from typing import Optional

from fastapi import Depends, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from db.repository import verify_api_key
from db.session import get_db

_TOKEN_PATTERN = re.compile(r"^vr_[0-9a-f]{32}$")
_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Principal:
    """Validated credential identity without retaining the raw bearer token."""

    token_hash: str
    role: str


def require_principal(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
    db: Session = Depends(get_db),
) -> Principal:
    """Reject missing, unknown, malformed, or unsupported credentials uniformly."""
    if credentials is not None and _TOKEN_PATTERN.fullmatch(credentials.credentials):
        token_hash = hashlib.sha256(credentials.credentials.encode()).hexdigest()
        role = verify_api_key(db, token_hash)
        if role in {"user", "admin"}:
            return Principal(token_hash=token_hash, role=role)
    raise HTTPException(
        status_code=401,
        detail="Invalid API token.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_user(principal: Principal = Depends(require_principal)) -> str:
    """Accept both user and admin credentials for user-facing operations."""
    return principal.role


def require_admin(principal: Principal = Depends(require_principal)) -> str:
    """Require a validated credential with the administrative role."""
    if principal.role != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    return principal.role
