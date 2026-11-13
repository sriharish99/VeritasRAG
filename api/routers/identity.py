"""Expose the validated role for authenticated clients."""
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from auth.bearer import Principal, require_principal

router = APIRouter(prefix="/auth")


class IdentityResponse(BaseModel):
    role: Literal["user", "admin"]


@router.get("/me", response_model=IdentityResponse)
def get_identity(principal: Principal = Depends(require_principal)) -> IdentityResponse:
    """Return the role without exposing credentials or their stored hashes."""
    return IdentityResponse(role=principal.role)
