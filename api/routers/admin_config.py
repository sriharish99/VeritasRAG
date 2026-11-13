"""Admin-only rewrite backend selection held in process memory.

Runtime overrides reset on restart and are not shared between worker processes.
"""
from fastapi import APIRouter, Depends, HTTPException

from auth.bearer import require_admin
from config.settings import get_settings

router = APIRouter(prefix="/admin")

_runtime_config: dict = {}

_SUPPORTED_REWRITE_BACKENDS = {"local", "cloud"}


def get_rewrite_backend() -> str:
    """Read the process-local override or the environment-backed default."""
    return _runtime_config.get("rewrite_backend", get_settings().rewrite_backend_default)


def set_rewrite_backend(value: str) -> None:
    _runtime_config["rewrite_backend"] = value


@router.get("/config")
def get_config(_role: str = Depends(require_admin)) -> dict:
    return {"rewrite_backend": get_rewrite_backend()}


@router.put("/config/rewrite-backend")
def update_rewrite_backend(
    value: str,
    _role: str = Depends(require_admin),
) -> dict:
    if value not in _SUPPORTED_REWRITE_BACKENDS:
        raise HTTPException(
            status_code=422,
            detail=f"rewrite_backend={value!r} is not supported. Use 'local' or 'cloud'.",
        )
    set_rewrite_backend(value)
    return {"rewrite_backend": value}
