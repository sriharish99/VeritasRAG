"""Admin access to the process-local, bounded request-inspection window."""
from typing import List

from fastapi import APIRouter, Depends, Query

from auth.bearer import require_admin
from observability.trace_store import QueryTrace, TraceStore

router = APIRouter(prefix="/admin")


@router.get("/traces", response_model=List[QueryTrace])
async def get_traces(
    limit: int = Query(50, ge=1, le=TraceStore.MAX_TRACES),
    _role: str = Depends(require_admin),
) -> List[QueryTrace]:
    """Return recent request traces, capped by the store's capacity."""
    return TraceStore.get().get_recent(limit)
