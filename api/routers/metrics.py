"""Admin aggregates over persisted operational query traces.

Latency percentiles, route shares, citation-gate verdicts and recorded cloud usage
describe the selected time window. They are not offline semantic quality scores.
"""
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from api.dependencies import get_db
from api.schemas import MetricsResponse
from auth.bearer import require_admin
from db.models import QueryTrace

router = APIRouter(prefix="/admin")


def _avg(vals: List[float]) -> Optional[float]:
    """Return a rounded mean, or None when no observations exist."""
    return round(sum(vals) / len(vals), 4) if vals else None


def _percentile(sorted_vals: List[float], pct: float) -> int:
    """Interpolate a percentile from sorted observations; pct is a fraction between zero and one."""
    if not sorted_vals:
        return 0
    if len(sorted_vals) == 1:
        return int(sorted_vals[0])
    k = (len(sorted_vals) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return int(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo))


@router.get("/metrics", response_model=MetricsResponse)
def get_metrics(
    days: int = Query(7, ge=1, le=365),
    db: Session = Depends(get_db),
    _role: str = Depends(require_admin),
) -> MetricsResponse:
    """Summarise recorded requests since the selected UTC cutoff."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    rows: List[QueryTrace] = (
        db.query(QueryTrace)
        .filter(QueryTrace.created_at >= since)
        .all()
    )

    total = len(rows)
    if total == 0:
        return MetricsResponse(
            total_queries=0,
            cache_hit_rate=0.0,
            p50_total_ms=0,
            p95_total_ms=0,
            p50_noncached_ms=0,
            p95_noncached_ms=0,
            cloud_pct=0.0,
            local_pct=0.0,
            verification_pass_rate=0.0,
            fallback_rate=0.0,
            groq_estimated_tokens=0,
        )

    cache_hits = sum(1 for r in rows if r.cache_hit)

    # Separate cache hits from generation paths when comparing latency distributions.
    all_latencies = sorted(r.total_ms for r in rows if r.total_ms is not None)

    nc_latencies = sorted(
        r.total_ms for r in rows if r.total_ms is not None and not r.cache_hit
    )
    p50 = _percentile(all_latencies, 0.50)
    p95 = _percentile(all_latencies, 0.95)
    p50_nc = _percentile(nc_latencies, 0.50)
    p95_nc = _percentile(nc_latencies, 0.95)

    cloud_count = sum(1 for r in rows if r.route == "cloud")
    local_count = sum(1 for r in rows if r.route == "local")

    # Generation duration includes repair; rewriting is accounted for separately.
    local_gen_ms = [
        r.generation_ms for r in rows
        if r.route == "local" and r.generation_ms is not None and not r.cache_hit
    ]
    cloud_gen_ms = [
        r.generation_ms for r in rows
        if r.route == "cloud" and r.generation_ms is not None and not r.cache_hit
    ]

    # Current rewrite averages include only calls that changed the question text.
    local_rewrite_ms = [
        r.rewrite_ms for r in rows
        if r.rewrite_ms is not None
        and r.rewrite_route == "local"
        and r.rewritten_query
        and r.rewritten_query != r.query
    ]
    cloud_rewrite_ms = [
        r.rewrite_ms for r in rows
        if r.rewrite_ms is not None
        and r.rewrite_route == "cloud"
        and r.rewritten_query
        and r.rewritten_query != r.query
    ]

    fallback_count = sum(1 for r in rows if r.is_fallback)

    # Only fresh pass/fail outcomes belong in the citation-gate pass-rate denominator.
    verified_rows = [
        r for r in rows
        if not r.cache_hit and r.verify_verdict in ("pass", "fail")
    ]
    pass_count = sum(1 for r in verified_rows if r.verify_verdict == "pass")

    # Include cloud planning even when it ends in clarification before generation.
    groq_tokens = (
        sum(
            (r.prompt_tokens or 0) + (r.completion_tokens or 0)
            for r in rows
            if r.route == "cloud"
        ) + sum(
            (r.rewrite_prompt_tokens or 0) + (r.rewrite_completion_tokens or 0)
            for r in rows
            if r.rewrite_route == "cloud"
        ) + sum(r.agent_planning_tokens or 0 for r in rows)
    )

    return MetricsResponse(
        total_queries=total,
        cache_hit_rate=round(cache_hits / total, 4),
        p50_total_ms=p50,
        p95_total_ms=p95,
        p50_noncached_ms=p50_nc,
        p95_noncached_ms=p95_nc,
        cloud_pct=round(cloud_count / total, 4),
        local_pct=round(local_count / total, 4),
        verification_pass_rate=round(pass_count / len(verified_rows), 4) if verified_rows else 0.0,
        fallback_rate=round(fallback_count / total, 4),
        groq_estimated_tokens=groq_tokens,
        avg_local_generation_ms=_avg(local_gen_ms),
        avg_cloud_generation_ms=_avg(cloud_gen_ms),
        avg_local_generation_n=len(local_gen_ms),
        avg_cloud_generation_n=len(cloud_gen_ms),
        avg_local_rewrite_ms=_avg(local_rewrite_ms),
        avg_local_rewrite_n=len(local_rewrite_ms),
        avg_cloud_rewrite_ms=_avg(cloud_rewrite_ms),
        avg_cloud_rewrite_n=len(cloud_rewrite_ms),
    )
