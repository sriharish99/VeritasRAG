"""Record the generation backend selected from retrieval signals and agent state.

Active agent execution uses cloud generation because its evidence selection can
differ from the initial retrieval signals. Otherwise apply the deterministic router.
"""
import time
from typing import Callable

from observability.structured_logger import get_logger
from pipeline.router import DeterministicRouter
from pipeline.state import PipelineState

logger = get_logger(__name__)


def make_routing_decision_node(router: DeterministicRouter) -> Callable:
    """Create backend selection; local/cloud labels also feed downstream telemetry."""

    async def routing_decision(state: PipelineState) -> dict:
        start = time.monotonic()
        signals = state["routing_signals"]
        correlation_id = state.get("correlation_id", "")
        mode = state.get("mode", "standard")

        if mode == "agent" and state.get("agent_active", False):
            use_local = False
            route = "cloud"
        else:
            use_local = router.route(signals)
            route = "local" if use_local else "cloud"

        elapsed_ms = int((time.monotonic() - start) * 1000)
        retry_count = state.get("retry_count", 0)
        latencies = dict(state.get("latency_per_node", {}))

        latencies[f"routing_decision_{retry_count}"] = elapsed_ms

        logger.info(
            "routing_decision_complete",
            extra={
                "correlation_id": correlation_id,
                "use_local": use_local,
                "route": route,
                "mode": mode,
                "agent_active": state.get("agent_active", False),
                "elapsed_ms": elapsed_ms,
                "routing_top1_score": signals.top1_score,
                "routing_gap_score": signals.score_gap,
                "routing_query_len": signals.query_length_tokens,
                "routing_entity_count": signals.entity_count,
            },
        )

        return {
            "use_local": use_local,
            "route": route,
            "latency_per_node": latencies,
        }

    return routing_decision
