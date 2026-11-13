"""Deterministic local/cloud routing from retrieval and query-complexity signals."""

import json
from datetime import datetime, timezone
from pathlib import Path

from config.constants import (
    ROUTING_ENTITIES,
    ROUTING_GAP,
    ROUTING_QUERY_LEN,
    ROUTING_TOP1,
)
from observability.structured_logger import get_logger
from retrieval.schemas import RoutingSignals

logger = get_logger(__name__)

_ROUTING_LOG = Path("logs/routing_log.jsonl")


class DeterministicRouter:
    """Select local generation only when all four configured signal comparisons pass.

    Signals are relevance and query-complexity heuristics, not confidence guarantees.
    This router does not activate the agent; agent execution is selected separately.
    """

    def route(self, signals: RoutingSignals) -> bool:
        """Return True for local generation when all thresholds pass; otherwise use cloud."""
        use_local = (
            signals.top1_score > ROUTING_TOP1
            and signals.score_gap > ROUTING_GAP
            and signals.query_length_tokens < ROUTING_QUERY_LEN
            and signals.entity_count < ROUTING_ENTITIES
        )

        reasons = {
            "top1_score": {
                "value": signals.top1_score,
                "threshold": ROUTING_TOP1,
                "pass": signals.top1_score > ROUTING_TOP1,
            },
            "score_gap": {
                "value": signals.score_gap,
                "threshold": ROUTING_GAP,
                "pass": signals.score_gap > ROUTING_GAP,
            },
            "query_length_tokens": {
                "value": signals.query_length_tokens,
                "threshold": ROUTING_QUERY_LEN,
                "pass": signals.query_length_tokens < ROUTING_QUERY_LEN,
            },
            "entity_count": {
                "value": signals.entity_count,
                "threshold": ROUTING_ENTITIES,
                "pass": signals.entity_count < ROUTING_ENTITIES,
            },
        }

        decision = "local" if use_local else "cloud"
        logger.info(
            "routing_decision",
            extra={"use_local": use_local, "signals": signals.model_dump()},
        )
        _write_routing_log(decision, signals, reasons)
        return use_local


def _write_routing_log(
    decision: str,
    signals: RoutingSignals,
    reasons: dict,
) -> None:
    """Append routing diagnostics; a file-write failure must not interrupt the request."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "signals": signals.model_dump(),
        "signal_detail": reasons,
    }
    try:
        _ROUTING_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(_ROUTING_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as exc:
        logger.warning("routing_log_write_failed", extra={"error": str(exc)})
