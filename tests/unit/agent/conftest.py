"""Controlled planner responses; no cloud calls or NLP model loading."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent import bounded_agent
from retrieval.schemas import RetrievedChunk


@pytest.fixture
def agent_setup(monkeypatch):
    monkeypatch.setattr(bounded_agent, "redact", lambda text, **kwargs: (text, []))
    client, search = Mock(), Mock(return_value=[])

    def chunk(identifier):
        return RetrievedChunk(
            chunk_id=identifier, doc_id="doc", doc_name="Policy", section="Leave",
            page_no=1, text=f"Policy body {identifier}", contextual_header="",
        )

    def reply(tool, args, finish_reason="tool_calls"):
        call = SimpleNamespace(id="tool-call", function=SimpleNamespace(
            name=tool, arguments=json.dumps(args),
        ))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[call]), finish_reason=finish_reason)],
            usage=SimpleNamespace(total_tokens=20),
        )

    def run(initial=None):
        return bounded_agent.run_bounded_agent(
            "Compare leave policies", initial if initial is not None else [chunk("a")],
            search, client, doc_filter="Policy", correlation_id="request",
        )

    return SimpleNamespace(module=bounded_agent, client=client, search=search, chunk=chunk, reply=reply, run=run)
