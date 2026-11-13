"""Offline pipeline fixtures with controlled token counts and model responses."""
import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from generation.schemas import GenerationResult


@pytest.fixture
def modules(monkeypatch):
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda text, **kwargs: list(text)
    monkeypatch.setattr("tiktoken.get_encoding", Mock(return_value=tokenizer))
    names = {
        "graph": "pipeline.graph", "rewrite": "pipeline.nodes.query_rewrite_node",
        "repair": "pipeline.nodes.repair_node", "response": "pipeline.nodes.response_node",
        "verification": "pipeline.nodes.verification_node", "cache_node": "pipeline.nodes.cache_node",
        "calibration": "pipeline.nodes.calibration_node", "router": "pipeline.router",
        "router_node": "pipeline.nodes.router_node", "cache": "pipeline.cache",
    }
    loaded = {key: importlib.import_module(name) for key, name in names.items()}
    for module in loaded.values():
        if hasattr(module, "_TOKENIZER"):
            monkeypatch.setattr(module, "_TOKENIZER", tokenizer)
    return SimpleNamespace(**loaded)


@pytest.fixture
def run_node():
    return lambda node, state: asyncio.run(node(state))


@pytest.fixture
def draft():
    return GenerationResult(
        answer="The entitlement applies [1].", citations=[], model_used="test-model",
        generation_time_ms=1, prompt_tokens=10, completion_tokens=5,
        evidence_texts=["policy text"], evidence_chunk_ids=["chunk-1"],
    )
