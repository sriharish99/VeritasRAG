"""Protect bounded diagnostics and external-tracing configuration without network calls."""
from types import SimpleNamespace

import pytest

from observability.langsmith_tracer import setup_langsmith_tracing
from observability import langsmith_tracer
from observability.trace_store import QueryTrace, TraceStore


def make_trace(identifier):
    return QueryTrace(correlation_id=str(identifier), query="question", answer="answer", route="cloud", cache_hit=False)


@pytest.fixture
def tracing_environment(monkeypatch):
    # Inspect configuration writes without enabling tracing in the test process.
    environment = {}
    monkeypatch.setattr(langsmith_tracer, "os", SimpleNamespace(environ=environment))
    return environment


def test_trace_window_evicts_oldest_and_returns_recent_in_order():
    store = TraceStore()
    for i in range(store.MAX_TRACES + 2):
        store.add(make_trace(i))
    assert len(store.get_recent()) == store.MAX_TRACES
    assert store.get_recent()[0].correlation_id == "2"
    assert [trace.correlation_id for trace in store.get_recent(2)] == ["50", "51"]


def test_trace_mutable_defaults_are_independent_and_singleton_is_reused(monkeypatch):
    first, second = make_trace("first"), make_trace("second")
    first.retrieved_chunks.append({"chunk_id": "one"})
    first.latency_per_node["generation_0"] = 5
    assert second.retrieved_chunks == [] and second.latency_per_node == {}
    monkeypatch.setattr(TraceStore, "_instance", None)
    assert TraceStore.get() is TraceStore.get()


@pytest.mark.parametrize("key", ["", "your_langsmith_key_here"])
def test_missing_key_disables_inherited_tracing(tracing_environment, key):
    tracing_environment.update(LANGSMITH_TRACING="true", LANGSMITH_TRACING_V2="true")
    assert not setup_langsmith_tracing(SimpleNamespace(langsmith_api_key=key))
    assert tracing_environment["LANGSMITH_TRACING"] == tracing_environment["LANGSMITH_TRACING_V2"] == "false"


def test_key_enables_tracing_with_payloads_hidden_by_default(tracing_environment):
    assert setup_langsmith_tracing(SimpleNamespace(langsmith_api_key="test-placeholder", langsmith_project="test-project"))
    assert tracing_environment["LANGSMITH_TRACING"] == tracing_environment["LANGSMITH_TRACING_V2"] == "true"
    assert tracing_environment["LANGSMITH_API_KEY"] == "test-placeholder"
    assert tracing_environment["LANGSMITH_PROJECT"] == "test-project"
    assert tracing_environment["LANGSMITH_HIDE_INPUTS"] == tracing_environment["LANGSMITH_HIDE_OUTPUTS"] == "true"


def test_explicit_payload_visibility_is_preserved(tracing_environment):
    tracing_environment.update(LANGSMITH_HIDE_INPUTS="false", LANGCHAIN_HIDE_OUTPUTS="false")
    assert setup_langsmith_tracing(SimpleNamespace(langsmith_api_key="test-placeholder", langsmith_project="test"))
    assert tracing_environment["LANGSMITH_HIDE_INPUTS"] == tracing_environment["LANGSMITH_HIDE_OUTPUTS"] == "false"


def test_setup_error_disables_tracing_instead_of_interrupting_app(tracing_environment):
    assert not setup_langsmith_tracing(SimpleNamespace(langsmith_api_key="test-placeholder"))
    assert tracing_environment["LANGSMITH_TRACING"] == tracing_environment["LANGSMITH_TRACING_V2"] == "false"
