"""Keep automated tests independent of external tracing services."""
import pytest
from langsmith import tracing_context


@pytest.fixture(autouse=True)
def disable_external_tracing(monkeypatch):
    for name in (
        "LANGSMITH_TRACING", "LANGSMITH_TRACING_V2",
        "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2",
    ):
        monkeypatch.setenv(name, "false")
    with tracing_context(enabled=False):
        yield
