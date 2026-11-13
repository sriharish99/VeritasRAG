"""Small evidence fixtures; service and model boundaries are mocked by each test."""
import importlib
from unittest.mock import Mock

import pytest

from retrieval.schemas import RetrievedChunk


@pytest.fixture
def make_chunk():
    def create(chunk_id="a", **overrides):
        fields = dict(
            chunk_id=chunk_id, doc_id="revision", doc_name="Policy", section="Leave",
            page_no=3, text="[Source]\nLeave entitlement is 15 days.",
            contextual_header="[Source]",
        )
        fields.update(overrides)
        return RetrievedChunk(**fields)
    return create


@pytest.fixture
def pipeline(monkeypatch):
    # Signal wiring is tested independently of the production tokenizer's vocabulary.
    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 2, 3]
    monkeypatch.setattr("tiktoken.get_encoding", Mock(return_value=tokenizer))
    module = importlib.import_module("retrieval.pipeline")
    monkeypatch.setattr(module, "_TOKENIZER", tokenizer)
    return module
