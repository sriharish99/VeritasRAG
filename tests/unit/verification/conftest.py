"""Offline verifier fixture with no generation-tokenizer download."""
import asyncio
import importlib
from unittest.mock import Mock

import pytest


@pytest.fixture
def verify(monkeypatch):
    # The verifier imports the refusal constant, not generation token-counting behavior.
    monkeypatch.setattr("tiktoken.get_encoding", Mock(return_value=Mock()))
    prompts = importlib.import_module("generation.prompts")
    from verification.citation_verifier import CitationVerifier

    def run(answer, evidence=None):
        texts = ["The policy credits 10 days in January and 10 days in July."] if evidence is None else evidence
        return asyncio.run(CitationVerifier().verify(
            answer_text=answer, evidence_texts=texts,
            evidence_chunk_ids=[f"chunk-{i}" for i in range(len(texts))],
            correlation_id="test-request", query="What is the entitlement?",
        ))

    return run, prompts.REFUSAL_PHRASE
