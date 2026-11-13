"""Offline fixtures for generation contracts, independent of model quality."""
import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from retrieval.schemas import RetrievedChunk


@pytest.fixture
def generation_modules(monkeypatch):
    # Character counts make budget boundaries deterministic without tokenizer downloads.
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda text, **kwargs: list(text)
    monkeypatch.setattr("tiktoken.get_encoding", Mock(return_value=tokenizer))
    prompts = importlib.import_module("generation.prompts")
    generator = importlib.import_module("generation.generator")
    monkeypatch.setattr(prompts, "_TOKENIZER", tokenizer)
    monkeypatch.setattr(generator, "_TOKENIZER", tokenizer)
    return SimpleNamespace(prompts=prompts, generator=generator)


@pytest.fixture
def chunks():
    return [RetrievedChunk(
        chunk_id=f"chunk-{i}", doc_id="revision", doc_name="Policy", section="Leave",
        page_no=i, text=f"[Source {i}]\nAlice receives leave.", contextual_header=f"[Source {i}]",
    ) for i in (1, 2)]


@pytest.fixture
def generator_setup(generation_modules, monkeypatch):
    generator = generation_modules.generator
    client = Mock(model_name="selected-model")
    client.complete.return_value = ("Entitlement applies [1].", 100, 20, False)
    local, cloud = Mock(return_value=client), Mock(return_value=client)
    monkeypatch.setattr(generator, "OllamaClient", local)
    monkeypatch.setattr(generator, "GroqClient", cloud)
    monkeypatch.setattr(generator, "get_settings", lambda: SimpleNamespace(pii_contact_allowlist=["HR"]))
    build = Mock(return_value=([{"role": "user", "content": "bounded prompt"}], 1))
    monkeypatch.setattr(generator, "build_prompt", build)
    screen = Mock(return_value=SimpleNamespace(redacted_chunks=["[PERSON] receives leave.", "second excerpt"]))
    redact = Mock(return_value=("screened question", []))
    monkeypatch.setattr(generator, "screen_transmission", screen)
    monkeypatch.setattr(generator, "redact", redact)
    return SimpleNamespace(
        generator=generator, client=client, build=build, screen=screen,
        redact=redact, local=local, cloud=cloud,
    )
