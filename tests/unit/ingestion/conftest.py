"""Isolated ingestion fixtures with no services or model downloads."""
import importlib
from unittest.mock import Mock

import pytest

from ingestion.schemas import DocumentChunk


@pytest.fixture
def make_chunk():
    def create(chunk_id="chunk-1", doc_name="Policy", doc_id="revision-1", text="leave entitlement"):
        return DocumentChunk(
            chunk_id=chunk_id, doc_name=doc_name, doc_id=doc_id, text=text,
            section="Leave", page_no=3, contextual_header="source context",
        )
    return create


@pytest.fixture
def chunker(monkeypatch, tmp_path):
    # A tiny local tokenizer exercises splitting without downloading model assets.
    from tokenizers import Tokenizer, models, pre_tokenizers
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    asset = tmp_path / "tokenizer.json"
    tokenizer.save(str(asset))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", Mock(return_value=str(asset)))
    module = importlib.import_module("ingestion.chunker")
    monkeypatch.setattr(module, "_nomic_tokenizer", tokenizer)
    return module
