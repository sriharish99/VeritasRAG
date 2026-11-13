"""Exercise service boundaries with controlled responses, not live inference."""
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import httpx
import pytest

from ingestion import embedder
from ingestion.parsers import pymupdf_parser as pdf


@pytest.mark.parametrize("failure", ["timeout", "server"])
def test_embedding_retries_transient_failures_and_preserves_request(monkeypatch, failure):
    request = httpx.Request("POST", "http://local/api/embeddings")
    error = httpx.ReadTimeout("slow", request=request) if failure == "timeout" else httpx.Response(500, request=request)
    vector = [0.1] * 768
    post = Mock(side_effect=[error, httpx.Response(200, json={"embedding": vector}, request=request)])
    sleep = Mock()
    monkeypatch.setattr(embedder, "get_settings", lambda: SimpleNamespace(ollama_base_url="http://local"))
    monkeypatch.setattr(embedder.httpx, "post", post)
    monkeypatch.setattr(embedder.time, "sleep", sleep)
    assert embedder.embed_text("policy text") == vector
    assert post.call_count == 2
    assert post.call_args.kwargs["json"] == {"model": "nomic-embed-text", "prompt": "policy text"}
    sleep.assert_called_once_with(1.0)


@pytest.mark.parametrize("status,body", [(400, {}), (200, {}), (200, {"embedding": [0.1]})])
def test_embedding_rejects_client_errors_and_malformed_vectors(monkeypatch, status, body):
    response = httpx.Response(status, json=body, request=httpx.Request("POST", "http://local"))
    post = Mock(return_value=response)
    monkeypatch.setattr(embedder, "get_settings", lambda: SimpleNamespace(ollama_base_url="http://local"))
    monkeypatch.setattr(embedder.httpx, "post", post)
    with pytest.raises(RuntimeError):
        embedder.embed_text("policy text")
    assert post.call_count == 1


def test_embedding_stops_after_three_failed_attempts(monkeypatch):
    post = Mock(side_effect=httpx.ConnectError("offline"))
    monkeypatch.setattr(embedder, "get_settings", lambda: SimpleNamespace(ollama_base_url="http://local"))
    monkeypatch.setattr(embedder.httpx, "post", post)
    monkeypatch.setattr(embedder.time, "sleep", Mock())
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        embedder.embed_batch(["first", "second"])
    assert post.call_count == 3


def test_pdf_parser_preserves_page_numbers_and_escapes_source_hashes(tmp_path, monkeypatch):
    path = tmp_path / "policy.pdf"
    path.touch()
    page = Mock()
    page.get_text.return_value = {"blocks": [{"type": 0, "lines": [{"spans": [
        {"text": "# Not "}, {"text": "reimbursable."},
    ]}]}]}
    document = MagicMock()
    document.__enter__.return_value = document
    document.__getitem__.return_value = page
    document.to_markdown.return_value = [
        {"text": " ", "metadata": {"page_number": 1}},
        {"text": "## ALLOWANCES\n# Not reimbursable.\n", "metadata": {"page_number": 2}},
    ]
    monkeypatch.setattr(pdf.pymupdf, "open", Mock(return_value=document))
    monkeypatch.setattr(pdf.pymupdf, "use_layout", Mock())
    pages = pdf.PyMuPDFParser().parse(str(path))
    assert len(pages) == 1 and pages[0].page_no == 2
    assert pages[0].text == "## ALLOWANCES\n\\# Not reimbursable.\n"
    document.to_markdown.assert_called_once_with(page_chunks=True, use_ocr=False)
