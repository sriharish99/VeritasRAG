"""Check request configuration and backend usage/termination mapping offline."""
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from generation.clients import groq_client, ollama_client


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_groq_override_usage_and_output_limit_mapping(monkeypatch, finish_reason):
    sdk = Mock()
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Answer [1]."), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=12),
    )
    monkeypatch.setattr(groq_client, "_get_groq", lambda: sdk)
    messages = [{"role": "user", "content": "question"}]
    client = groq_client.GroqClient(model="cloud-test")
    assert client.complete(messages) == ("Answer [1].", 50, 12, finish_reason == "length")
    sdk.chat.completions.create.assert_called_once_with(
        model="cloud-test", messages=messages, max_tokens=2048, temperature=0.0, timeout=30.0,
    )


@pytest.mark.parametrize("done_reason", ["stop", "length"])
def test_ollama_uses_configured_model_context_and_usage(monkeypatch, done_reason):
    monkeypatch.setattr(ollama_client, "get_settings", lambda: SimpleNamespace(ollama_model="local-test", ollama_base_url="http://local"))
    response = httpx.Response(200, request=httpx.Request("POST", "http://local/api/chat"), json={
        "message": {"content": "Answer [1]."}, "prompt_eval_count": 40,
        "eval_count": 10, "done_reason": done_reason,
    })
    post = Mock(return_value=response)
    monkeypatch.setattr(ollama_client.httpx, "post", post)
    messages = [{"role": "user", "content": "question"}]
    client = ollama_client.OllamaClient()
    assert client.model_name == "local-test"
    assert client.complete(messages) == ("Answer [1].", 40, 10, done_reason == "length")
    post.assert_called_once_with("http://local/api/chat", json={
        "model": "local-test", "messages": messages, "stream": False,
        "options": {"temperature": 0.0, "num_predict": 1024, "num_ctx": 8192},
    }, timeout=120.0)
