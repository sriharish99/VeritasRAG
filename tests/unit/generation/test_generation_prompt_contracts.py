"""Protect complete-chunk selection and total-input budget behavior."""
import pytest


def test_evidence_keeps_complete_ranked_prefix_and_uses_backend_budget(generation_modules, monkeypatch):
    prompts = generation_modules.prompts
    monkeypatch.setattr(prompts, "CONTEXT_BUDGET_LOCAL", 8)
    monkeypatch.setattr(prompts, "CONTEXT_BUDGET_CLOUD", 20)
    texts = ["abc", "too large to fit", "x"]
    assert prompts.build_evidence_block(texts, use_local=True) == ("[1] abc", 1)
    assert prompts.build_evidence_block(["abc", "def"], use_local=False) == ("[1] abc\n\n[2] def", 2)
    assert prompts.build_evidence_block(["first chunk is too large", "x"], use_local=True) == ("", 0)


def test_total_budget_drops_trailing_evidence_without_changing_question(generation_modules, monkeypatch):
    prompts = generation_modules.prompts
    monkeypatch.setattr(prompts, "_SYSTEM_PROMPT", "Policy only.")
    one_chunk, _ = prompts.build_prompt("leave?", ["first"])
    limit = prompts._count_message_tokens(one_chunk)
    monkeypatch.setattr(prompts, "TOTAL_PROMPT_BUDGET_CLOUD", limit)
    messages, included = prompts.build_prompt("leave?", ["first", "second"])
    assert included == 1 and messages == one_chunk
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[1]["content"].endswith("Question: leave?")
    assert prompts._count_message_tokens(messages) <= limit


def test_question_that_cannot_fit_raises_instead_of_silent_truncation(generation_modules, monkeypatch):
    prompts = generation_modules.prompts
    monkeypatch.setattr(prompts, "TOTAL_PROMPT_BUDGET_LOCAL", 1)
    with pytest.raises(ValueError, match="cannot fit"):
        prompts.build_prompt("leave?", ["evidence"], use_local=True)
