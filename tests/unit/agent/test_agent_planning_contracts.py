"""Protect bounded tool execution and coverage-oriented evidence selection."""
import pytest


def test_finish_interleaves_topics_deduplicates_and_rejects_unknown_ids(agent_setup):
    setup = agent_setup
    initial = [setup.chunk(identifier) for identifier in ("a", "b", "c", "d")]
    setup.client.chat.completions.create.return_value = setup.reply("finish_evidence", {"topics": [
        {"topic": "first", "chunk_ids": ["a", "b", "unknown"]},
        {"topic": "second", "chunk_ids": ["c", "a", "d"]},
        {"topic": "unsupported", "chunk_ids": []},
    ]})
    result = setup.run(initial)
    assert result.stop_reason == "finish"
    assert [chunk.chunk_id for chunk in result.selected_chunks] == ["a", "c", "b", "d"]
    assert result.planning_calls == 1 and result.search_calls == 0 and result.planning_tokens == 20
    setup.search.assert_not_called()


def test_focused_search_preserves_scope_and_can_select_new_full_evidence(agent_setup):
    setup = agent_setup
    found = setup.chunk("b")
    setup.search.return_value = [found]
    setup.client.chat.completions.create.side_effect = [
        setup.reply("search_policy", {"query": "paternity eligibility", "k": 3, "doc_filter": "Other"}),
        setup.reply("finish_evidence", {"topics": [{"topic": "paternity", "chunk_ids": ["b"]}]}),
    ]
    result = setup.run()
    setup.search.assert_called_once_with("paternity eligibility", 3, "Policy")
    assert result.selected_chunks == [found] and result.search_calls == 1
    assert result.planning_tokens == 40
    assert result.tool_calls_log[0]["result_chunk_ids"] == ["b"]


def test_search_limit_removes_search_tool_and_blocks_third_execution(agent_setup):
    setup = agent_setup
    setup.search.side_effect = [[setup.chunk("b")], [setup.chunk("c")]]
    setup.client.chat.completions.create.side_effect = [
        setup.reply("search_policy", {"query": "first"}),
        setup.reply("search_policy", {"query": "second"}),
        setup.reply("search_policy", {"query": "forbidden third"}),
    ]
    result = setup.run([setup.chunk("a"), setup.chunk("d")])
    assert result.stop_reason == "budget_exhausted"
    assert result.search_calls == setup.search.call_count == 2
    assert result.planning_calls == 3
    tools = setup.client.chat.completions.create.call_args.kwargs["tools"]
    assert {tool["function"]["name"] for tool in tools} == {"finish_evidence", "request_clarification"}
    assert [chunk.chunk_id for chunk in result.selected_chunks] == ["a", "b", "c", "d"]


@pytest.mark.parametrize("failure", ["invalid_k", "malformed_json", "multiple_tools", "truncated"])
def test_unusable_tool_output_stops_without_searching(agent_setup, failure):
    setup = agent_setup
    response = setup.reply("search_policy", {"query": "leave", "k": True if failure == "invalid_k" else 5})
    message = response.choices[0].message
    if failure == "malformed_json":
        message.tool_calls[0].function.arguments = "{invalid"
    elif failure == "multiple_tools":
        message.tool_calls *= 2
    elif failure == "truncated":
        response.choices[0].finish_reason = "length"
    setup.client.chat.completions.create.return_value = response
    result = setup.run()
    assert result.stop_reason == "budget_exhausted"
    assert [chunk.chunk_id for chunk in result.selected_chunks] == ["a"]
    setup.search.assert_not_called()
    assert setup.client.chat.completions.create.call_count == 1


def test_unknown_only_selection_falls_back_to_accumulated_evidence(agent_setup):
    setup = agent_setup
    setup.client.chat.completions.create.return_value = setup.reply("finish_evidence", {
        "topics": [{"topic": "leave", "chunk_ids": ["invented"]}],
    })
    result = setup.run()
    assert result.stop_reason == "budget_exhausted"
    assert [chunk.chunk_id for chunk in result.selected_chunks] == ["a"]


def test_clarification_returns_question_without_additional_search(agent_setup):
    setup = agent_setup
    setup.client.chat.completions.create.return_value = setup.reply("request_clarification", {
        "question": "Which employee category?", "missing_slots": ["employee category"],
    })
    result = setup.run()
    assert result.needs_clarification and result.stop_reason == "clarification"
    assert result.clarification_question == "Which employee category?"
    setup.search.assert_not_called()


@pytest.mark.parametrize("stage", ["initial", "search_result"])
def test_screening_failure_never_sends_unscreened_next_request(agent_setup, monkeypatch, stage):
    setup = agent_setup
    def screen(text, **kwargs):
        if kwargs["source"] == ("agent_query" if stage == "initial" else "agent_evidence"):
            raise RuntimeError("screening unavailable")
        return text, []
    monkeypatch.setattr(setup.module, "redact", screen)
    setup.search.return_value = [setup.chunk("b")]
    setup.client.chat.completions.create.return_value = setup.reply("search_policy", {"query": "leave"})
    result = setup.run()
    assert result.stop_reason == "error"
    assert setup.client.chat.completions.create.call_count == (0 if stage == "initial" else 1)


def test_provider_failure_keeps_initial_evidence(agent_setup):
    setup = agent_setup
    setup.client.chat.completions.create.side_effect = RuntimeError("provider unavailable")
    result = setup.run()
    assert result.stop_reason == "error" and result.planning_calls == 1
    assert [chunk.chunk_id for chunk in result.selected_chunks] == ["a"]


def test_prompt_size_guard_stops_before_cloud_call(agent_setup, monkeypatch):
    setup = agent_setup
    monkeypatch.setattr(setup.module, "_TOTAL_PROMPT_BUDGET_CHARS", 1)
    result = setup.run()
    assert result.stop_reason == "budget_exhausted" and result.planning_calls == 0
    setup.client.chat.completions.create.assert_not_called()
