"""Protect transmission screening, exact evidence alignment and fallback paths."""
import pytest

from config.constants import FALLBACK_MESSAGE
from generation.schemas import Citation, renumber_citations


def test_cloud_screens_question_without_exemptions_and_retains_included_copies(generator_setup, chunks):
    setup = generator_setup
    result = setup.generator.generate("Alice asks", chunks, correlation_id="request")
    setup.cloud.assert_called_once()
    setup.local.assert_not_called()
    setup.screen.assert_called_once_with(
        query="", chunks=[chunk.text for chunk in chunks], correlation_id="request", allowlist=frozenset({"HR"}),
    )
    setup.redact.assert_called_once_with("Alice asks", correlation_id="request", source="query", allowlist=frozenset())
    setup.build.assert_called_once_with(
        query="screened question", chunk_texts=["[PERSON] receives leave.", "second excerpt"], use_local=False,
    )
    assert result.evidence_chunk_ids == ["chunk-1"]
    assert result.evidence_texts == ["[PERSON] receives leave."]
    assert result.citations[0].excerpt == "Alice receives leave."
    assert result.prompt_tokens == 100 and result.completion_tokens == 20
    assert not result.fallback and chunks[0].text.endswith("Alice receives leave.")


def test_local_uses_original_text_and_reports_invalid_and_truncated_draft(generator_setup, chunks):
    setup = generator_setup
    setup.client.complete.return_value = ("Incomplete [2]", 80, 1024, True)
    result = setup.generator.generate("leave?", chunks, use_local=True)
    setup.local.assert_called_once()
    setup.cloud.assert_not_called()
    setup.screen.assert_not_called()
    setup.redact.assert_not_called()
    setup.build.assert_called_once_with(query="leave?", chunk_texts=[c.text for c in chunks], use_local=True)
    assert result.truncated and result.has_invalid_citations
    assert result.citations == [] and result.evidence_texts == [chunks[0].text]


@pytest.mark.parametrize("reason", ["no_chunks", "long_query", "budget_error", "no_included_evidence", "empty_output"])
def test_unusable_generation_falls_back_without_unnecessary_model_calls(generator_setup, chunks, reason):
    setup = generator_setup
    question = "x" * (setup.generator.MAX_QUERY_TOKENS + 1) if reason == "long_query" else "leave?"
    if reason == "budget_error":
        setup.build.side_effect = ValueError("cannot fit")
    elif reason == "no_included_evidence":
        setup.build.return_value = ([], 0)
    elif reason == "empty_output":
        setup.client.complete.return_value = (" ", 45, 10, False)
    result = setup.generator.generate(question, [] if reason == "no_chunks" else chunks, use_local=True)
    assert result.fallback and result.answer == FALLBACK_MESSAGE and result.citations == []
    if reason == "empty_output":
        assert (result.prompt_tokens, result.completion_tokens) == (45, 10)
    else:
        setup.client.complete.assert_not_called()
        assert result.prompt_tokens == result.completion_tokens == 0


@pytest.mark.parametrize("boundary", ["screening", "backend"])
def test_screening_or_backend_errors_propagate_without_unscreened_retry(generator_setup, chunks, boundary):
    setup = generator_setup
    failing = setup.screen if boundary == "screening" else setup.client.complete
    failing.side_effect = RuntimeError("unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        setup.generator.generate("leave?", chunks)
    setup.local.assert_not_called()
    if boundary == "screening":
        setup.client.complete.assert_not_called()
    else:
        assert setup.client.complete.call_count == 1


def test_citations_are_unique_bounded_and_mapped_to_source(generation_modules, chunks):
    citations, invalid = generation_modules.generator._extract_citations("Rule [2]. Again [2]. Bad [0] [3].", chunks)
    assert invalid and len(citations) == 1
    citation = citations[0]
    assert (citation.index, citation.chunk_id, citation.page_no) == (2, "chunk-2", 2)
    assert citation.doc_name == "Policy" and citation.section == "Leave"
    assert citation.excerpt == "Alice receives leave."


def test_display_renumbering_keeps_source_identity_without_mutating_citations():
    citations = [Citation(index=i, chunk_id=str(i), doc_name="Policy", section="Leave", page_no=i, excerpt="rule") for i in (2, 4, 5)]
    answer, displayed = renumber_citations("First [4]. Next [2]. Again [4].", citations)
    assert answer == "First [1]. Next [2]. Again [1]."
    assert [(c.index, c.chunk_id) for c in displayed] == [(1, "4"), (2, "2")]
    assert [c.index for c in citations] == [2, 4, 5]
