"""Protect citation-gate verdicts without asserting semantic verification."""
import pytest

from config.constants import FALLBACK_MESSAGE


def test_cited_sentences_pass_with_multiple_available_excerpts(verify):
    run, _ = verify
    result = run("The first rule applies [1].\nThe second rule also applies [1][2].", ["first rule", "second rule"])
    assert result.verdict == "pass" and result.passed
    assert result.flagged_sentences == []


def test_one_uncited_sentence_fails_entire_answer_and_identifies_sentence(verify):
    run, _ = verify
    result = run("The entitlement applies [1]. Approval is required.")
    assert result.verdict == "fail" and not result.passed
    assert result.flagged_sentences == ["Approval is required."]


@pytest.mark.parametrize("marker", ["[0]", "[2]", "[5.3]"])
def test_unavailable_or_section_number_citations_do_not_satisfy_gate(verify, marker):
    run, _ = verify
    sentence = f"The entitlement applies {marker}."
    result = run(sentence)
    assert result.verdict == "fail" and result.flagged_sentences == [sentence]


def test_substantive_answer_without_evidence_fails(verify):
    run, _ = verify
    result = run("The entitlement applies [1].", [])
    assert result.verdict == "fail" and not result.passed


@pytest.mark.parametrize("kind", ["empty", "refusal", "fallback"])
def test_empty_or_recognized_refusal_is_neutral_not_factual_pass(verify, kind):
    run, refusal = verify
    answer = {"empty": " \n", "refusal": refusal, "fallback": FALLBACK_MESSAGE}[kind]
    result = run(answer, [])
    assert result.verdict == "neutral" and result.passed
    assert result.flagged_sentences == []


def test_missing_evidence_notices_alone_are_neutral(verify):
    run, _ = verify
    result = run("No information was found about paternity leave in the available excerpts.")
    assert result.verdict == "neutral" and result.passed


def test_supported_answer_with_prescribed_missing_notice_can_pass(verify):
    run, _ = verify
    result = run(
        "The annual credit is 20 days [1].\n"
        "No information was found about maternity leave in the available excerpts."
    )
    assert result.verdict == "pass" and result.flagged_sentences == []


def test_arbitrary_uncited_missing_information_text_is_not_exempt(verify):
    run, _ = verify
    result = run("There is no information about maternity leave.")
    assert result.verdict == "fail" and not result.passed


def test_abbreviations_and_decimals_do_not_create_uncited_fragments(verify):
    run, _ = verify
    result = run("The Ph.D. allowance is Rs. 30,000 [1].\nThe rate is 2.5 percent [1].")
    assert result.verdict == "pass" and result.flagged_sentences == []


def test_numeric_values_are_not_checked_for_literal_occurrence(verify):
    run, _ = verify
    # The gate accepts citation structure; it neither validates nor rejects arithmetic.
    result = run("The annual total is 20 days [1].")
    assert result.verdict == "pass" and result.passed
