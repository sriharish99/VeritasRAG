"""Offline checks for scoring inputs, abstention handling and paired reports."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from evaluation.ragas_evaluator import (
    _compare, _fixed_score, _load_inference, _record, _sample_values, _summary,
)


def inference_row(**updates):
    row = {
        "id": "q_001", "question": "How much leave?", "ground_truth": "Ten days.",
        "required_facts": ["Ten days."], "expected_behavior": "answer",
        "answer": "Ten days [1].", "verify_verdict": "pass",
        "retrieval_contexts": ["Retrieved candidate", "Another candidate"],
        "generation_contexts": ["Ten days."], "evidence_chunk_ids": ["chunk_1"],
    }
    row.update(updates)
    return row


def scored_row(key, score):
    row = _record(inference_row(id=key))
    row["status"] = "complete"
    row["scores"] = {"faithfulness": {"value": score, "status": "scored"}}
    return row


class EvaluatorTests(unittest.TestCase):
    def test_execution_error_is_excluded(self):
        self.assertEqual(_record(inference_row(error="quota"))["status"], "excluded")

    def test_abstention_is_not_dropped_from_answer_coverage(self):
        row = inference_row(fallback=True, answer="Contact HR.")
        self.assertEqual(_fixed_score(row, "required_fact_coverage")[0], 0)
        self.assertIsNone(_fixed_score(row, "faithfulness")[0])

    def test_faithfulness_uses_exact_generation_evidence(self):
        row = inference_row(answer=(
            "Ten days [1]. No information was found about salary in the available excerpts."
        ))
        sample = _sample_values(row, "faithfulness", lambda text: text)
        self.assertEqual(sample["retrieved_contexts"], ["Ten days."])
        self.assertNotIn("[1]", sample["response"])
        self.assertNotIn("No information", sample["response"])

    def test_follow_up_uses_reviewed_question(self):
        row = inference_row(expected_standalone_question="How much annual leave?")
        self.assertEqual(
            _sample_values(row, "context_recall", lambda text: text)["user_input"],
            "How much annual leave?",
        )

    def test_required_fact_coverage_attributes_facts_to_answer(self):
        sample = _sample_values(inference_row(), "required_fact_coverage", lambda text: text)
        self.assertEqual(sample["reference"], "Ten days.")
        self.assertEqual(sample["retrieved_contexts"], ["Ten days ."])

    def test_wrong_behavior_fails_without_judging(self):
        row = inference_row(expected_behavior="refuse")
        self.assertEqual(_fixed_score(row, "behavior_quality")[0], 0)

    def test_undefined_score_does_not_become_zero(self):
        row = scored_row("q_001", 0.8)
        undefined = scored_row("q_002", None)
        undefined["scores"]["faithfulness"]["status"] = "undefined"
        result = _summary([row, undefined])["answerable_metrics"]["faithfulness"]
        self.assertEqual(result["mean"], 0.8)
        self.assertEqual(result["n_scored"], 1)
        self.assertEqual(result["n_undefined"], 1)

    def test_comparison_uses_only_paired_ids(self):
        baseline = {
            "meta": {}, "source_config": {},
            "results": {"q_001": scored_row("q_001", 0.5), "q_002": scored_row("q_002", 1)},
        }
        candidate = deepcopy(baseline)
        candidate["results"] = {"q_001": scored_row("q_001", 0.75)}
        comparison = _compare(baseline, candidate)
        self.assertEqual(comparison["paired_ids"], ["q_001"])
        self.assertEqual(comparison["quality"]["faithfulness"]["mean_delta"], 0.25)
        self.assertEqual(comparison["baseline_only_ids"], ["q_002"])

    def test_different_judges_cannot_be_compared(self):
        left = {"meta": {"judge_model": "a"}, "source_config": {}, "results": {}}
        right = deepcopy(left)
        right["meta"]["judge_model"] = "b"
        with self.assertRaisesRegex(ValueError, "Judge configuration"):
            _compare(left, right)

    def test_incomplete_scoring_cannot_be_compared(self):
        report = {"meta": {}, "source_config": {}, "results": {"q_001": scored_row("q_001", 1)}}
        candidate = deepcopy(report)
        candidate["results"]["q_001"]["status"] = "error"
        with self.assertRaisesRegex(ValueError, "Finish scoring"):
            _compare(report, candidate)

    def test_duplicate_inference_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inference.json"
            path.write_text(json.dumps({"results": [inference_row(), inference_row()]}))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                _load_inference(path)


if __name__ == "__main__":
    unittest.main()
