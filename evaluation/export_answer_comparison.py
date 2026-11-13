"""Export reviewed references and saved answers for side-by-side reading.

Uses only local JSON files. Generated text is preserved, and questions outside
the agent run have a null agent answer. No generation or judging is performed.
"""
import argparse
import json
from pathlib import Path

_DIRECTORY = Path(__file__).resolve().parent


def _by_id(rows, label):
    """Index records without silently discarding duplicate question IDs."""
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate IDs in {label}.")
    return indexed


def build_comparison(dataset, standard, agent):
    """Join aligned references and completed executions in golden-dataset order."""
    golden = _by_id(dataset, "dataset")
    standard_rows = _by_id(standard["results"], "standard results")
    agent_rows = _by_id(agent["results"], "agent results")
    if standard_rows.keys() != golden.keys():
        raise ValueError("Standard results must contain every golden question exactly once.")
    if not agent_rows.keys() <= golden.keys():
        raise ValueError("Agent results contain IDs outside the golden dataset.")
    for label, rows in (("standard", standard_rows), ("agent", agent_rows)):
        for key, row in rows.items():
            if (row.get("error") or row.get("blocked") or row.get("support_only")
                    or not isinstance(row.get("answer"), str)):
                raise ValueError(f"{label} {key}: no completed answer is available.")
            if any(row.get(field) != golden[key][field]
                   for field in ("question", "ground_truth")):
                raise ValueError(f"{label} {key}: question or reference differs from the dataset.")
    return [
        {
            "id": row["id"],
            "question": row["question"],
            "ground_truth": row["ground_truth"],
            "standard_answer": standard_rows[row["id"]]["answer"],
            "agent_answer": agent_rows[row["id"]]["answer"]
            if row["id"] in agent_rows else None,
        }
        for row in dataset
    ]


def main():
    parser = argparse.ArgumentParser(description="Export golden, standard and agent answers.")
    parser.add_argument("--dataset", type=Path, default=_DIRECTORY / "golden_dataset_ablation_v2.json")
    parser.add_argument("--standard", type=Path, default=_DIRECTORY / "results/standard_cloud_v2_inference.json")
    parser.add_argument("--agent", type=Path, default=_DIRECTORY / "results/agent_cloud_v2_inference.json")
    parser.add_argument("--output", type=Path, default=_DIRECTORY / "results/answer_comparison_cloud_v2.json")
    args = parser.parse_args()
    inputs = (args.dataset, args.standard, args.agent)
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("Output must not overwrite an input file.")
    comparison = build_comparison(*[
        json.loads(path.read_text(encoding="utf-8")) for path in inputs
    ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(comparison)} questions with "
          f"{sum(row['agent_answer'] is not None for row in comparison)} agent answers to {args.output}")


if __name__ == "__main__":
    main()
