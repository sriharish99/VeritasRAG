# Evaluating VeritasRAG

A useful policy assistant must do more than produce a fluent answer. It needs to find the relevant policy, preserve its conditions and exceptions, answer the requested details, and recognize when the documents cannot answer the question.

VeritasRAG evaluates each of these separately. This helps explain whether an incomplete answer came from missing evidence or from generation, and whether additional agent searches improve the outcome.

This guide explains the evaluation design and how to run it. [RESULTS.md](RESULTS.md) presents the measured results.

## How evaluation works

Evaluation has two stages:

1. **Generate answers.** Run the golden questions through the application pipeline and save each answer, the retrieved evidence, the evidence actually supplied to generation, and operational measurements.
2. **Score saved answers.** Use RAGAS and a cloud LLM judge to compare those answers with reviewed references and evidence. Save per-question scores and aggregate results.

```mermaid
flowchart LR
    D[Golden questions] --> P[VeritasRAG pipeline]
    P --> A[Saved answers and evidence]
    A --> E[RAGAS evaluator]
    R[Reviewed references and required facts] --> E
    E --> S[Scores and explanations]
```

Keeping these stages separate makes an experiment reproducible: the same saved answers can be assessed without another retrieval or generation run. The evaluator measures the application output as recorded, including omissions and existing redactions.

The inference runner invokes the compiled [pipeline graph](../pipeline/README.md#follow-a-request-through-the-system) directly. This benchmark measures the RAG workflow; HTTP permissions and UI interactions are checked separately rather than being exercised by these questions.

## The golden dataset

The dataset was built specifically for VeritasRAG using the **IIMA HR Policy Manual 2023**. An LLM drafted questions, reference answers, required facts and supporting excerpts. These were then reviewed against the source PDF, with attention to amounts, eligibility conditions, exceptions and page references.

The main benchmark, [golden_dataset_ablation_v2.json](golden_dataset_ablation_v2.json), contains **60 questions**:

| Question type | Count | What it exercises |
|---|---:|---|
| Factual | 40 | Entitlements, amounts, deadlines, eligibility and policy conditions |
| Comparison | 8 | Distinguishing related policies and comparing their provisions |
| Multi-section | 8 | Combining evidence from different sections, including tables |
| Unanswerable | 4 | Declining to invent personal or unavailable information |

Six two-turn conversations are included within these categories. They test whether follow-up rewriting resolves references to an earlier topic. Overall, 56 questions expect an answer and four expect a refusal.

A separate [30-question regression dataset](golden_dataset_ci_v2.json) is available for checks on later versions. The results reported here use the 60-question development benchmark.

### What makes a question evaluable?

Each question includes three complementary annotations:

- **Reference answer (`ground_truth`):** a reviewed description of the correct response.
- **Required facts (`required_facts`):** the details that a complete answer should cover.
- **Supporting evidence (`reference_contexts`):** quoted policy passages with document, PDF page, section and clause information.

For example, a leave question may require both the entitlement amount and an eligibility condition. An answer that supplies the amount correctly can still be incomplete. Required facts make that distinction measurable.

Conversation fields identify the parent turn and its order. Where appropriate, a reviewed standalone question records the intended meaning of a follow-up. PDF pages use one-based physical positions, which can differ from the printed page labels.

The runner checks IDs, record structure and conversation links before generation. Source review establishes the reference content; structural validation checks that the scripts can use it consistently.

## What the metrics mean

The evaluator produces five quality scores between 0 and 1. Each answers a different question.

| Metric | Question it answers | How it is measured |
|---|---|---|
| **Context precision** | Is useful evidence ranked near the top? | The judge labels each retrieved passage's usefulness for the reference answer; RAGAS calculates ranked average precision. |
| **Context recall** | Did retrieval find evidence for the expected answer? | The judge checks which reference-answer claims are supported by the retrieved passages. |
| **Faithfulness** | Is the generated answer supported by the evidence it received? | RAGAS extracts answer claims and checks support against the exact generation evidence. |
| **Factual correctness F1** | How well does the answer agree with the reviewed reference? | RAGAS compares claims in both directions, balancing claim precision and recall. |
| **Required-fact coverage** | Did the answer include the requested details? | The judge checks the annotated required facts against the generated answer. |

Consider an answer that gives a correct leave amount but omits a requested eligibility condition. It can have high faithfulness because its stated claim is supported, while receiving lower coverage. If the eligibility condition never appeared in the retrieved evidence, context recall helps locate the problem earlier in the pipeline.

For multi-topic questions, a passage is useful when it directly supports **any relevant part** of the reference answer. It does not need to answer every topic on its own. Section headings and passing mentions without supporting facts do not qualify. This interpretation is explicit in the context-precision judging instruction; the RAGAS formula is unchanged.

Ranked average precision rewards the positions of useful passages. A score of 1 can occur when useful passages appear first and unrelated passages follow. It is therefore different from conventional Precision@K. Context recall similarly measures reference-claim coverage rather than recall over a fully labelled set of relevant chunks.

### Refusals and conversational behavior

The evaluator also measures **behavior match**: whether the application answered, refused or requested clarification as expected. Expected refusals and clarifications receive a separate binary quality judgment. Their purpose differs from producing a factual policy answer, so they are reported separately.

For an answerable question that receives a refusal, correctness and required-fact coverage are zero. Faithfulness is undefined because there is no substantive policy answer to assess; retrieval metrics still show whether useful evidence was available.

The current benchmark assesses refusal behavior through four cases. Clarification is supported by the evaluator, but is not represented by labelled cases in this dataset.

## What is saved and sent to the judge

The inference runner preserves the dataset annotations alongside each answer. The evaluator reads these saved references, so scoring remains tied to the dataset version used during generation.

Two evidence fields serve different purposes:

| Field | Used for |
|---|---|
| `retrieval_contexts` | Assessing the ordered retrieval candidates, or the agent's final selected/accumulated candidates |
| `generation_contexts` | Assessing support from the evidence actually included in the final recorded generation result |

A retrieved candidate may be excluded by the prompt budget. Keeping both fields makes that difference visible. Chunk IDs, citations, routing, retries, agent-tool activity and cloud usage are also saved.

Before semantic scoring, citation markers are removed. Prescribed missing-evidence notices remain visible to correctness and coverage scoring, while faithfulness examines the substantive claims. Follow-ups use their reviewed standalone question when available, preserving the intended question even if the application's rewrite was imperfect.

### PII screening

Application PII shielding is part of the system being evaluated. Its saved redactions remain visible in answers and evidence.

The evaluator can additionally screen judge-bound data. This is enabled by default. For this reviewed public-policy benchmark, `--no-pii-screening` preserves policy terminology in the reference material and avoids applying another transformation to saved results. The flag neither disables application shielding nor restores previously redacted text. Other datasets should be reviewed before using it.

## Experiments and comparison

The standard benchmark runs all 60 questions. The bounded agent comparison uses the same **16 comparison and multi-section questions** already answered by standard mode.

When an agent question depends on a preceding conversation turn, the runner replays the standard baseline exchange as support. In this subset, `q_022` supplies history for `q_023`; it is not an additional scored agent question. This keeps the prerequisite history consistent.

| Configuration | Rewriter | Execution mode |
|---|---|---|
| `cloud_rewrite_no_cache` | Cloud | Standard |
| `local_rewrite_no_cache` | Local | Standard |
| `agent_cloud_rewrite_no_cache` | Cloud | Agent |

These configurations select the rewrite backend and mode. Standard answer generation still follows application routing. The recorded cloud-only runs use `ROUTING_TOP1 = 1.0` in `config/constants.py`, which prevents the local-generation condition from passing. Agent generation also uses cloud. This override must be included in the backend image when reproducing the recorded setup.

Semantic answer-cache reads and writes are bypassed, and fresh conversations are created for each new run. Existing caches and previous application chats do not supply answers to the benchmark.

The comparison script pairs matching question IDs and checks compatible dataset, corpus, source and judge settings. It compares standard and agent performance on the same questions, rather than comparing a 60-question average with a 16-question average.

## Running the evaluation

Run commands from the project root. Docker Desktop and configured cloud credentials in `.env` are required. Pacing values below assume an account that supports them.

| Stage | Additional requirements |
|---|---|
| Generate answers | Ingested document registered as `IIMA_2023_HR_Policy`, Qdrant, SQLite, saved BM25 index and host Ollama |
| Score saved answers | Inference JSON; Qdrant and Ollama are not required |
| Validate input or compare reports | Saved files only; no model calls |

Build and start the application after application-code or dependency changes:

```powershell
docker compose up --build -d
```

This starts Qdrant, the API and the UI in the background. The optional Compose `evaluation` service reuses the backend image and mounts the evaluation folder. Changes to evaluation scripts or datasets are available without rebuilding. Once the document is ingested and its indexes are ready, stop API/UI to free memory during generation while keeping Qdrant and host Ollama running:

```powershell
docker compose stop fastapi-backend streamlit-ui
```

Existing data, indexes, caches and logs can remain in place.

### 1. Generate standard answers

```powershell
docker compose --profile evaluation run --rm evaluation python evaluation/ablation_runner.py --config cloud_rewrite_no_cache --run-id standard_cloud_v2 --cloud-rpm 60 --cloud-tpm 100000
```

The default dataset is `golden_dataset_ablation_v2.json`. `--dataset` selects another dataset; `--ids` selects specific questions and their required parents.

### 2. Validate and score saved answers

Validate the input without judge calls:

```powershell
docker compose --profile evaluation run --rm evaluation python evaluation/ragas_evaluator.py --results evaluation/results/standard_cloud_v2_inference.json --no-pii-screening --dry-run
```

A small pilot can use its own report:

```powershell
docker compose --profile evaluation run --rm evaluation python evaluation/ragas_evaluator.py --results evaluation/results/standard_cloud_v2_inference.json --ids q_006 q_026 --output evaluation/results/smoke_evaluation.json --no-pii-screening --judge-max-tokens 4096 --cloud-rpm 60 --cloud-tpm 100000
```

Score the full run:

```powershell
docker compose --profile evaluation run --rm evaluation python evaluation/ragas_evaluator.py --results evaluation/results/standard_cloud_v2_inference.json --output evaluation/results/standard_cloud_v2_evaluation.json --no-pii-screening --judge-max-tokens 4096 --cloud-rpm 60 --cloud-tpm 100000
```

### 3. Generate and score agent answers

```powershell
docker compose --profile evaluation run --rm evaluation python evaluation/ablation_runner.py --config agent_cloud_rewrite_no_cache --baseline-results evaluation/results/standard_cloud_v2_inference.json --run-id agent_cloud_v2 --cloud-rpm 60 --cloud-tpm 100000

docker compose --profile evaluation run --rm evaluation python evaluation/ragas_evaluator.py --results evaluation/results/agent_cloud_v2_inference.json --output evaluation/results/agent_cloud_v2_evaluation.json --no-pii-screening --judge-max-tokens 4096 --cloud-rpm 60 --cloud-tpm 100000
```

### 4. Compare completed reports

```powershell
docker compose --profile evaluation run --rm evaluation python evaluation/ragas_evaluator.py --compare evaluation/results/standard_cloud_v2_evaluation.json evaluation/results/agent_cloud_v2_evaluation.json --output evaluation/results/standard_vs_agent_cloud_v2.json
```

### 5. Export answers for side-by-side reading

The answer exporter joins the golden dataset with the two saved inference files. It writes one record per question with `id`, `question`, `ground_truth`, `standard_answer` and `agent_answer`. The reference answer comes from the golden dataset. Generated text, including citations and existing redactions, is preserved. `agent_answer` is `null` for questions outside the agent run.

```powershell
docker compose --profile evaluation run --rm evaluation python evaluation/export_answer_comparison.py
```

The default output is [results/answer_comparison_cloud_v2.json](results/answer_comparison_cloud_v2.json), containing all 60 questions and 16 agent answers. The recorded benchmark also has a [readable Markdown comparison](results/answer_comparison_cloud_v2.md#question-index) with links to each question. The exporter writes JSON only; it does not regenerate that Markdown document. This export is entirely offline. `--dataset`, `--standard`, `--agent` and `--output` select different inputs or a destination.

Completed artifacts can be inspected directly. For a new experiment, choose new run IDs and output filenames. To continue an interrupted run, repeat its command with `--resume`.

## Outputs, resource control and recovery

Inference produces a checkpoint and an inference JSON. Scoring produces a JSON report and CSV. Reports include individual metrics, aggregate means, scored/undefined/error counts, model settings and provenance hashes. `judge_diagnostics` records completion status and token usage; context precision also retains verdicts and explanations.

The same cloud rate limiter serves generation and judging. It serializes calls, estimates prompt/output token reservations and paces RPM/TPM using a rolling window. Provider usage is recorded, and HTTP 429 responses receive bounded retries. Daily quotas and usage from other processes remain governed by the provider. `--cloud-rpm` and `--cloud-tpm` should match the available account capacity.

Generation resume retains completed conversation groups and restarts incomplete groups with fresh history. Scoring resume skips saved metrics and continues failed or unfinished work. Judge errors are kept separate from zero quality scores. The JSON is saved through a temporary file and replacement; if a file lock prevents saving, preserve the checkpoint, close the locking application and resume.

Resume checks require compatible inputs and code. Comparison checks also require matching judge settings. RPM/TPM pacing can change without changing the scoring configuration. Keep the same judge model, output allowance, rubric and PII setting across compared reports.

## Design trade-offs

The metrics use RAGAS 0.2.6 and a cloud judge, without a separate embedding service or local NLI model. The default judge is the configured cloud generation model; `--judge-model` supports an alternative. The recorded runs use a 4,096-token allowance, selected through `--judge-max-tokens`; the CLI default is 2,048.

Model-based judging assesses paraphrases and policy claims more flexibly than exact text matching. It also introduces judgment variability, especially when claims are decomposed differently or reference answers contain additional qualifications. Scores are interpreted together with per-question answers and evidence. Temperature zero improves consistency but does not guarantee identical judgments.

The dataset provides a focused view of this project's policy workload. Its value is in reviewed references, reproducible runs and visible failure cases. The [results report](RESULTS.md) distinguishes measured strengths, mode trade-offs and the scope of the conclusions.

## File reference

| File | Role |
|---|---|
| [`experiment_configs.py`](experiment_configs.py) | Dataset record contract, named configurations and cache bypass |
| [`ablation_runner.py`](ablation_runner.py) | Application execution, usage capture and inference checkpoints |
| [`cloud_rate_limit.py`](cloud_rate_limit.py) | Shared per-call pacing and accounting |
| [`ragas_evaluator.py`](ragas_evaluator.py) | Metric scoring, diagnostics, reporting and paired comparison |
| [`export_answer_comparison.py`](export_answer_comparison.py) | Offline join of golden references and saved standard/agent answers |
| [Result artifacts](RESULTS.md#result-artifacts) | Saved answers, score reports and CSV exports |
