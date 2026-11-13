# Evaluation results

VeritasRAG was evaluated on a project-specific HR policy benchmark covering factual questions, policy comparisons, evidence from multiple sections, conversational follow-ups and unavailable information.

The standard pipeline achieved **0.9045 faithfulness**, **0.8571 context recall**, **0.8406 context precision** and **0.8098 required-fact coverage**. It also handled all four expected refusal cases appropriately. These results show useful evidence grounding and broad reference coverage, while the per-question analysis identifies where answers lose detail or interpret a policy incorrectly.

This report first explains the benchmark and standard results, then compares bounded agent mode on the same questions. The [evaluation guide](README.md) describes the workflow and commands.

The [answer comparison](results/answer_comparison_cloud_v2.md) presents the reference and generated answers for each question, including agent answers where applicable.

## Benchmark and setup

The golden dataset was created specifically for VeritasRAG from the **IIMA HR Policy Manual 2023**. An LLM drafted the questions, reference answers, required facts and supporting quotations; these were reviewed against the PDF. This combines efficient question generation with source-based checking of amounts, conditions and eligibility rules.

| Benchmark component | Coverage |
|---|---|
| Main dataset | 60 questions: 56 answerable and four expected refusals |
| Categories | 40 factual, eight comparison, eight multi-section and four unanswerable |
| Conversation testing | Six two-turn conversations within those categories |
| Source annotations | 79 supporting excerpts with document and PDF-page references |
| Agent comparison | The same 16 comparison/multi-section questions answered in both modes |

The questions exercise several capabilities: retrieving direct entitlements, reading numeric tables, distinguishing similar leave policies, combining sections, preserving conditions, resolving follow-ups and declining to invent personal information.

The [main golden dataset](golden_dataset_ablation_v2.json) is a development benchmark. A separate [30-question regression dataset](golden_dataset_ci_v2.json) is available and is outside the results reported here.

### Experiment configuration

| Component | Configuration |
|---|---|
| Answer generation | Cloud, `openai/gpt-oss-120b` |
| Follow-up rewriting | Cloud, `openai/gpt-oss-120b` |
| Bounded agent planner | `openai/gpt-oss-120b`, at most two additional searches and three planning calls |
| Standard routing | Cloud-only override: `ROUTING_TOP1 = 1.0` |
| Cloud evidence budget | 1,800 approximate tokens with complete-chunk fitting |
| Semantic answer cache | Bypassed so questions exercise the pipeline |
| Judge | `openai/gpt-oss-120b`, temperature zero, 4,096-token output allowance |
| RAGAS version | 0.2.6 |
| Application PII shielding | Enabled; existing redactions preserved in saved results |
| Additional evaluator screening | Disabled for the reviewed public-policy benchmark |

The standard and agent runs share the same dataset, corpus, BM25 and application-source hashes. Their score reports also share the judge, metric definitions, evaluator version and screening settings. This keeps the paired comparison focused on the execution mode.

Answer generation for both standard and agent mode used Groq's free tier. RAGAS scoring used the Developer plan because its repeated judge calls required higher API limits. This plan change increased evaluation capacity; it did not change the model or regenerate the saved application answers.

## Understanding the scores

All quality metrics range from 0 to 1, with higher values indicating better performance under the metric's rubric.

| Metric | Meaning in this report |
|---|---|
| **Context precision** | Useful passages rank early in the retrieved or selected evidence list. The score uses ranked average precision. |
| **Context recall** | Retrieved evidence supports the claims in the reviewed reference answer. |
| **Faithfulness** | Claims in the generated answer are supported by the evidence actually sent to generation. |
| **Factual correctness F1** | Generated claims agree with the reviewed reference, balancing claim precision and recall. |
| **Required-fact coverage** | The answer includes the annotated details needed to address the question. |

These metrics work together. A concise answer can state only supported facts and score well on faithfulness, while coverage reveals an omitted condition. Context recall helps establish whether that missing information was available to the answering model's retrieval stage.

The means summarize judge assessments rather than percentages of questions answered correctly. Context precision and recall are RAGAS metrics, rather than conventional Precision@K and Recall@K over a fully labelled chunk collection.

## Standard pipeline results

All **60 application executions and evaluations completed**. The pipeline returned substantive answer-type responses for 55 of 56 answerable questions and refused all four unavailable-information requests appropriately.

| Metric | Mean | Evaluated cases |
|---|---:|---:|
| Context precision | 0.8406 | 56 |
| Context recall | 0.8571 | 56 |
| Faithfulness | 0.9045 | 55 |
| Factual correctness F1 | 0.6857 | 56 |
| Required-fact coverage | 0.8098 | 56 |
| Answer behavior match | 0.9821 | 56 |
| Refusal behavior match | 1.0000 | 4 |
| Refusal quality | 1.0000 | 4 |

Faithfulness is reported for 55 substantive answers; the remaining answerable question received a refusal and has an undefined faithfulness score. Refusal behavior and quality are assessed on the four annotated unavailable-information questions.

### What worked well

**Evidence grounding was a strength.** Faithfulness of 0.9045 indicates that answer claims were generally supported by the supplied passages. The system answered several types of direct policy questions successfully, including retirement ages, casual-leave limits, earned-leave credits, LTC deadlines and benefit amounts.

**Retrieval usually recovered useful policy information.** Context recall of 0.8571 and precision of 0.8406 show that the retrieved evidence often contained reference information in useful positions. For example, the EL/HPL comparison recovered both credit schedules and produced the correct annual totals.

**The benchmark captured conversational and refusal behavior.** Follow-ups such as the non-faculty retirement question retained their intended topic, and all four personal or unavailable-information cases were handled with appropriate refusals.

**Answers covered much of the requested content.** Required-fact coverage of 0.8098 reflects successful recovery of many expected amounts, dates and conditions. This metric also makes omitted details visible instead of counting any fluent answer as complete.

### Performance by question type

| Category | Questions | Context precision | Context recall | Faithfulness | Factual F1 | Required-fact coverage |
|---|---:|---:|---:|---:|---:|---:|
| Factual | 40 | 0.8362 | 0.8750 | 0.8781 | 0.6938 | 0.7979 |
| Comparison | 8 | 0.7583 | 0.8125 | 0.9500 | 0.5650 | 0.8917 |
| Multi-section | 8 | 0.9443 | 0.8125 | 0.9875 | 0.7663 | 0.7875 |

The factual category's faithfulness mean uses 39 substantive answers. Comparison and multi-section responses were strongly grounded, and comparison answers covered a high proportion of annotated facts. Multi-section coverage shows that combining evidence remains more demanding than producing a supported individual statement.

### Where answer quality varied

The per-question results distinguish several causes. Follow the question links below to read the reference and generated answers in the [answer comparison](results/answer_comparison_cloud_v2.md).

| Pattern | Example | What it shows |
|---|---|---|
| Missing reference evidence | [q_010](results/answer_comparison_cloud_v2.md#q_010), pregnancy maternity entitlement | Retrieval did not supply the relevant policy, so the system refused an answerable question. |
| Incomplete multi-topic answer | [q_041](results/answer_comparison_cloud_v2.md#q_041), retirement housing and handset retention | Standard mode covered housing but omitted handset retention. |
| Confusion between related rules | [q_017](results/answer_comparison_cloud_v2.md#q_017), official-travel claims | The answer included an LTC forfeiture condition alongside official-travel reimbursement rules. |
| Table interpretation | [q_055](results/answer_comparison_cloud_v2.md#q_055), travel entitlements | A shared staff/AAs/RAs row was split into incorrect rail-entitlement statements. |
| Redaction affecting meaning | [q_046](results/answer_comparison_cloud_v2.md#q_046), late arrival | Application PII screening replaced the policy term `Earned Leave` with `[PERSON]`. |

These observations explain why high grounding and useful retrieval do not produce identical scores for factual agreement and completeness. They also distinguish retrieval, interpretation and preprocessing behavior rather than attributing every error to the answer model.

## Bounded agent comparison

Bounded agent mode can request focused searches before selecting evidence for generation. The comparison asks whether that extra work improves answers to the **same 16 comparison and multi-section questions**.

All 16 final agent executions completed, selected evidence through `finish_evidence` and passed the citation gate. The evaluator completed all their metrics.

| Metric | Standard: paired 16 | Agent: paired 16 | Difference |
|---|---:|---:|---:|
| Context precision | 0.8513 | 0.9062 | +0.0549 |
| Context recall | 0.8125 | 0.7500 | -0.0625 |
| Faithfulness | 0.9688 | 0.9024 | -0.0663 |
| Factual correctness F1 | 0.6656 | 0.7137 | +0.0481 |
| Required-fact coverage | 0.8396 | 0.7125 | -0.1271 |

**The agent selected a more focused evidence set and improved some answers.** For [q_041](results/answer_comparison_cloud_v2.md#q_041), an additional search recovered handset-retention information omitted by standard mode, raising coverage from 0.50 to 0.75. Both modes also answered several comparisons consistently, including annual EL/HPL credits and pregnancy versus miscarriage leave.

**That improvement was not uniform.** Across the 16 questions, coverage improved on one, declined on five and stayed unchanged on ten. In some cases, final evidence selection missed a topic or emphasized a related provision. For [q_048](results/answer_comparison_cloud_v2.md#q_048), the agent selected a later three-week grievance stage rather than the requested initial two-week target. For [q_057](results/answer_comparison_cloud_v2.md#q_057), it answered deposit-linked insurance amounts rather than subscription percentages.

The result is a trade-off: additional planning can recover useful information, but greater selection precision alone does not ensure complete topic coverage. Standard mode provides the stronger coverage result for this benchmark; agent mode demonstrates targeted benefits rather than a general improvement.

### Latency and token cost

| Per paired question | Standard mean | Agent mean | Agent / standard |
|---|---:|---:|---:|
| Latency excluding deliberate quota waits | 6.045 s | 13.279 s | 2.20x |
| Recorded cloud tokens | 2,032.31 | 6,204.69 | 3.05x |
| Recorded cloud requests | 1.0625 | 3.0625 | 2.88x |

These measurements include the recorded rewrite, planning, generation and repair work for each scored execution. Prerequisite conversation turns are replayed from the baseline. Standard inference used 30 RPM / 8,000 TPM pacing, while agent inference used 60 RPM / 100,000 TPM; the latency comparison subtracts recorded deliberate quota waits.

The measurements describe sequential benchmark runs on the project setup. They make the cost of extra planning visible alongside answer quality.

## Interpreting judge results

LLM-based evaluation supports semantic comparison of paraphrased answers, but individual judgments can disagree with source review. The five metrics and saved answers are therefore interpreted together.

For example, the standard answer to [q_057](results/answer_comparison_cloud_v2.md#q_057) correctly gives CPF 10% and GPF 6%, with full coverage and faithfulness, yet receives factual F1 of 0. Its wrong-topic agent counterpart receives F1 of 0.33 and zero coverage. This contradiction makes the agent's aggregate F1 improvement less conclusive than the number alone suggests. Similar low-F1 anomalies occur for the correct amount in [q_038](results/answer_comparison_cloud_v2.md#q_038) and the 300-day ceiling in [q_005](results/answer_comparison_cloud_v2.md#q_005).

Context-precision explanations are available in the JSON reports. Individual claim-decomposition judgments for factual F1 are not retained, so the precise source of those anomalies is not established. The reported F1 remains the evaluator's recorded result rather than a manually adjusted score.

The benchmark is based on one policy manual and one scored run per mode. Generation and judging use the same model, and the dataset and relevance rubric were used during development. These choices define the scope of the findings: they support a transparent project benchmark, with source review providing context for individual scores.

## Evaluation resource usage

| Scoring stage | Questions | Judge requests | Judge tokens |
|---|---:|---:|---:|
| Standard | 60 | 725 | 1,199,364 |
| Agent | 16 | 160 | 272,070 |
| Total | 76 scored executions | 885 | 1,471,434 |

Both completed reports record zero failed judge API attempts. Totals are taken from final saved metric records and exclude separate pilot runs and attempts replaced during recovery.

Application inference is separate from judging: the saved standard run records 118,290 tokens across 68 cloud requests, and the agent run records 99,275 tokens across 49 requests. These totals cover different numbers of questions; the paired averages above provide the direct mode comparison.

## Result artifacts

| Artifact | Contents |
|---|---|
| [Standard inference](results/standard_cloud_v2_inference.json) | Generated answers, reference annotations, evidence and operational measurements |
| [Standard evaluation](results/standard_cloud_v2_evaluation.json) | Per-question scores, diagnostics and summary |
| [Standard CSV](results/standard_cloud_v2_evaluation.csv) | Tabular standard scores |
| [Agent inference](results/agent_cloud_v2_inference.json) | Agent answers, selected evidence and tool activity |
| [Agent evaluation](results/agent_cloud_v2_evaluation.json) | Per-question agent scores, diagnostics and summary |
| [Agent CSV](results/agent_cloud_v2_evaluation.csv) | Tabular agent scores |
| [Standard versus agent comparison](results/standard_vs_agent_cloud_v2.json) | Paired metric differences and operational averages for the same 16 questions |
| [Readable answer comparison](results/answer_comparison_cloud_v2.md) | Reference, standard and applicable agent answers, with an index linking to every question |
| [Answer comparison JSON](results/answer_comparison_cloud_v2.json) | Golden references and standard answers for all 60 questions, with agent answers for the applicable 16 |

The reports preserve their dataset, corpus, application-code and judge provenance. Together with the [evaluation guide](README.md), they provide the evidence behind the results and the configuration needed to understand the comparison.
