# Answer verification

Verification applies a small set of explicit checks before a generated answer proceeds to the response stage. In VeritasRAG, this is a deterministic citation gate: substantive sentences must reference an excerpt supplied to the answer model, and the pipeline rejects invalid excerpt numbers and provider-reported truncated output.

The gate makes source references enforceable without another model call. A passing result means these checks found no violation. It does not mean the answer has been proven correct, complete or faithful to every policy condition.

This distinction is deliberate. Online verification provides a predictable structural safeguard, while the [evaluation layer](../evaluation/README.md#what-the-metrics-mean) measures semantic faithfulness, factual agreement and completeness against curated references.

## Where verification fits

```mermaid
flowchart TD
    A[Draft answer and GenerationResult] --> B{Application fallback?}
    B -->|Yes| C[Neutral result and fallback response]
    B -->|No| D[Check evidence ID and text alignment]
    D --> E{Truncated output or invalid citation index?}
    E -->|Yes| F[Failed verification]
    E -->|No| G[Recognize refusal or segment answer into sentences]
    G --> H[Exempt prescribed missing-evidence notices]
    H --> I[Require an in-range citation for remaining sentences]
    I --> J{Verdict}
    J -->|Pass or neutral| K[Continue to response preparation]
    J -->|Fail| F
    F --> L{Repair available?}
    L -->|Yes| M[One targeted regeneration using the same evidence]
    M --> N[Check replacement answer]
    N -->|Accepted| K
    N -->|Failed| O[Application fallback]
    L -->|No| O
```

Responsibilities are split between [`CitationVerifier`](citation_verifier.py#L26), which checks sentences, and the [pipeline verification node](../pipeline/nodes/verification_node.py), which validates generation flags, handles evidence alignment and updates retry state. The graph controls whether to repair or return a fallback.

Both standard and agent answers use this same gate. Agent evidence gathering changes which excerpts are selected, not the rules applied to the final draft.

## Verify against the evidence actually supplied

The [generation result](../generation/README.md#draft-status-errors-and-repair) retains aligned `evidence_texts` and `evidence_chunk_ids` for the excerpts included in the prompt. Verification uses these rather than every retrieved candidate or the short citation previews displayed in the UI.

This matters when prompt budgets exclude some candidates. If only three excerpts reached generation, `[4]` is invalid even if a fourth chunk exists in the retrieval inspector. For cloud generation, the retained texts are screened transmission copies, so the verification input remains consistent with what the model received.

The pipeline node checks that evidence-text and ID counts agree. A mismatch is logged and the evidence is treated as empty for sentence checks, preventing a substantive cited answer from passing against a misaligned evidence list. The verifier itself uses evidence count to validate marker ranges; it does not compare the meaning of a sentence with the text of its cited passage.

## What the gate checks

### Sentence-level citation presence

The verifier segments the answer with `pysbd`, an English sentence-boundary detector. This handles abbreviations and decimal notation more appropriately than splitting on every period or newline. It requires no downloaded language-model weights, although sentence segmentation remains a text-processing heuristic.

Every sentence other than a recognized missing-evidence notice must contain at least one bracketed integer referring to an available excerpt:

```text
The entitlement is fifteen days [2].
```

One sentence without a valid reference causes the whole substantive answer to fail. The flagged sentence text is retained for diagnostics and targeted repair. Multiple valid citations in a sentence are allowed.

The generator is instructed to put citations before sentence-ending punctuation and state one factual claim per sentence. The verifier checks whether a sentence contains an in-range marker; it does not enforce exact marker placement or determine whether the sentence actually contains only one claim.

### Invalid excerpt numbers

Generation extracts citation markers and sets `has_invalid_citations` if any marker is outside the included evidence range. The pipeline rejects that draft before the sentence checker runs.

These checks complement each other. A sentence containing both `[1]` and an unavailable `[99]` has an in-range citation, but the answer still fails the pipeline's invalid-index check. A citation is an excerpt position, not a PDF page or policy section number.

### Output-limit termination

If the backend reports that generation stopped at its output limit, the draft is rejected even if its visible sentences contain valid references. A cut-off answer can lose a condition or leave the requested response unfinished.

This is provider-reported truncation, not a general detector for incomplete writing. An answer can still omit requested details without reaching its output limit.

### Refusals and partial-answer notices

The prescribed full refusal and application fallback are recognized as neutral rather than substantive passes. Empty text also returns neutral at the verifier interface; the generation layer separately converts empty model output into an application fallback.

The missing-evidence exemption matches the prescribed form:

```text
No information was found about {topic or detail} in the available excerpts.
```

Matching is case-insensitive and applies to the whole sentence, with a topic/detail length of 3 to 200 characters and no period inside that slot. Arbitrary uncited explanatory text does not receive this exemption.

An answer containing only these notices is neutral. A mixed answer can pass when all its substantive sentences have valid references and its other sentences are recognized notices. Such a result can still be incomplete; the citation gate is not a coverage metric.

## Verdicts and downstream behavior

[`VerificationResult`](schemas.py#L8) contains just three fields: `verdict`, `passed` and `flagged_sentences`.

| Verdict | Meaning | Typical next step |
|---|---|---|
| `pass` | All checked substantive sentences contain an in-range citation | Continue to response preparation; eligible for caching if other conditions hold |
| `neutral` | Recognized abstention, empty verifier input or skipped fallback check | Continue without treating the result as a cacheable factual answer |
| `fail` | A required citation is missing, or a pipeline generation check failed | Repair once when available, otherwise return fallback |

`passed=True` for neutral results means the graph can continue without trying to repair an abstention. It does not convert the neutral result into a factual pass. Semantic-cache writes require the `pass` verdict; neutral answers are not cached. A citation-passing partial answer may still be cacheable under that policy.

Pipeline failures detected before sentence checking, such as truncation, can have no `VerificationResult` object. Their failure state and reason are carried by the generation flags and pipeline fields instead. A missing generation result is treated as an explicit pipeline failure and fallback.

## Repair is bounded and uses the same evidence

The [repair node](../pipeline/README.md#5-check-the-draft-and-repair-once-if-needed) requests a complete replacement answer, rather than editing isolated words in the existing draft. It uses the same backend and numbered evidence, with a failure-specific instruction:

- For truncation, produce a shorter complete answer, prioritizing requested details and citations.
- For invalid markers, use only the available excerpt numbers and correct references or remove unsupported claims.
- For missing citations, repair the flagged sentences with valid supporting references or remove unsupported claims while preserving supported content.

The repair prompt bundles the question, evidence, failed draft when it fits, repair instruction and flagged sentences. Cloud-bound draft text and diagnostics are screened again. Prompt fitting can reduce or omit draft content while preserving the evidence.

One repair is allowed by the current configuration. A failed replacement leads to fallback; retrieval is not widened and the agent is not asked to plan again. This bounds inference cost and latency and avoids treating a formatting or citation failure as a reason to change the underlying evidence.

Repair improves the opportunity to satisfy explicit constraints. It does not make an unsupported claim correct merely by attaching a valid citation number.

## Why citation checks instead of an NLI verifier?

Natural language inference (NLI) treats an evidence passage as a premise and an answer claim as a hypothesis, then estimates whether the premise entails, contradicts or is neutral toward the claim. An NLI verifier can potentially identify unsupported claims that citation-presence checks cannot.

An earlier design used a small local NLI cross-encoder for sentence-level verification. For this application, supported policy statements could receive low entailment scores, making a single threshold an unreliable acceptance rule. Policy prose, abbreviations, tables, sentence segmentation and claims requiring several passages complicate the premise/hypothesis comparison. Taking the best score across passages can also miss support that exists only when evidence is combined.

Lowering the threshold enough to accept useful answers weakens the meaning of passing. A model-derived score is not automatically a calibrated probability of factual correctness. An additional model also adds inference time, memory use and a separate calibration task.

The current design therefore removes NLI from both the online gate and the evaluation implementation. The citation gate has a narrower but explicit contract, with no learned acceptance threshold or extra inference call. RAGAS supplies separate offline semantic evaluation rather than acting as an inline request gate.

This is a project-specific trade-off, not a claim that NLI or dedicated factuality models are ineffective in general. Adding a semantic verifier would require validating its false acceptance and false rejection rates on representative policy answers, as well as its runtime cost. It should not be presented as stronger verification solely because another model is involved.

## Why literal numeric matching was removed

A literal number-and-unit check can catch some obvious mistakes, such as an answer giving 80 days when its cited passage says 180 days. It cannot reliably distinguish those mistakes from valid calculations or equivalent expressions.

For example, a policy can credit 10 days in January and 10 days in July. An answer stating an annual total of 20 days is a reasonable derivation, even though the exact phrase “20 days” may not appear in either cited passage. A literal check would reject that answer. Conversely, finding “20 days” somewhere in a chunk does not prove that the figure applies to the employee category or rule being discussed.

Unit normalization alone does not solve this problem. A more capable numeric validator would need to establish operands, arithmetic, units, eligibility and which policy each value belongs to. That is substantially broader than checking whether a string occurs in an excerpt.

The current gate therefore does not perform numeric matching or attach numeric-verification warnings. Calculated and directly quoted values can both pass when their sentences contain valid references. Incorrect figures can also pass, so prompts emphasize exact amounts and conditions, source citations remain available for inspection, and offline evaluation measures answer quality. This choice avoids rejecting correct derived answers while making the remaining assurance limit explicit.

## What a pass does not establish

The citation gate does not detect a claim that reverses “cannot” into “can,” assigns an extraordinary-leave condition to half-pay leave, cites a relevant-looking but unsupportive passage, or omits an important eligibility restriction. It does not validate arithmetic, check every requested topic, or enforce document access permissions.

Those concerns are addressed through source preparation, scoped retrieval, answer instructions, application access controls and evaluation, each with its own limits. Citation checking contributes a fast, explainable requirement: every substantive sentence must point to supplied evidence. The [recorded evaluation](../evaluation/RESULTS.md) measures whether the resulting answers are actually supported and complete.

## Responsibilities and files

| File | Responsibility |
|---|---|
| [`citation_verifier.py`](citation_verifier.py) | Segment answers, recognize notices and apply in-range citation-presence checks |
| [`schemas.py`](schemas.py) | Define the small verdict and flagged-sentence contract |
| [Pipeline verification node](../pipeline/nodes/verification_node.py) | Check generation flags and evidence alignment, record verification state and update retry count |
| [Pipeline repair node](../pipeline/nodes/repair_node.py) | Regenerate a failed draft using the same evidence and backend |
| [Pipeline graph](../pipeline/graph.py) | Route accepted results, repair attempts and fallbacks |

The online gate performs no NLI, embedding or cloud inference. Its sentence checks are inexpensive; any repair call is separate generation work with its own latency and usage. Keeping these responsibilities explicit makes both the safeguard and its limitations understandable.
