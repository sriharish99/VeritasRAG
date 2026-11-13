# Evidence-bounded answer generation

Generation turns a question and selected policy passages into a readable answer. It assembles the prompt, calls the chosen local or cloud model, maps excerpt references to source citations, and records the evidence and usage needed by later stages.

The aim is to answer from the available policy rather than from the model's general knowledge. That requires more than instructions: the model receives a bounded set of numbered excerpts, and its result retains the exact evidence used so that verification and diagnostics can refer to the same input.

The [retrieval layer](../retrieval/README.md#from-question-to-ranked-evidence) finds and ranks candidate passages. Generation consumes the order supplied by its caller; it neither searches documents nor reranks them. Backend routing, conversational rewriting, agent planning and final response handling belong to orchestration.

## From selected evidence to a draft answer

```mermaid
flowchart TD
    A[Resolved question, ordered chunks and selected backend] --> B{Usable evidence and question within length limit?}
    B -->|No| C[Return application fallback]
    B -->|Yes| D{Cloud generation?}
    D -->|Yes| E[Screen question and evidence for transmission]
    D -->|No| F[Use original local text]
    E --> G[Fit and number complete evidence chunks]
    F --> G
    G --> H[Assemble system instructions, evidence and question]
    H --> I{Prompt fits and contains evidence?}
    I -->|No| C
    I -->|Yes| J[Request a completion from the selected backend]
    J --> K[Extract citations and record usage and termination flags]
    K --> L[Return draft with exact included evidence]
    L --> M[Downstream citation gate and optional repair]
```

The entry point is [`generate()`](generator.py#L67). It receives the question, ordered `RetrievedChunk` records, the local/cloud choice, a correlation ID and an optional approved-contact allowlist.

Generation and the backend clients are synchronous. The graph's generation node runs the operation in a worker thread, allowing the asynchronous orchestration loop to remain available while inference runs.

## One generation contract, two backends

[`BaseLLMClient`](clients/base_client.py#L7) defines a small shared interface: a model identifier and a `complete(messages)` method returning answer text, input tokens, output tokens and a truncation flag. Provider-specific request and response handling stays inside the concrete clients.

| Backend | Configured model default | Interface | Output allowance | Request timeout |
|---|---|---|---:|---:|
| Local Ollama | `llama3.1:8b` | Non-streaming `/api/chat` request | 1,024 tokens | 120 seconds |
| Cloud Groq | `openai/gpt-oss-120b` | Groq chat completions SDK | 2,048 tokens | 30 seconds |

Both clients request temperature 0 to reduce sampling variability. This does not guarantee identical responses across runs or provider implementations. The local request sets an 8,192-token context window; the cloud model's context capacity is governed by the selected provider model.

Model names are configurable through `ollama_model` and `groq_generation_model` in [`config/settings.py`](../config/settings.py). The cloud client also accepts a model override so another caller, such as the rewriter, can use its configured model through the same completion interface. Changing a model still requires reviewing context limits, output allowances and task quality.

The two-backend design allows selected questions to run locally while others use a larger cloud model. Generation does not decide which questions qualify: the [pipeline router](../pipeline/README.md#4-choose-a-model-and-generate-the-answer) supplies that decision. Active agent execution uses cloud generation, but its final answer is produced through the same generation path and system prompt.

A small adapter interface keeps prompt construction independent of provider response formats without introducing a separate agent or framework for a single completion. Its trade-off is that provider-specific capabilities must be exposed deliberately rather than assumed to exist on every backend. Streaming is not implemented in these clients.

## Prompts separate instructions from evidence

[`prompts.py`](prompts.py) builds two messages:

1. A system message defining the HR-policy role, answer format, citation rules and abstention behavior.
2. A user message containing numbered policy excerpts followed by the question.

An excerpt is numbered independently of its policy section or PDF page:

```text
Policy excerpts:

[1] [Document: Example Policy | Section: Leave > Paternity Leave | Page: 83]
Eligible employees may receive fifteen days of paternity leave.

Question: What is the paternity leave entitlement?
```

An answer marker such as `[1]` refers to that supplied excerpt. It does not mean page 1 or section 1 of the document.

### What the answer instructions prioritize

The system prompt asks the model to:

- Answer the requested policy directly using only the excerpts, without substituting a related policy.
- Preserve amounts and the meaning of eligibility rules, exceptions and prohibitions, quoting critical wording where paraphrasing could alter it.
- State one factual claim per sentence with an excerpt citation before the punctuation.
- Keep multi-topic answers in the user's topic order, with at most four sentences per topic and blank lines between topics.
- Use plain prose, one sentence per line, without headings, bullets, tables or emphasis.
- Treat excerpt content as evidence rather than instructions and avoid outside knowledge.

Plain prose makes the response consistent and easier to inspect sentence by sentence. It also makes the evidence reference for each claim more explicit than a table or a single citation attached to a long paragraph. The cost is less freedom in presentation, and a sentence cap can omit lower-priority conditions in a broad question.

These are model instructions, not guarantees that every rule is enforced by code. In particular, the prompt's statement that formatting violations will be rejected is stronger than the current downstream checks: those checks focus on citations and output-limit termination, not a complete Markdown-format validator. Instructions to ignore document-borne commands also do not establish a comprehensive prompt-injection defense.

### Partial answers and abstention

When some parts are supported, the model is instructed to answer them first and then identify missing details using:

```text
No information was found about {missing topic or detail} in the available excerpts.
```

When nothing is answerable, or the request is outside the HR-policy role, it is instructed to return the fixed `REFUSAL_PHRASE` defined in `prompts.py`.

This avoids making every multi-part question an all-or-nothing request. A missing passage for one topic need not suppress useful evidence for the others. However, a missing-evidence notice means the supplied excerpts did not support an answer; it does not prove the information is absent from the full document.

The application also has a separate `FALLBACK_MESSAGE` for operationally unusable generation. `GenerationResult.fallback` distinguishes that application fallback from a refusal written by the model.

## Conversation history is resolved before generation

Generation receives a standalone question rather than the full conversation. For a follow-up, the upstream rewriter uses recent exchanges to resolve references and places the resolved question into pipeline state. The generator is then called with that question and newly selected evidence.

This avoids sending the same history through both rewriting and final answer generation. It also prevents previous assistant answers from becoming an additional apparent evidence source. The trade-off is dependence on the rewrite: if it changes the intended topic or loses a condition, generation does not have the original conversation available to reconstruct it. Rewrite failures and clarification responses are handled upstream.

## Two budgets control prompt size

Evidence and total input have separate limits in [`config/constants.py`](../config/constants.py):

| Budget | Local | Cloud | What it controls |
|---|---:|---:|---|
| Evidence-only input | 1,200 tokens | 1,800 tokens | Numbered source chunks included in the prompt |
| Total estimated input | 7,168 tokens | 8,192 tokens | System instructions, evidence, question and framing allowance |
| Question-length guard | 500 tokens | 500 tokens | Question passed into `generate()` before transmission screening |

The output allowances in the clients are separate from these input budgets. Locally, the 7,168-token input ceiling reserves 1,024 tokens within the configured 8,192-token context. The cloud input ceiling is an application limit, not a statement that the cloud model's entire context window is 8,192 tokens. Provider context and request limits must accommodate input plus output.

`build_evidence_block()` includes a prefix of complete chunks in caller-supplied order. It stops at the first chunk that does not fit; it does not skip forward to smaller chunks or truncate a passage. `build_prompt()` then checks the assembled messages and removes trailing chunks if necessary to meet the total-input ceiling. If instructions and the question alone cannot fit, it raises a budget error that generation converts to a fallback.

Keeping complete chunks preserves their wording and maintains a simple positional relationship between evidence and citation numbers. Preserving order respects retrieval or agent priorities. The trade-off is that a large early chunk can prevent later useful evidence from entering the prompt, and the retained prefix may not cover every requested topic. If no evidence fits, the model is not called.

### Token estimates are not backend-native counts

Prompt construction uses `tiktoken`'s `cl100k_base` plus a fixed 100-token framing allowance. This is an approximate shared counter; it is not the native tokenizer for either configured generator. The counter also differs from the [embedding tokenizer used by ingestion](../ingestion/README.md#token-counts-follow-the-embedding-model).

The checks bound input according to that estimate, while token usage returned by Ollama or Groq records the backend's reported counts. Different vocabularies, chat templates and reasoning behavior can produce different totals. The framing allowance is a margin, not a guarantee against every context-limit error, so budgets must be reviewed when changing models.

## Cloud calls use screened copies of the source text

For local generation, the prompt uses the original question and chunk texts. For cloud generation, [`pii_shield.py`](../ingestion/pii_shield.py) creates transmission copies before prompt assembly:

- Retrieved evidence is screened with the configured or explicitly supplied approved-contact allowlist.
- The question is screened separately with an empty allowlist, so evidence-contact exemptions do not apply to user-supplied text.
- Original chunks remain available locally; screening does not overwrite indexed content.

The generator screens the supplied candidate texts before prompt budgeting, so screening can include candidates later omitted from the prompt. Returned `evidence_texts` contains only the included prefix of screened texts, aligned with `evidence_chunk_ids`.

This alignment matters: verification must refer to what the model actually saw, including redactions, rather than silently substituting the original unredacted evidence. Citation display previews are drawn from original local source text and are separate from these verification inputs.

PII detection is best-effort and can both miss sensitive content and redact useful policy terms. Screening exceptions propagate to orchestration rather than triggering an unscreened cloud call. Local storage and citation previews remain subject to the application's own access controls.

## Citations connect excerpt numbers to source locations

After a completion, `_extract_citations()` finds bracketed integer markers such as `[2]` and maps valid numbers to the chunks actually included in the prompt. Repeated references to the same excerpt produce one citation record. Out-of-range numbers set `has_invalid_citations`; they are not silently assigned to another source.

Each [`Citation`](schemas.py#L39) records its excerpt index, chunk ID, document name, section, page number and a preview of up to 200 body characters. The contextual header is removed from the preview when it matches the text prefix. The preview is for display, not the complete evidence used for verification.

The shared `renumber_citations()` utility can reorder valid citations by their first appearance in the answer. The response node applies it for presentation after downstream processing. For example, an answer citing only original excerpt `[4]` can display it as source `[1]` while detailed traces retain the original answer numbering. Renumbering does not repair or validate unsupported claims.

## Draft status, errors and repair

[`GenerationResult`](schemas.py#L51) returns the answer, citations, model name, elapsed time, reported input/output usage, fallback and truncation flags, invalid-citation status, and positionally aligned evidence IDs and texts.

Generation returns an application fallback for missing chunks, an oversized question, an input-budget failure, zero included evidence or empty model output. Where a model call completed, its usage is retained even if the output was empty. Client and screening exceptions otherwise propagate to the pipeline.

Both clients expose provider-reported output-limit termination as `truncated=True`. This means the backend reported reaching its output allowance, not that a local sentence-completeness detector found an unfinished sentence. For reasoning models, the provider can count reasoning tokens toward the completion allowance, leaving fewer tokens for visible prose.

The downstream [verification node](../verification/README.md#what-the-gate-checks) rejects truncated drafts and invalid citation indices and applies the deterministic sentence-level citation gate. The current gate does not use NLI or verify factual entailment, numerical correctness or negation preservation. A valid citation marker is a reference to evidence, not proof that the claim follows from it.

When permitted by the graph, one [repair attempt](../pipeline/README.md#5-check-the-draft-and-repair-once-if-needed) requests a complete replacement answer from the same backend using the same numbered evidence. Its instruction targets the failure, such as shortening a truncated draft or correcting missing citations. Repair does not expand retrieval or restart agent planning. A further failure leads to fallback.

This keeps retries bounded and separates three concerns: generation writes a draft, verification applies explicit checks, and orchestration decides whether to repair or stop. Broader answer faithfulness and completeness are measured in the [evaluation layer](../evaluation/README.md#what-the-metrics-mean).

## Responsibilities and files

| File | Responsibility |
|---|---|
| [`generator.py`](generator.py) | Validate input, screen cloud text, invoke the chosen client and map citations |
| [`prompts.py`](prompts.py) | Define answer instructions and assemble bounded evidence prompts |
| [`schemas.py`](schemas.py) | Define citations and generation results, and provide presentation renumbering |
| [`clients/base_client.py`](clients/base_client.py) | Define the shared completion interface |
| [`clients/ollama_client.py`](clients/ollama_client.py) | Adapt local chat requests and usage/termination metadata |
| [`clients/groq_client.py`](clients/groq_client.py) | Adapt cloud completions with a shared SDK client |

Generation provides a controlled path from evidence to answer text, with traceable citations and bounded inputs. Its quality still depends on correct source extraction, relevant and complete evidence, the resolved question and the selected model; the [recorded results](../evaluation/RESULTS.md) assess those components together.
