# Bounded evidence-gathering agent

The bounded agent helps answer questions whose evidence is spread across several policy topics or sections. It inspects the initial retrieval results, searches for missing details when needed and selects evidence for the answer model. It does not write the final answer or modify documents.

This feature addresses a limitation of a single ranked search. For a question about half-pay leave, paternity leave and children's education allowance, the highest-scoring passages can concentrate on one topic. Relevant passages for another topic may appear too far down the ranking, or may never be retrieved by the broad question. A planner can notice that gap and issue a focused search such as “paternity leave eligibility.”

The goal is better evidence coverage when one retrieval pass is insufficient. The additional planning has a cost, so it is optional and bounded rather than applied to every question. The [evaluation results](../evaluation/RESULTS.md#bounded-agent-comparison) compare its measured benefits and trade-offs with standard mode.

## What makes this agentic?

In standard mode, the workflow retrieves ranked chunks and continues to generation. In agent mode, a cloud model decides the next evidence-gathering action from a small tool set. It can finish immediately, choose a focused search based on what is missing, reassess the returned passages or request essential clarification.

That model-directed choice and feedback loop are the agentic part. The surrounding code still controls which tools exist, validates their arguments, preserves document scope and enforces limits. The agent has no general-purpose browser, code execution, database-write or document-editing capability.

Mode is selected explicitly by the caller. The application does not automatically activate the agent when it detects multiple topics. It starts after the same initial hybrid retrieval used by standard mode, and only when the request has not already been answered from cache.

## Follow an agent request

```mermaid
flowchart TD
    A[Resolved question and initial ranked chunks] --> B[Build and screen evidence previews]
    B --> C[Cloud planner chooses one tool]
    C -->|search_policy| D[Validate query and search count]
    D --> E[Run scoped hybrid retrieval]
    E --> F[Accumulate full chunks and screen result previews]
    F --> C
    C -->|finish_evidence| G[Validate topic groups and known chunk IDs]
    G --> H[Interleave topic evidence and deduplicate]
    C -->|request_clarification| I[Return clarification to the pipeline]
    C -->|Limit or unusable response| J[Interleave accumulated retrieval groups]
    H --> K[Return ordered full chunks]
    J --> K
    K --> L[Normal generation prompt budget, cloud answer and citation gate]
```

The entry point is [`run_bounded_agent()`](bounded_agent.py#L297). It receives the resolved question, initial chunks, a retrieval callback, a Groq client and the caller's document restriction. The [pipeline agent node](../pipeline/README.md#3-gather-evidence-for-the-resolved-question) supplies those resources and runs the blocking planning loop in a worker thread.

The planner's configured model is `openai/gpt-oss-120b`. Its output is a tool call rather than the user-facing policy answer. Once planning ends, the normal [generation layer](../generation/README.md#from-selected-evidence-to-a-draft-answer) receives the selected evidence and produces the answer with the same system prompt used by standard mode.

## Three tools keep the task focused

| Tool | Purpose | Local enforcement |
|---|---|---|
| `search_policy` | Retrieve evidence for a missing topic or detail | Non-empty query; integer `k` from 1 to 5; fixed caller-provided document scope |
| `finish_evidence` | Select known chunk IDs grouped by requested topic | Validate group structure, discard unknown IDs and deduplicate the selection |
| `request_clarification` | Ask for an essential missing user parameter | Require a non-empty question and bound its returned length |

The planner is instructed to check direct coverage of requested eligibility, amounts, durations and conditions, rather than treating a passing topic mention as sufficient. If the initial evidence already covers the question, it should call `finish_evidence` without another search. Otherwise, it should search for a specific gap and reassess.

Search uses the same hybrid retrieval and reranking foundation as the initial pass. The requested `k` controls the number of final chunks returned by that focused retrieval, not the larger dense/BM25 candidate pools. A new search can return chunks already seen; accumulation tracks chunks by ID rather than assuming every result is new.

Clarification is reserved for an essential user detail without which no useful answer is possible, such as an employee category required to identify the applicable rule. Missing evidence alone is not a reason to ask the user to clarify. The planner should instead finish with available evidence so generation can produce a partial answer where appropriate. This distinction is instructed by the prompt; the code validates the clarification structure, not whether the question is semantically necessary.

## Select evidence across topics before spending the context budget

`finish_evidence` submits one ordered group per requested topic. Within a group, the planner should list direct evidence before supplementary material. Unsupported topics should have an empty list.

The code checks the submitted structure and accepts IDs only from initial or subsequent retrieval results. Unknown IDs cannot introduce invented evidence. However, it does not independently prove that every user-requested topic was listed or that a chunk supports the topic assigned to it; those coverage decisions still depend on the planner.

After validation, selection is interleaved across groups. For example:

```text
Half-pay leave:       H1, H2
Paternity leave:      P1, P2
Education allowance:  E1, E2

Generation priority: H1, P1, E1, H2, P2, E2
```

This gives each non-empty topic an early opportunity to contribute evidence before supplementary chunks consume the prompt budget. Duplicate IDs appear only once, with their first occurrence retained. There is no global rerank after this selection: the planner's within-topic order and the interleaving determine priority.

The selected items are full original chunks, not the previews used during planning. Generation then screens cloud-bound text and fits a prefix of complete chunks within its current 1,800-token evidence budget. There is no fixed six-chunk limit: the number included depends on chunk sizes and the total-prompt check. A large early chunk can still prevent later evidence from fitting, so interleaving improves opportunity for coverage without guaranteeing it.

Evidence order also does not prescribe sentence order in the final answer. The generation prompt separately asks the answer model to group sentences by topic and follow the user's topic order. Planning selects sources; generation organizes the explanation.

## Previews balance visibility and planning cost

The initial planning message contains the question and previews of up to five initial candidates. Each preview includes the chunk ID, document name, page and up to 600 body characters. The contextual header is removed from the preview where recognized, while the full chunk remains available locally for later selection.

Passing previews instead of repeatedly sending every full passage limits planning input and leaves room for subsequent tool results. The trade-off is that a condition near the end of a passage may be invisible to the planner. A preview therefore supports a coverage judgment but cannot establish complete policy coverage by itself.

The initial message and each search-result message have a 4,000-character cap. Truncating a message can also hide later candidates, not just shorten individual passages. The code separately estimates the growing planning request, including tool definitions and tool-argument history, against a 16,000-character limit. These are approximate size guards, not native model-token counts or provider-quota enforcement.

Character counting keeps these guards inexpensive and independent of a planning-model tokenizer, but does not provide an exact conversion to model tokens. The values are engineering choices for bounded planning input, not experimentally established optimal limits. The 600-character preview is a helper default; the message cap is configured through `AGENT_MAX_INPUT_CHARS`, and the overall guard is derived as four times that value.

Larger previews can improve evidence selection when an important entitlement or condition falls beyond the visible text. A larger message cap can likewise expose candidates otherwise hidden from the planner. These limits need to be considered together: increasing individual previews alone can cause fewer candidates to fit in the same message. Any benefit must also survive the separate generation evidence budget, since seeing more evidence during planning does not mean all of it reaches the answer model.

Higher limits therefore offer an opportunity to improve coverage, not a guarantee of better answers. They increase input usage and may introduce distracting material; additional search allowance also requires enough planning calls to inspect results and finish selection. Appropriate limits depend on the documents, model and provider constraints. A useful comparison changes one limit at a time and measures answer coverage, correctness, latency and token usage on the same questions.

## Bounds prevent an open-ended planning loop

The current settings in [`config/constants.py`](../config/constants.py) are:

| Limit | Value | Meaning |
|---|---:|---|
| Additional searches | 2 | Executions of `search_policy` after initial retrieval |
| Planning calls | 3 | Cloud requests asking the planner for its next action |
| Chunks per search | 1–5 | Valid range for the requested retrieval output |
| Planning output | 2,048 tokens | Per-call completion allowance, potentially including reasoning |
| Planning timeout | 30 seconds | Timeout passed to each planning request |

Each planner response may contain one tool call. The request requires tool use and disables parallel tool calls; an unexpected multi-call response is rejected rather than partially executed. Invalid or malformed arguments likewise stop planning rather than consuming an uncontrolled correction loop.

When both searches are used, or the final planning call is reached, `search_policy` is removed from the available tools. The planner receives an instruction to finish with its best evidence or request necessary clarification. Local checks also reject an attempted search when it is no longer allowed.

The usual upper bound is three planner calls followed by one answer-generation call. A conversational rewrite and one answer repair can add calls outside that planning budget. The Groq client supplied by the pipeline disables SDK retries for planning, making planner-call accounting explicit. These limits bound application work; they do not guarantee a request fits a provider's requests-per-minute or tokens-per-minute allowance.

## Continue predictably when planning cannot finish

A valid terminal selection returns with stop reason `finish`. A clarification returns `clarification` and causes the pipeline to skip answer generation. Errors and limits instead return the best accumulated evidence with an explanatory stop reason.

If there is no usable terminal selection, the fallback interleaves the initial retrieval group with each additional search group and deduplicates by chunk ID. This is a deterministic recovery path: a planner that runs out of budget need not discard successfully retrieved passages. Unlike a valid topic-based selection, fallback groups represent retrieval calls, so they are not guaranteed to correspond to distinct requested topics.

`budget_exhausted` covers more than the numeric search limit. It can also indicate an oversized planning request, truncated or malformed output, multiple tool calls, invalid arguments or the absence of a usable selection. `error` identifies paths such as a provider failure or certain screening failures. Tool records and counters are needed to interpret the stop reason precisely.

A retrieval callback failure becomes an empty search result and still consumes a search attempt. An all-empty or unknown-ID finish selection falls back to accumulated evidence rather than establishing that no source answer exists. If the returned selection is empty, the pipeline retains its initial chunks.

## Protect scope and screen cloud transmissions

The retrieval callback always receives the document filter supplied by the conversation. There is no tool argument that lets the planner widen that scope. Selected IDs must already be known, so tool output cannot direct generation to an arbitrary external source.

PII screening covers the initial question/previews, returned search previews, and assistant text and tool arguments before they are included in subsequent cloud-bound history. A screening failure stops planning rather than resending the unscreened content. Full evidence remains local until the normal generation layer prepares its own screened prompt.

These controls constrain available actions and transmissions. Policy text is still untrusted input, and prompts instruct the planner to treat excerpts as evidence rather than commands. That instruction is not a complete prompt-injection defense. Local diagnostic tool records can contain the original parsed arguments and should be treated as potentially sensitive administrative data.

## Inspect behavior and judge the benefit

`AgentResult` returns selected chunks, clarification fields, planning/search counters, accumulated planning tokens, elapsed time, tool records and a stop reason. Search tool records include returned chunk IDs, making it possible to see whether an additional query found the missing policy or only repeated previous evidence.

The pipeline carries these diagnostics into the admin inspector. The selected candidate order and generation-inclusion labels then show whether a passage reached the answer model, which is essential when investigating a topic omission. Planning usage is recorded separately from answer-generation usage.

The feature is useful when targeted evidence gathering outweighs its extra cost. It is not a replacement for good ingestion or retrieval, and it cannot guarantee better answers: preview limits, planner mistakes, evidence fitting and generation can each lose relevant details. The [paired evaluation](../evaluation/RESULTS.md#bounded-agent-comparison) measures standard and agent answers on the same questions rather than assuming that more model calls imply improvement.

Those results describe the agent under its recorded limits and configuration, rather than the best performance any agent configuration could achieve. More suitable visibility and search budgets may improve particular answers, while overly restrictive or overly broad inputs can both reduce quality. The current benchmark does not establish how much changing those limits would improve performance.

## Code map

| File | Responsibility |
|---|---|
| [`bounded_agent.py`](bounded_agent.py) | Define tools, validate actions, run the planning loop and assemble evidence |
| [Pipeline agent node](../pipeline/nodes/agent_node.py) | Supply shared resources, preserve retrieval scope and translate results into graph state |
| [Pipeline graph](../pipeline/graph.py) | Route agent clarification or continue to answer generation |
| [Generation layer](../generation/README.md) | Fit selected evidence and produce the final cited answer |
