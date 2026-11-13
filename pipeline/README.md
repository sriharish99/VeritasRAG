# Query orchestration

The pipeline coordinates everything that happens between receiving a question and returning an answer. It brings together conversation rewriting, answer caching, retrieval, optional agent planning, generation and verification. Each layer performs its own task; the pipeline determines the order, passes information between them and handles the alternative paths.

A simple question may be answered from cache. A follow-up may first need its subject resolved from conversation history. A multi-topic question in agent mode may need additional evidence searches. A draft that fails the citation gate may need one repair. The pipeline makes these paths explicit through a LangGraph state graph, so the system follows a bounded workflow rather than letting a model decide the entire request lifecycle.

## Follow a request through the system

```mermaid
flowchart TD
    A[Load request, conversation history and document scope] --> B[Resolve the question]
    B -->|Clarification needed| R[Prepare and save the response]
    B -->|Question ready| C[Check semantic answer cache]
    C -->|Hit| R
    C -->|Miss or bypass| D[Retrieve ranked evidence]
    D --> E{Selected mode}
    E -->|Standard| F[Choose generation backend]
    E -->|Agent| G[Gather additional evidence if needed]
    G -->|Clarification needed| R
    G -->|Continue with available evidence| F
    F --> H[Generate a draft]
    H --> I[Verify the draft]
    I -->|Pass or neutral| J[Prepare accepted answer and attempt caching]
    J --> R
    I -->|First failure| K[Repair with the same evidence]
    K -->|Usable replacement| I
    K -->|Unusable replacement| R
    I -->|Fallback or repair exhausted| R
    R --> Z[Return answer or clarification]
```

The rest of this document follows that journey. The entry point for graph construction is [`build_graph()`](graph.py#L67), while [`build_initial_state()`](schemas.py#L64) prepares the information needed for each request.

## 1. Establish the conversation context

Before the graph runs, initialization loads the conversation's history and document restriction when a conversation store and ID are available. This establishes both what the user has already discussed and which documents the request may search. If history loading fails, the request fails rather than silently continuing without its document restriction.

These values travel through the graph in [`PipelineState`](state.py#L16). Nodes return updates to this shared state, allowing later stages to use earlier results without recreating them. The state preserves the original user wording separately from the active question, so the system can search with a resolved question while displaying and saving what the user actually asked.

For example, a conversation might contain:

```text
User: What is the maternity leave entitlement?
Assistant: ...
User: What eligibility conditions apply to it?
```

The final message needs context before it can become a useful search query. The [rewrite node](nodes/query_rewrite_node.py) asks the configured local or cloud model to replace references such as “it” with the intended policy. Its instructions preserve the current request and avoid introducing conditions merely because a previous answer mentioned them. Previous answers help identify the subject; they are not treated as verified policy evidence.

First turns pass through without a rewrite call. For later turns, the node considers up to six recent user/assistant pairs and removes the oldest pairs as needed to fit its estimated 2,048-token input budget. Already standalone questions should be returned unchanged. Cloud-bound history and question text are screened before transmission.

Once resolved, the standalone question is used for cache lookup, retrieval, planning and generation. The final answer model receives that question and selected evidence, without receiving the conversation history again. This avoids duplicating history tokens and keeps the answer grounded in retrieved documents. The corresponding trade-off is dependence on rewrite accuracy: a technically successful rewrite can still misinterpret the user's intent.

If rewriting cannot produce a usable question, the pipeline asks the user to restate it before any evidence search. This includes an ambiguous-reference sentinel, empty or truncated output, an oversized input, or a screening or client failure. The state records `rewrite_failed` and `needs_clarification`, and the graph proceeds directly to response assembly. The user's reply starts a new request with the saved conversation context; there is no suspended graph waiting for input.

## 2. Reuse an answer when it is safe to do so

With a resolved question, the next opportunity is to avoid generating an answer unnecessarily. The [cache node](nodes/cache_node.py) embeds an eligible question locally and asks [`SemCache`](cache.py#L72) for a sufficiently similar previously accepted answer. A hit goes directly to response assembly, skipping retrieval, planning, generation and verification.

Reuse requires more than similarity. The stored entry must be unexpired, match the current corpus-version hash, have a passing citation verdict, and contain an answer, model metadata and parseable citation records. The default similarity threshold is 0.95 and the lifetime is seven days. These checks prevent ordinary reuse across document revisions and exclude neutral abstentions from the cache.

Document-scoped requests bypass reuse because cache entries do not have a document-scope key. The cache also guards against unresolved conversational references. If the corpus version is unavailable, reads and writes are disabled; a cache lookup error becomes a miss so the request can continue normally. An embedding failure itself propagates because the cache node cannot perform its search.

On a miss, the question embedding stays in state for possible cache insertion after verification. This is answer caching, not a general embedding cache: dense retrieval still makes its own embedding call, and embeddings are not memoized across requests. A scoped request bypasses the cache embedding step and normally has no retained embedding for insertion.

There are two important consequences of this design. First, semantic similarity is not exact question equivalence, so closely worded questions about different conditions can still be difficult to distinguish. Second, entries are not separated by standard and agent mode: an eligible agent-mode request can receive a cached answer without running the planner. The [evaluation workflow](../evaluation/README.md#experiments-and-comparison) disables cache reuse when comparing those modes.

Expiry and corpus-version checks govern reuse; physical cleanup is separate. Scheduled maintenance removes expired points, and explicit cache clearing recreates the cache collection and its indexes. The underlying search examines a limited set of nearby entries before checking their corpus versions, so stale candidates can cause a miss even when a valid entry exists farther down.

## 3. Gather evidence for the resolved question

When no reusable answer is available, the [retrieval node](nodes/retrieval_node.py) runs hybrid retrieval with the conversation's document filter. It returns up to five reranked candidates by default, along with signals used later for backend routing. The [retrieval README](../retrieval/README.md#from-question-to-ranked-evidence) explains how dense search, BM25, fusion and reranking produce this evidence.

What happens next depends on the explicitly selected mode:

| Mode | Evidence-gathering behavior |
|---|---|
| Standard | Continue with the initial ranked candidates |
| Agent | Let the bounded planner inspect the initial results and request focused searches before selecting evidence |

The graph does not infer mode from topic count, entity count or retrieval scores. In standard mode, the agent node simply passes through. In agent mode, the [agent node](nodes/agent_node.py) provides the planner with a retrieval callback that preserves the same document scope for every additional search.

Planning is bounded to two extra searches and three planning calls by the current configuration. The separate [agent implementation](../agent/README.md#select-evidence-across-topics-before-spending-the-context-budget) owns topic grouping and evidence ordering; the pipeline records its selected chunks, calls, token usage, tool activity and stop reason. A non-empty selection replaces the initial evidence. If the planner asks for clarification, the graph stops before answer generation; otherwise, it can continue with available evidence even after a bounded stop or planning error.

The purpose of the extra searches is to recover information missing from the initial results. Their cost is additional calls, latency and selection decisions. Accumulating more candidates does not mean all of them reach the answer model: generation still applies its evidence budget.

## 4. Choose a model and generate the answer

After evidence gathering, the [routing node](nodes/router_node.py) determines which generation backend to use. Standard mode uses [`DeterministicRouter`](router.py#L21), which selects local generation only when all four configured checks pass: a strong leading relevance score, a clear gap to the runner-up, a short question and a low entity count. Otherwise it chooses cloud generation.

This policy reserves the smaller local model for apparently simpler requests with a clear evidence match. The signals are heuristics, not calibrated confidence estimates, and local CPU inference is not necessarily faster. The [retrieval documentation](../retrieval/README.md#why-reserve-local-generation-for-simpler-questions) explains the threshold rationale in more detail.

The configured defaults are local `llama3.1:8b` through Ollama and cloud `openai/gpt-oss-120b` through Groq. Active agent execution uses cloud generation because its final selection can differ from the initial evidence used to calculate routing signals. Rewrite backend selection is independent; the API supplies it from the admin-controlled setting.

The [generation node](nodes/generation_node.py) now calls the [generation layer](../generation/README.md#from-selected-evidence-to-a-draft-answer) with the resolved question, selected evidence and backend choice. That layer screens cloud-bound text, fits complete excerpts into the prompt, generates the draft and maps citation numbers to source metadata. It returns the exact included evidence alongside the answer, so verification checks the same excerpt set that the model received.

## 5. Check the draft and repair once if needed

The [verification node](nodes/verification_node.py) checks whether generation reported truncation or invalid citation indices, then applies the sentence-level [citation gate](../verification/README.md#what-the-gate-checks). A passing result confirms that the implemented citation requirements were met; it does not establish factual correctness or complete coverage. Recognized abstentions receive a neutral verdict and do not need a repair attempt.

A failed draft has one opportunity for targeted regeneration. With `MAX_RETRY_COUNT = 1`, the graph calls the [repair node](nodes/repair_node.py), then verifies a usable replacement. There is no transition back to retrieval or agent planning.

Repair preserves the backend, evidence texts and excerpt numbering. Its prompt combines the question, evidence, failed draft and instructions matched to the failure. A truncated answer is asked to become shorter and complete; invalid or missing citations are asked to be corrected, with unsupported claims removed. Cloud-bound draft and diagnostic text are screened before transmission.

If the repair input is too large, the node can shorten or omit the failed draft while retaining the evidence. It does not silently discard excerpts to fit. Missing or misaligned evidence, an unusable repair response, or another failed verification leads to the application fallback.

This keeps the retry useful and bounded: it addresses a draft problem without paying for another evidence-gathering cycle. It also defines the limit of repair. If the selected passages do not contain the answer, regenerating against them cannot recover the missing policy. Provider-call failures inside repair produce fallback, while other pipeline exceptions can propagate to the caller rather than always becoming an answer.

## 6. Return the response and preserve its context

An accepted draft first reaches the node named [`calibration`](nodes/calibration_node.py#L21). Its role is response preparation and cache insertion; it performs no statistical calibration or confidence estimation.

A non-empty answer with verdict `pass` can be cached when a reusable question embedding and corpus version are available. Neutral abstentions and the application fallback are excluded. A citation-passing partial answer can still qualify because this gate does not measure completeness. Cache writes are awaited in a worker thread, but a write failure is logged without discarding the answer.

Every completed path then reaches the [response node](nodes/response_node.py): newly generated answers, cache hits, clarification questions and fallbacks all use the same final assembly step. Citations are renumbered by their first appearance for display, while the detailed trace retains the original answer numbering used during generation.

When a conversation store and ID are available, the node saves the original user question, displayed answer, citations, verdict and model metadata. Saving clarification and cache-hit exchanges as well as generated answers gives the next request a consistent conversation history. Persistence failures are logged rather than replacing an already available response.

The same step records diagnostics: original and resolved questions, selected route, retrieved candidates, which chunks reached generation, verification details and agent activity. This allows the inspector to distinguish finding a passage from actually supplying it to the answer model. The API adds database telemetry outside the graph; trace and conversation writes here are best-effort.

Stage timing separates rewriting, retrieval, planning, generation and verification. Repair is recorded as another generation attempt, so generation totals include its cost; rewrite and planning usage remain separate. Response timing includes conversation saving but excludes subsequent trace-writing work. Summed node timings describe pipeline work rather than the full browser-to-server round trip.

## Why use a graph and shared state?

The workflow has several legitimate shortcuts and one bounded loop. LangGraph makes those transitions visible while allowing each node to focus on a specific task. Shared resources are injected when the graph is built, and partial state updates carry evidence, decisions and diagnostics forward without making one handler responsible for the entire application.

This structure adds files and state fields compared with a basic retrieve-and-answer script. In return, cache hits, clarification, agent execution and repair follow explicit paths that can be tested independently. The graph has ten nodes: `query_rewrite`, `cache_check`, `retrieval`, `agent`, `routing_decision`, `generation`, `verification`, `repair`, `calibration` and `response`.

Blocking model and storage calls are generally moved to worker threads with `asyncio.to_thread`, keeping the asynchronous event loop available. Dependent stages still run in order; this does not make the underlying dense and keyword searches concurrent.

Request and response contracts use Pydantic, while intermediate state uses a `TypedDict`. The graph is compiled without a durable checkpoint store, so conversation persistence does not imply that an interrupted execution can resume from its last node. Durable queues, distributed transactions and provider-wide rate limiting are outside this orchestration layer.

## Code map

| File | Responsibility |
|---|---|
| [`graph.py`](graph.py) | Construct nodes and transitions |
| [`state.py`](state.py) | Define shared request state |
| [`schemas.py`](schemas.py) | Define request, response and conversation-store contracts; initialize state |
| [`router.py`](router.py) | Apply local/cloud checks and record their results |
| [`cache.py`](cache.py) | Validate cached answers and manage writes and maintenance |
| [`nodes/query_rewrite_node.py`](nodes/query_rewrite_node.py) | Resolve follow-ups or request clarification |
| [`nodes/cache_node.py`](nodes/cache_node.py) | Check for a reusable answer |
| [`nodes/retrieval_node.py`](nodes/retrieval_node.py) | Retrieve scoped hybrid evidence |
| [`nodes/agent_node.py`](nodes/agent_node.py) | Connect bounded evidence planning to graph state |
| [`nodes/router_node.py`](nodes/router_node.py) | Select the generation backend |
| [`nodes/generation_node.py`](nodes/generation_node.py) | Generate the initial draft and accumulate usage |
| [`nodes/verification_node.py`](nodes/verification_node.py) | Apply draft checks and update retry state |
| [`nodes/repair_node.py`](nodes/repair_node.py) | Generate one targeted replacement |
| [`nodes/calibration_node.py`](nodes/calibration_node.py) | Prepare accepted responses and attempt caching |
| [`nodes/response_node.py`](nodes/response_node.py) | Assemble output, save exchanges and record diagnostics |

For measured answer quality and the effects of these choices, see the [evaluation results](../evaluation/RESULTS.md).
