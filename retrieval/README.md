# Hybrid document retrieval

Retrieval finds policy passages that can help answer a question. It sits between query preparation and answer generation: given a question and an optional document scope, it returns ranked evidence with source metadata. It does not write the answer or establish that every requested detail has been found.

VeritasRAG combines dense semantic search with BM25 keyword search, merges their rankings through reciprocal rank fusion, and uses a local cross-encoder to select the final candidates. This gives the system both meaning-based matching and an exact-term signal before it commits limited generation context to particular passages.

The [ingestion layer](../ingestion/README.md#how-a-document-becomes-searchable) prepares the chunks, embeddings and keyword index used here. Retrieval searches those existing stores; it does not parse documents or create new chunks for each question.

## From question to ranked evidence

```mermaid
flowchart TD
    A[Resolved question and optional document scope] --> B[Embed question locally]
    B --> C[Dense search in Qdrant]
    A --> D[BM25 keyword search]
    D --> E[Fetch keyword-hit payloads from Qdrant]
    C --> F[Merge both ranked lists by chunk ID using RRF]
    E --> F[Merge both ranked lists by chunk ID using RRF]
    F --> G[Cross-encoder reranks the combined candidates]
    G --> H[Retain top candidates and compute routing signals]
    H --> I[Return evidence, source metadata and retrieval time]
    I --> J[Downstream evidence selection and prompt budgeting]
```

The entry point is [`retrieve()`](pipeline.py#L37). Dense and keyword search use the same question and document-name filter. They execute sequentially, with dense search completing first; the diagram shows their logical paths into fusion. The function returns a `RetrievalResult` and separate `RoutingSignals`.

Retrieval is synchronous because it includes blocking service requests and local model inference. The orchestration layer runs it in a worker thread so it does not block the asynchronous event loop.

The search paths could run concurrently because neither needs the other's results. That would overlap their latency, but requires an implementation change; the existing worker-thread wrapper offloads the whole retrieval operation rather than parallelizing its stages.

## Why use both dense and keyword search?

### Dense search matches meaning

[`retrieve_dense()`](dense_retriever.py#L12) embeds the question through the shared local embedding service, currently Ollama's `nomic-embed-text`, and searches the policy collection in Qdrant. Query and document embeddings must use compatible models and vector dimensions.

Dense search can retrieve a passage even when the question uses different wording. For example, a question about time off after the birth of a child may be relevant to a passage titled “Paternity Leave,” despite limited exact wording overlap.

The vector store uses cosine similarity and applies the document-name restriction within the search. Returned payloads provide the text and citation metadata. Points without source text are skipped and logged.

Semantic similarity is useful but can also favor closely related policies. A passage about commuted leave may resemble a half-pay-leave question without directly stating the requested entitlement. Similarity therefore identifies candidates rather than proving that a passage answers the question.

### BM25 preserves an exact-term signal

[`retrieve_sparse()`](sparse_retriever.py#L13) searches the in-memory BM25 index built during ingestion. Keyword matching helps preserve distinctive policy names, abbreviations and terms that might otherwise be overshadowed by broadly similar passages.

The keyword side uses lowercase whitespace tokenization. It is called sparse retrieval because matching is based on terms rather than dense embedding vectors; this implementation uses a separate BM25 index, not a sparse-vector collection in Qdrant.

BM25 returns chunk IDs and scores. Retrieval then fetches their text and metadata from Qdrant and restores BM25 ranking order, because an ID lookup need not return records in the requested order. It checks the document scope again and skips missing points or payloads without text.

Using Qdrant payloads for both paths gives the rest of the pipeline one evidence contract. The trade-off is that keyword retrieval also depends on Qdrant being available and aligned with the BM25 index. An uninitialized BM25 index simply contributes no keyword candidates; the dense path can still operate. Other service failures propagate rather than silently becoming an empty successful search.

Hybrid retrieval reduces reliance on either matching method alone. It does not guarantee complete answers: both methods can miss a passage, and keyword tokenization remains sensitive to punctuation and wording.

## Rank fusion avoids comparing incompatible scores

Cosine similarity and BM25 relevance have different numerical scales. Adding their raw values would make the result depend on those scales rather than the agreement between the two retrieval methods.

[`fuse_rrf()`](rrf_fusion.py#L13) instead uses reciprocal rank fusion (RRF). Each chunk receives a contribution from its position in each list:

```text
RRF score(chunk) = sum of 1 / (k + rank) across lists containing that chunk
```

Ranks start at 1 and the current smoothing parameter `k` is 60. A passage found by both methods receives two contributions; a passage found by only one method remains eligible. For example, a chunk ranked first in dense search and third in BM25 receives `1/61 + 1/63`.

Chunks are merged by ID so the same passage is not returned twice. The fused copies retain both original retrieval scores where available. Equal fusion scores are ordered by chunk ID for deterministic tie-breaking, and duplicate IDs within either input list are rejected as an invalid stage contract.

RRF is a simple choice that avoids learning weights or calibrating two score distributions. Its trade-off is that ranks discard score magnitude: a large similarity gap and a very small one can produce the same rank contribution.

In this implementation, RRF retains the entire unique candidate union. There is no additional fusion cutoff before reranking. Its ordering also provides a consistent starting order for candidates with equal reranker scores.

## Reranking asks a more specific relevance question

[`rerank()`](reranker.py#L33) uses `cross-encoder/ms-marco-MiniLM-L-6-v2`. Unlike an embedding search, which compares separately encoded vectors, a cross-encoder processes each question and passage together. This lets it assess their relationship more directly after the initial search has reduced the corpus to a candidate set.

The model scores the combined candidates in one `predict()` invocation, sorts them by descending score and returns up to the requested `top_n`. Earlier scores and citation metadata are retained on copied chunks; the input objects are not mutated.

The contextual header is removed from the passage before scoring when it matches the stored prefix. This directs reranking toward the policy body rather than allowing document and section labels alone to dominate relevance. The original text and header remain available downstream. A continuation passage that relies heavily on its heading can consequently be harder to rank from its body alone.

The model is loaded lazily and reused within the process. A `warmup()` function allows startup code to load it before requests arrive. This keeps inference local and avoids a cloud reranking call, while adding local model memory use and CPU work.

### What a negative reranker score means

Reranker scores are relevance logits, not percentages. Negative values are valid, and a score of `-0.8` ranks above `-4.0`. A negative score does not itself mean “reject this passage,” just as a positive score does not guarantee factual support.

No absolute reranker-score cutoff is applied here. The top candidates can therefore include weak matches when the corpus contains little relevant information. Abstention and answer checks belong downstream.

The cross-encoder has its own tokenizer and input limit. Long question/passage pairs can be truncated by the model wrapper even when a passage fits the ingestion tokenizer's chunk budget. Its relevance score is also not a measure of multi-topic coverage: several highly ranked chunks can all address the same part of a question.

## Candidate counts and generation context are different limits

The defaults in [`config/constants.py`](../config/constants.py) separate broad candidate search from the smaller evidence set returned to orchestration:

| Setting | Current default | Meaning |
|---|---:|---|
| `RETRIEVAL_TOP_K` | 60 | Maximum candidates requested from each search path |
| `RRF_K` | 60 | Rank-smoothing parameter, not a candidate count |
| `RERANK_TOP_N` | 5 | Maximum reranked chunks returned by a standard retrieval call |

With 60 candidates from each path, the fused union can contain up to 120 unique chunks. Every supplied fused candidate is scored by the reranker before the final five are selected. The function accepts overrides for candidate and output counts.

A five-chunk result does not mean five chunks will necessarily reach the answer model. Generation applies its own whole-chunk evidence and total-prompt budgets. The current evidence budgets are 1,200 tokens for local generation and 1,800 for cloud generation; these use a different counter from ingestion. Prompt assembly may retain only a prefix of the ranked evidence.

Larger candidate pools can improve the chance of finding a useful passage but increase reranking work. Larger final outputs consume more prompt space and may add distracting material. The defaults are bounded engineering choices, not a universal optimum for every corpus or model.

## Source metadata and score meanings

[`RetrievedChunk`](schemas.py#L7) carries chunk and document IDs, document name, section, page number, source type, text and contextual header. These fields stay attached throughout fusion and reranking so downstream components can build citations without reconstructing source identity from prose.

It also keeps the scores produced by each stage:

| Field | Interpretation |
|---|---|
| `dense_score` | Cosine similarity from vector search |
| `sparse_score` | BM25 term relevance |
| `rrf_score` | Combined rank contributions |
| `rerank_score` | Cross-encoder relevance logit used for final ordering |

The scores are rounded for storage and diagnostics and are not interchangeable. A chunk found only through one search path can legitimately lack the other path's score. Preserving these signals helps explain why a passage entered the pool and how its final position changed.

`RetrievalResult` contains the question, final candidates and elapsed retrieval time. The measured time includes query embedding, both search paths, payload fetching, fusion, reranking and routing-signal computation. It excludes subsequent answer generation.

## Retrieval informs routing without selecting the agent

After reranking, the retrieval pipeline produces four signals for the downstream local/cloud router:

| Signal | How it is calculated | Intended use |
|---|---|---|
| `top1_score` | Sigmoid of the leading reranker score | Strength of the best relevance match |
| `score_gap` | Difference between the top two sigmoid-transformed scores | Separation from the runner-up |
| `query_length_tokens` | Question length measured with `tiktoken`'s `cl100k_base` | Lightweight question-complexity proxy |
| `entity_count` | Number of entities from the optional shared NLP engine | Another question-complexity proxy |

With only one result, the gap is zero because there is no runner-up comparison. If no NLP engine is supplied, the entity count is zero. Empty questions return immediately with no candidates; empty result sets produce default routing signals.

The sigmoid maps relevance logits into a bounded range but does not calibrate them as probabilities of a correct answer. Likewise, question length and entity counts are heuristics rather than a semantic difficulty assessment. Routing thresholds need to be interpreted against the chosen model and corpus.

Using `tiktoken` here is separate from sizing embedding inputs: it defines a consistent routing-length feature, not the number of tokens the embedding model will receive. The [ingestion tokenizer](../ingestion/README.md#token-counts-follow-the-embedding-model) controls chunk-size estimates.

### Why reserve local generation for simpler questions?

The configured generation defaults are `llama3.1:8b` through local Ollama and `openai/gpt-oss-120b` through Groq for cloud generation. These are separate from the embedding and reranking models. The model names can be overridden through `ollama_model` and `groq_generation_model` in [settings](../config/settings.py#L10).

The routing design reserves local generation for short questions with a strong, clearly separated evidence match. This reduces cloud usage for simpler requests while directing less certain or more involved requests to the larger cloud model. Local inference also consumes laptop resources and may be slower than a cloud call, so local routing is not itself a latency guarantee.

The intended heuristic settings are:

| Local-routing check | Threshold | Design rationale |
|---|---:|---|
| Leading sigmoid-transformed relevance score | Greater than 0.85 | Require a relatively strong best match before using the smaller local generator |
| Gap between the first two transformed scores | Greater than 0.20 | Favor a clearly leading passage rather than several similarly ranked candidates |
| Question length | Fewer than 25 routing tokens | Favor concise questions as a rough proxy for simpler requests |
| Named entities | Fewer than 3 | Favor questions with fewer distinct named references |

All four checks must pass. These values express a conservative routing policy; they are not calibrated accuracy guarantees or established optimal thresholds. A small score gap can also mean two equally useful passages, and a short question can still be difficult. Threshold selection therefore needs local-versus-cloud quality and latency measurements for the chosen models and corpus, rather than interpreting the numbers as certainty.

The [deterministic router](../pipeline/router.py) owns backend selection, and standard versus agent mode is selected separately. Retrieval does not automatically activate the agent for multi-topic questions. Active agent execution uses cloud generation because its final evidence selection can differ from the initial retrieval used to calculate these signals.

## Standard and agent use the same search foundation

Standard mode performs the initial retrieval and passes its selected candidates onward. Answer repair uses the same evidence; it does not automatically widen retrieval from five to seven chunks.

Bounded agent mode starts with those results and can request additional focused searches through the same retrieval foundation. The agent layer owns search limits, evidence grouping and final selection. A focused search can recover a missing topic, but neither the cross-encoder nor the standard top-five selection reserves one slot per topic.

This separation keeps retrieval reusable: it ranks evidence for a supplied question, while orchestration decides whether to gather more evidence and generation decides how much can fit. The [evaluation results](../evaluation/RESULTS.md#bounded-agent-comparison) compare the resulting standard and agent behavior on the same multi-section and comparison questions.

## Responsibilities and files

| File | Responsibility |
|---|---|
| [`pipeline.py`](pipeline.py) | Coordinate hybrid retrieval, reranking, timing and routing signals |
| [`dense_retriever.py`](dense_retriever.py) | Embed the question and retrieve scoped semantic matches |
| [`sparse_retriever.py`](sparse_retriever.py) | Retrieve keyword matches and hydrate their source payloads |
| [`rrf_fusion.py`](rrf_fusion.py) | Merge candidate rankings by chunk identity |
| [`reranker.py`](reranker.py) | Load the local cross-encoder and reorder candidates by joint relevance |
| [`schemas.py`](schemas.py) | Define evidence, retrieval results and routing signals |

Retrieval quality depends on both source preparation and selection. Correct page and section metadata make evidence traceable, complementary searches broaden candidate discovery, and reranking prioritizes relevance. None of these stages alone verifies the answer or guarantees that all conditions and requested topics are covered.
