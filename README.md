# VeritasRAG

**An evidence-grounded HR policy assistant with hybrid retrieval, conversational follow-ups, bounded agent search, and measurable answer quality.**

VeritasRAG turns policy documents into searchable evidence and answers questions with document, section and page references. It brings ingestion, retrieval, generation, verification, authentication, operational monitoring and evaluation into one application, with a Streamlit interface backed by FastAPI.

The project explores a practical question: how do you make a document assistant useful and inspectable beyond a single PDF-to-chat demonstration? Its design keeps source evidence traceable, makes retrieval and model decisions visible, and evaluates both answer quality and the cost of additional agent planning.

The application handles the work around answering a question as well: keeping indexes consistent when documents change, preserving conversation scope, fitting evidence within model budgets, and repairing failed drafts. Documentation explains these choices, automated tests check their behavior, and saved evaluation reports show how the resulting answers perform alongside their latency and token usage.

[Watch the VeritasRAG demo video](https://youtu.be/VETrYkq48xU)

## Why VeritasRAG?

Uploading a PDF to a capable LLM works well for occasional questions. A reusable policy assistant needs to address several additional challenges:

- **Context limits:** The complete corpus shares a finite context window with the question, conversation and generated answer. As the collection grows, supplying everything becomes impractical. VeritasRAG retrieves relevant passages and fits them within an explicit evidence budget.
- **Cost and latency:** Repeatedly sending complete documents consumes input tokens, including unrelated content. Focused retrieval reduces that input; semantic caching and local/cloud routing can also avoid cloud generation calls.
- **Changing policies:** Fine-tuning requires preparing training examples, training and validating a model, with further work when its learned information becomes outdated. It can improve behavior, but does not automatically provide current facts or reliable citations. VeritasRAG updates indexed policy content without retraining the answer model.
- **Traceability and quality:** A large context window alone does not guarantee that an answer uses the correct clause or preserves its exceptions. VeritasRAG provides document, section and page references, request-level evidence inspection, and evaluation of grounding, correctness and completeness.

Retrieval does not eliminate hallucinations. The project combines evidence-focused generation, citation checks and offline evaluation to make answer quality measurable.

## What you can do

- Upload PDF, HTML or text policies, track ingestion jobs, and replace or delete documents.
- Ask questions across the corpus or within a document, then inspect cited source passages.
- Continue a conversation: a local or cloud rewriter resolves follow-ups before retrieval.
- Choose standard mode or bounded agent mode, which can search for missing evidence before answering.
- Reuse eligible answers through a version-aware semantic cache.
- Route suitable standard-mode requests to a local model to reduce cloud generation calls, while using cloud generation when the routing checks do not pass.
- Use separate user and admin credentials. Admins can also chat, inspect requests, view latency and usage metrics, and manage documents and maintenance.

For example, a user can ask, “Summarize half-pay leave, paternity leave, and children's education allowance,” then follow up with “Who is eligible for the second one?” The rewriter resolves the reference; retrieval finds policy evidence; generation answers from the excerpts that fit its input budget. Sources remain available alongside the answer.

## Measured results

The benchmark contains **60 questions** drafted by an LLM and **manually reviewed against the IIMA HR Policy Manual 2023**. Review covered the questions, reference answers, required facts and supporting quotations, checking amounts, eligibility rules and conditions against the source PDF. It covers direct facts, comparisons, multi-section questions, six two-turn conversations and four unavailable-information cases. The annotated references and saved generated answers support question-by-question comparison, rather than relying only on an aggregate score.

| Standard pipeline metric |   Mean | Cases |
| ------------------------ | -----: | ----: |
| Faithfulness             | 0.9045 |    55 |
| Context precision        | 0.8406 |    56 |
| Context recall           | 0.8571 |    56 |
| Required-fact coverage   | 0.8098 |    56 |
| Factual correctness F1   | 0.6857 |    56 |

Faithfulness measures whether generated claims are supported by the supplied evidence. Context precision measures the ranking of useful evidence; context recall measures support for the reference answer. Required-fact coverage checks completeness, while factual F1 compares generated and reference claims. These are judge-based scores, not percentages of questions answered correctly or conventional Precision@K/Recall@K.

Factual F1 evaluates agreement between individual generated and reference claims, so its mean of 0.6857 is not an answer-level accuracy of 68.57%. An answer can contain supported statements while omitting details expected by the reference, and an LLM judge can also make inconsistent assessments. The results therefore combine factual F1 with grounding, coverage and source-based answer review. The [judge-results analysis](evaluation/RESULTS.md#interpreting-judge-results) examines specific disagreements, while the [answer comparison](evaluation/results/answer_comparison_cloud_v2.md) lets readers assess the responses themselves.

The system produced substantive answers for 55 of 56 answerable cases and handled all four expected refusals appropriately. Faithfulness is undefined for the one answerable case that received a refusal.

On the **same 16 comparison and multi-section questions**, agent mode improved context precision from 0.8513 to 0.9062 and factual F1 from 0.6656 to 0.7137, but reduced required-fact coverage from 0.8396 to 0.7125. It used about 3.05 times the recorded cloud tokens and 2.20 times the latency excluding deliberate quota waits. Extra planning recovered useful evidence in some cases; it was not a uniform improvement over standard mode.

These agent results reflect deliberately bounded inputs, including 600-character passage previews and capped planning messages. Larger previews and coordinated message/evidence budgets may improve coverage when important conditions are hidden from the planner, at the cost of more input tokens and potentially more distracting evidence. Higher limits have not been evaluated here and do not guarantee better answers. The [agent design guide](agent/README.md#previews-balance-visibility-and-planning-cost) explains how these limits interact.

These results used cloud generation and cloud rewriting with `openai/gpt-oss-120b`, a cloud-only routing override, and semantic-cache bypass. Normal application routing can choose local generation. Generation used Groq's free tier; RAGAS judging used the Developer plan. The benchmark uses one manual, and generation and judging use the same model. Individual judge disagreements are documented rather than treated as ground truth.

Read the [full results](evaluation/RESULTS.md), [question-by-question answers](evaluation/results/answer_comparison_cloud_v2.md), or [evaluation workflow](evaluation/README.md) for the evidence behind these numbers. A separate 30-question regression dataset is available; it is not included in the reported scores or automatically run by CI.

## How it works

```mermaid
flowchart TD
    U[Streamlit chat and admin dashboard] --> API[FastAPI and bearer authentication]
    API --> ING[Extract, detect sections and chunk]
    ING --> EMB[Local Ollama embeddings]
    EMB --> Q[Qdrant vectors and metadata]
    ING --> B[BM25 keyword index]
    API --> RW[Resolve conversational follow-up]
    RW --> CACHE{Eligible semantic cache hit?}
    CACHE -->|Yes| RESP[Answer with source references]
    CACHE -->|No| RET[Hybrid retrieval, RRF fusion and reranking]
    Q --> RET
    B --> RET
    RET --> MODE{Selected mode}
    MODE -->|Standard| ROUTE[Local or cloud routing]
    MODE -->|Agent| AG[Bounded evidence-gathering tools]
    AG --> CLOUD[Cloud generation]
    ROUTE --> GEN[Local or cloud generation]
    CLOUD --> CHECK{Draft passes citation gate?}
    GEN --> CHECK
    CHECK -->|Yes| RESP
    CHECK -->|No| REPAIR[One repair using the same evidence]
    REPAIR --> RECHECK{Repaired draft passes?}
    RECHECK -->|Yes| RESP
    RECHECK -->|No| FALL[Fallback response]
    API -.-> DB[SQLite records and operational metrics]
    API -.-> OBS[Structured logs and recent request traces]
```

**Ingestion preserves source context.** Layout-aware PDF extraction retains pages and Markdown structure. Heading ancestry supplies section labels, then recursive splitting creates overlapping bodies of 350 embedding tokens with 60-token overlap. Chunks retain document, section and page metadata. The Nomic tokenizer sizes embedding inputs; generation prompt budgets use a separate token counter.

**Retrieval combines complementary signals.** Dense search handles semantic similarity; BM25 handles keywords and policy terminology. Each retrieves candidates, reciprocal rank fusion combines them, and a cross-encoder reranks the union. Dense and keyword retrieval currently run sequentially. Standard mode returns the top five candidates before whole-chunk prompt-budget fitting.

**Conversation history is used to resolve the question.** Follow-up rewriting uses recent exchanges to produce a standalone question. The final answer model receives that question and selected evidence, rather than the full conversation history. Rewrite failures request clarification before retrieval.

**Routing makes the local/cloud trade-off explicit.** Standard mode uses the top reranker relevance signal, its separation from the next result, query length and entity count. All four checks must pass for local generation; otherwise it uses the cloud. Local generation avoids that cloud answer call, although a cloud rewrite may still be needed for a follow-up. The signals are configurable heuristics, not calibrated correctness probabilities, and local CPU generation can be slower. Active agent requests use cloud generation. See the [pipeline guide](pipeline/README.md) for request orchestration and caching.

**Agent mode gathers evidence rather than taking external actions.** It starts with retrieval results and can make at most two additional searches over three planning calls. Its tools search policy text, select evidence, or request clarification. Topic-aware ordering helps spread limited generation context across the selected topics. Mode selection is explicit; questions are not automatically switched to agent mode.

**Verification has a deliberately limited contract.** The online gate checks citations on factual sentences and rejects invalid references and truncated output. A failed draft gets one targeted repair using the same evidence, then falls back if it still fails. The gate does not prove semantic entailment or numeric correctness. NLI verification and literal numeric matching are not part of the current system; semantic quality is assessed separately through evaluation.

An earlier implementation used a small sentence-level NLI verifier, but low entailment scores on supported policy answers made threshold-based acceptance unreliable for this application. It was replaced with the explicit citation gate and offline semantic evaluation; the [verification guide](verification/README.md#why-citation-checks-instead-of-an-nli-verifier) explains that trade-off.

## Technology choices

| Responsibility                                 | Implementation                                                                     |
| ---------------------------------------------- | ---------------------------------------------------------------------------------- |
| PDF and non-PDF extraction                     | PyMuPDF layout analysis; Unstructured                                              |
| Chunking                                       | Section-aware recursive splitting with the Nomic tokenizer                         |
| Local embeddings                               | Ollama `nomic-embed-text`, 768 dimensions                                          |
| Dense and keyword search                       | Qdrant and `rank-bm25`                                                             |
| Reranking                                      | `cross-encoder/ms-marco-MiniLM-L-6-v2`                                             |
| Local generation                               | Ollama `llama3.1:8b`                                                               |
| Cloud generation, rewriting and agent planning | Groq `openai/gpt-oss-120b`                                                         |
| Orchestration                                  | LangGraph; LangChain text splitting                                                |
| Records and authentication                     | SQLite, SQLAlchemy and hashed bearer tokens                                        |
| Cloud transmission screening                   | Presidio and spaCy with Indian identifier recognizers                              |
| API and interface                              | FastAPI and Streamlit                                                              |
| Observability                                  | Structured logs, persistent operational metrics, recent traces; optional LangSmith |
| Evaluation and automation                      | RAGAS, pytest, GitHub Actions and Docker Compose                                   |

Qdrant stores searchable vectors and their source metadata; SQLite stores application records such as conversations, credentials, document revisions, jobs and query metrics. They serve different purposes. BM25 stays in process and persists to disk, avoiding an additional keyword-search service for this modest corpus.

Model identifiers and deployment settings are documented in [.env.example](.env.example). Changing the embedding model also requires reviewing the tokenizer and vector dimension and rebuilding the affected indexes. Replacing a generation model requires checking its interface, context budget and routing behavior.

## Run locally with Docker

The documented setup uses Docker Desktop on Windows, with Ollama running on the host. No NVIDIA GPU is required. The project was developed for a 16 GB RAM laptop, but local generation, reranking and PDF layout analysis still consume memory and CPU. Close unnecessary applications and expect local generation to be slower than cloud generation. Docker builds require several GB of disk space for dependencies and images.

### 1. Prepare the services and models

Install Docker Desktop with Linux containers and Ollama, then obtain a Groq API key with access to the configured cloud model. From the repository root in PowerShell:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.1:8b
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. Leave the optional LangSmith key blank unless you want external tracing. Ollama must be running before ingestion or local model calls. The default Ollama address inside Compose is `host.docker.internal`; the Qdrant address is the Compose service name.

### 2. Build and start

```powershell
docker compose up --build -d
docker compose logs -f fastapi-backend
```

The first build downloads Python dependencies. Startup may also download the reranker and tokenizer assets; the Hugging Face cache is retained in the `hf_cache` volume. Missing SQLite tables and Qdrant collections are created automatically. A missing BM25 index is expected before the first ingestion.

Wait for API startup to complete. Pressing Ctrl+C while following these detached-service logs stops the log viewer, not the services.

| Interface         | Address                      |
| ----------------- | ---------------------------- |
| Streamlit         | http://localhost:8501        |
| API documentation | http://localhost:8000/docs   |
| Health report     | http://localhost:8000/health |

### 3. Create credentials

```powershell
docker compose exec fastapi-backend python scripts/create_api_key.py --role admin
docker compose exec fastapi-backend python scripts/create_api_key.py --role user
```

Save each printed token; the database stores its hash, not the recoverable token. The admin token can chat and access the dashboard. The user token can chat and manage its own conversations. Tokens are application credentials, not cloud-provider keys.

### 4. Upload a policy and ask a question

Open Streamlit, sign in with the admin token, and use **Admin Dashboard > Documents** to upload an extractable-text PDF, HTML or text file up to 50 MiB. For the [2023 benchmark PDF](data/documents/iima_2023_hr_policy.pdf), use the exact logical name `IIMA_2023_HR_Policy` to match the evaluation datasets. Wait for the ingestion job to complete; refresh its status if needed.

The PDF does not need to be copied into `data/documents` for UI upload. That folder can hold multiple source documents; placing a file there does not ingest it automatically. The filename and logical document name are separate: `iima_2023_hr_policy.pdf` is the source file, while `IIMA_2023_HR_Policy` is the case-sensitive name used to register and filter its chunks. Keep only one edition of the policy ingested at a time to avoid mixing rules from different years. When changing editions, replace the existing document under the same logical name or delete it before ingesting the replacement. Follow the [evaluation prerequisites](evaluation/README.md#running-the-evaluation) when reproducing the benchmark.

Open Chat, choose a document scope for a new conversation, and ask a policy question. Inspect its sources and try a follow-up. Standard mode is the normal starting point; select agent mode explicitly to try additional evidence gathering. Admins can inspect the request and backend timings in the dashboard.

Re-uploading under the same logical document name replaces that document's indexed content. Documents and application records survive service restarts through the mounted `data/` and `qdrant_storage/` folders. Closing Streamlit does not delete them. Recent detailed request traces are held in memory and reset with the API process.

### Stop and restart

```powershell
docker compose down
docker compose up -d
```

`down` removes the containers and network while retaining the default persistent folders and named model-cache volume. Use `docker compose up --build -d` after changing application code or dependencies. No database reset or re-ingestion is needed for an ordinary restart.

## Testing and CI

The offline suite contains **201 passing unit and local integration tests** in the recorded local run. Integration tests use temporary SQLite, embedded Qdrant, BM25 and mocked model calls. They do not require Docker, running Ollama, real cloud credentials or a source PDF.

For a native test environment with Python 3.11:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest tests/unit tests/integration
```

Dependency installation requires network access; the test executions mock external model services. The [manual smoke-test checklist](evaluation/streamlit_manual_test_cases.md) exercises the running application separately. RAGAS evaluation calls cloud models and is not part of this offline test command.

The [GitHub Actions workflow](.github/workflows/ci.yml) runs tests on pushes and pull requests. Relevant dependency, Docker and workflow changes also trigger API/UI image builds. Manual dispatch runs those build checks too. CI does not publish images, deploy the application, or run paid model evaluation. Hosted workflow success is established by its GitHub run, separately from the recorded local test result.

## Design boundaries

VeritasRAG is a working local application with explicit trade-offs:

- Extraction and section detection depend on document structure. Scanned PDFs need OCR, which is disabled in the current PDF path. Page boundaries and token budgets can separate related rules or table content.
- Citation presence establishes a reference, not that the cited passage proves the claim. Answers can still omit conditions or confuse related policies; source inspection and offline evaluation remain important.
- Presidio screening applies to cloud transmission copies, while locally stored evidence remains intact. Detection can miss sensitive text or redact policy terminology incorrectly; it is not a guarantee of anonymization.
- The local deployment uses one API worker, an in-process ingestion queueing lock and separate SQLite, Qdrant and BM25 writes. It does not provide distributed transactions, durable background workers or automatic database migrations.
- Authentication controls application operations and conversation ownership. Document scope is a retrieval filter, not per-document authorization or tenant isolation.
- The default Compose setup is for local use. Public hosting requires deployment-specific access, network and secret configuration; CI is not a deployment pipeline.

These boundaries and the measured agent trade-offs make the results easier to interpret and identify where further work would be justified by a new use case.

## Explore the implementation

Each layer has a guide explaining its workflow, design decisions and trade-offs.

| Layer                                         | Guide                                                                                                           |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Configuration                                 | [Settings](config/settings.py), [pipeline constants](config/constants.py), [environment template](.env.example) |
| Ingestion and source metadata                 | [Ingestion](ingestion/README.md)                                                                                |
| Hybrid search, fusion and reranking           | [Retrieval](retrieval/README.md)                                                                                |
| Prompt budgets and model clients              | [Generation](generation/README.md)                                                                              |
| Citation checks and repair outcomes           | [Verification](verification/README.md)                                                                          |
| Request orchestration and caching             | [Pipeline](pipeline/README.md)                                                                                  |
| Persistent records and transactions           | [Database](db/README.md)                                                                                        |
| HTTP endpoints and startup                    | [API](api/README.md)                                                                                            |
| Credentials and roles                         | [Authentication](auth/README.md)                                                                                |
| Metrics, traces and optional external tracing | [Observability](observability/README.md)                                                                        |
| Chat and administrative interface             | [UI](ui/README.md)                                                                                              |
| Bounded evidence-gathering tools              | [Agent](agent/README.md)                                                                                        |
| Datasets, generation and scoring              | [Evaluation](evaluation/README.md), [results](evaluation/RESULTS.md)                                            |

## License

Original project code and documentation are available under the [MIT License](LICENSE). Third-party policy documents, dependencies and model weights retain their respective terms and are not relicensed by this project.
