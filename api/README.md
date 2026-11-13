# HTTP API

The API makes VeritasRAG available to clients such as the Streamlit interface. A client sends questions, uploads documents or requests operational information over HTTP; the API validates the request, checks permissions and calls the appropriate application service. Clients do not need direct access to SQLite, Qdrant or the pipeline graph.

FastAPI provides the route definitions, dependency handling, request validation and generated API schema. The API remains separate from the UI so the same application behavior can be used by another interface or an HTTP client. Retrieval, generation and verification stay in their own layers rather than being implemented inside route handlers.

The application starts from [`main.py`](main.py). In the default local deployment it is available at `http://localhost:8000`, with interactive API documentation at `/docs` and the OpenAPI schema at `/openapi.json`.

## Prepare shared services before serving requests

The startup lifespan loads the reranker, connects to Qdrant, creates missing collections and cache payload indexes, creates missing SQLite tables, and attempts to load the saved BM25 index. It then constructs the conversation store, semantic cache, citation verifier and compiled [pipeline graph](../pipeline/README.md#follow-a-request-through-the-system).

These objects are kept on `app.state` and reused across requests. The small functions in [`dependencies.py`](dependencies.py) provide route handlers with those shared resources and request-scoped database sessions. This avoids loading models or compiling the graph for each question while keeping resource access explicit.

Core initialization failures prevent startup from completing. A missing BM25 file is allowed so a fresh installation can ingest its first document. Entity-extraction setup, optional LangSmith configuration and scheduled expired-cache cleanup log setup failures without preventing the API from starting. An entity-engine startup failure does not authorize unscreened cloud transmission: later screening still has to succeed when required.

The cleanup scheduler runs while the process is active and is stopped during shutdown. It is maintenance within this API process, not an external job service. Missing tables are created automatically, but existing schemas are not migrated; the [database README](../db/README.md#connections-transactions-and-startup) explains persistence and schema handling.

## Identify the caller before accessing application data

Most endpoints require an opaque bearer token in the request header:

```text
Authorization: Bearer <your-token>
```

The [authentication dependency](../auth/README.md#authenticate-a-request) validates the token format, hashes the credential and looks up its role in SQLite. The raw token is not stored. Tokens are created through [`scripts/create_api_key.py`](../scripts/create_api_key.py); `/auth/me` identifies an existing authenticated caller rather than issuing a token.

| Caller | Available operations |
|---|---|
| Unauthenticated | Health probe and the default API documentation/schema routes |
| User | Identity, questions, own conversations and registered document-name discovery |
| Admin | User operations plus document management, maintenance, runtime configuration, metrics and detailed traces |

Missing or invalid credentials receive HTTP 401. A valid user token attempting an administrative endpoint receives HTTP 403. Admin role permits administrative functions; it does not automatically grant ownership of another token's conversations.

Conversation access is checked against the authenticated token hash. Session IDs group conversations for the interface and are not credentials. The server checks ownership before loading messages, deleting a conversation or using it for a query, returning 404 when no matching owned conversation is found.

## Follow a question from client to answer

```mermaid
flowchart TD
    A[Client sends POST /query] --> B[Attach correlation ID and authenticate caller]
    B --> C[Validate question and requested mode]
    C --> D[Check ownership if a conversation ID is supplied]
    D --> E[Resolve server-side rewrite configuration]
    E --> F[Load conversation context and invoke pipeline]
    F --> G[Build answer or clarification response]
    G --> H[Attempt operational database trace write]
    H --> I[Return response and correlation header]
```

[`POST /query`](routers/query.py) accepts a question, optional conversation ID, session ID and selected mode. An empty question or unsupported mode is rejected with 422. If the graph is unavailable, the route returns 503 instead of attempting a partially initialized pipeline.

The two supported modes are `standard` and `agent`. Either authenticated role can submit either mode through this endpoint. The API does not automatically choose agent mode for multi-topic questions; client mode selection is separate from the pipeline's local/cloud generation routing.

For example, a conversation-based request can contain:

```json
{
  "query": "What is the maternity leave entitlement?",
  "conversation_id": "<conversation-id>",
  "session_id": "<client-session-id>",
  "mode": "standard"
}
```

The route loads conversation history and scope through the conversation store, then awaits the graph. The [pipeline](../pipeline/README.md#follow-a-request-through-the-system) owns rewriting, cache lookup, evidence gathering, generation and repair. A request without a conversation ID can still be answered, but has no persisted conversation context or document restriction to load.

The rewrite backend is resolved on the server from the admin-controlled configuration. Although the shared query model includes a rewrite-backend field, the route replaces it rather than letting a user choose the administrative setting through the request body. Similarly, the middleware's correlation ID takes precedence over a body-supplied identifier.

The response contains answer text, citation records, model used, verification verdict, cache-hit status, conversation ID and correlation ID. Clarification responses additionally set `needs_clarification` and provide the clarification question. The client can display that question and submit the user's next message in the same conversation. The endpoint returns one completed response; streaming is not implemented.

After successful graph execution, the route attempts to persist operational measurements such as timings, routes, usage and verdicts. A trace-write failure is logged without discarding an already available answer. Unexpected pipeline failures return a generic HTTP 500 response, while the detailed error is logged server-side. A normal application abstention or fallback is an answer outcome, not automatically an HTTP failure.

## Keep conversation scope and ownership consistent

The [conversation routes](routers/conversations.py) let a client create a chat, list its owned chats in a session, retrieve messages and delete a chat. Creation accepts a session ID and an optional logical document name as `doc_filter`; the stored filter determines that conversation's retrieval scope.

This makes the conversation record the source of scope for later questions. The query endpoint does not accept an arbitrary document filter on every turn, and there is no endpoint to change an existing conversation's scope. A client creates a new conversation when it wants a different scope.

Conversation listings are filtered by both session ID and authenticated owner, with a default limit of 20 and a maximum of 100. Message retrieval returns up to the newest thousand messages in chronological sequence order. These display limits are separate from the smaller history window used by rewriting. Deleting a conversation removes its saved messages through the database relationship.

Authenticated clients can discover registered document names through `/conversations/document-names`. The current corpus is shared: the API does not implement separate per-user document libraries or per-document access-control lists. A document filter narrows retrieval; it is not a substitute for document authorization.

## Upload documents without holding the request open for inference

Document administration uses the [ingestion routes](routers/ingest.py). `POST /admin/ingest` accepts one multipart file and a logical `doc_name`. It permits PDF, HTML and text extensions and limits the copied upload to 50 MiB. The handler trims and validates the name and copies the upload to a temporary file in bounded reads instead of loading the entire file into application memory.

After saving the upload and creating a SQLite job record, the API starts a background worker and returns HTTP 202 with a job ID. This acknowledges that processing was scheduled; it does not mean the document is searchable yet. The client polls `/admin/jobs/{job_id}` until the job becomes `complete` or `failed`.

The worker runs [ingestion](../ingestion/README.md#how-a-document-becomes-searchable) with its own database session. A successful operation publishes the document revision and chunk count in the registry before marking the job complete. A zero-chunk result is treated as failure. On exit, the temporary upload is removed, so uploaded source files are not retained as a managed document archive; the searchable chunks and registry records persist in their respective stores.

Multiple files require separate upload requests and job IDs. A process-local corpus lock serializes ingestion, deletion and BM25 rebuilds so those API writes do not overlap within one worker process. Jobs run in daemon threads rather than a durable queue, so process termination can interrupt processing and leave a non-terminal job record. The lock also does not coordinate independent API processes or make queries observe an atomic cross-store snapshot.

### Replacing, deleting and rebuilding

Re-ingesting under the same logical name replaces that document through the ingestion layer. Listing `/admin/documents` reads the registry and returns names, file IDs, chunk counts, revisions and ingestion times; it does not depend on temporary upload files still existing.

Deletion uses a file-derived document ID. It removes matching Qdrant chunks and all registry aliases sharing that ID, attempts to clear semantic answers, removes BM25 entries and saves the keyword index. Corpus-version changes also prevent ordinary reuse of answers from the previous revision. Cache clearing is best-effort during deletion; a failure is logged rather than undoing document removal.

These stores do not share a transaction. If keyword-index persistence fails after earlier deletions, the endpoint reports the partial failure and points to `POST /admin/bm25/rebuild`. That maintenance operation reconstructs BM25 from current Qdrant payloads and saves it. Ordinary ingestion already updates BM25, so a manual rebuild is a recovery tool rather than a required step after every upload.

## Administrative controls and monitoring

Administrative endpoints support operating the app without exposing storage details to the normal chat interface. They provide three kinds of information and control:

| Area | Behavior |
|---|---|
| Service status | Check Qdrant/Ollama reachability, BM25 readiness, document count and cache-entry count |
| Maintenance and settings | Clear cached answers, rebuild BM25 and select the rewrite backend |
| Request monitoring | Read persistent aggregate metrics and recent detailed inspector traces |

`DELETE /admin/cache` clears the semantic-cache collection and recreates its payload indexes. Unlike cache reuse, this is an explicit destructive maintenance operation. A failure is returned as an HTTP error so the client can report that clearing did not complete.

The [runtime configuration routes](routers/admin_config.py) expose the active rewrite backend and allow an admin to set `local` or `cloud`. The update takes `value` as a query parameter, for example `PUT /admin/config/rewrite-backend?value=cloud`. This setting is held in process memory: it resets to the environment-backed default after restart and is not synchronized across workers.

The [metrics endpoint](routers/metrics.py) summarizes SQLite query records over a selectable window of one to 365 days, defaulting to seven. It reports cache and route shares, fallback and citation-gate rates, P50/P95 latency with and without cache hits, separate local/cloud generation and rewrite averages, and recorded cloud-token totals. Generation timings include repair; rewrite averages include calls that changed the question text. These are operational measurements, not offline answer-quality scores or a provider billing statement.

The [trace endpoint](routers/traces.py) provides recent detailed records from the bounded in-memory trace store. Those can include retrieved previews, generation-inclusion labels and agent activity. SQLite metrics survive restarts when the database is retained, but this inspector window does not. Both endpoints require admin permission because diagnostic records can contain queries and policy content.

### Health is a reachability probe

`GET /health` is unauthenticated and checks Qdrant and Ollama reachability while reporting whether BM25 is loaded. It returns a body status of `ok` or `degraded`; a degraded dependency still produces HTTP 200. Monitoring that needs readiness decisions must inspect the body rather than assuming every successful HTTP response means all dependencies are ready.

The probe does not run an embedding or generation request and does not establish that a required model is installed or that answers are correct. BM25 readiness is reported separately and is not part of the `ok` versus `degraded` calculation.

## Correlation, browser access and failure boundaries

[`CorrelationIdMiddleware`](middleware.py#L14) accepts an `X-Correlation-ID` header or creates a UUID, attaches it to request state and echoes it in the response. Query execution passes that identifier into the pipeline, linking an HTTP request to its application trace. Individual log calls still need to include the identifier; the middleware does not automatically inject it into every log record.

Request logging records method, path, response status and elapsed server time, including failures that escape handling. This HTTP duration has a different boundary from the sum of graph-node timings: it includes request work outside the graph, such as ownership checks and operational persistence, but is not a measurement of browser rendering or the full network round trip.

CORS origins come from `cors_origins` in settings. Browser requests use bearer headers, with cookie-based credential mode disabled. CORS controls which browser origins may call the API; it does not replace authentication or restrict non-browser clients.

The API uses FastAPI's asynchronous handling for query execution, while blocking database and inference work is offloaded where needed. Shared models and stores reduce repeated initialization, but the service does not add a durable task queue, global provider-rate limiter or distributed coordination. Those deployment concerns remain separate from the route contract.

## Endpoint reference

| Method and path | Access | Purpose |
|---|---|---|
| `GET /health` | Public | Dependency reachability and BM25 readiness |
| `GET /auth/me` | User/admin | Identify the validated role |
| `POST /query` | User/admin | Answer a question or request clarification |
| `GET /conversations/document-names` | User/admin | Discover logical document names |
| `POST /conversations` | User/admin | Create an owned conversation with optional document scope |
| `GET /conversations` | User/admin | List owned conversations for a session |
| `GET /conversations/{id}/messages` | Owner | Read saved exchanges |
| `DELETE /conversations/{id}` | Owner | Delete a conversation and its messages |
| `POST /admin/ingest` | Admin | Upload one document and start a job |
| `GET /admin/jobs/{job_id}` | Admin | Read ingestion status |
| `GET /admin/documents` | Admin | List registered document metadata |
| `DELETE /admin/documents/{doc_id}` | Admin | Remove a file identity and its indexed aliases |
| `POST /admin/bm25/rebuild` | Admin | Rebuild keyword search from stored chunks |
| `DELETE /admin/cache` | Admin | Clear semantic answers and recreate indexes |
| `GET /admin/status` | Admin | Read operational service and corpus status |
| `GET /admin/config` | Admin | Read the active rewrite backend |
| `PUT /admin/config/rewrite-backend` | Admin | Set the process-local rewrite backend |
| `GET /admin/metrics` | Admin | Read aggregates over persisted query measurements |
| `GET /admin/traces` | Admin | Inspect recent detailed request traces |

## Code map

| File | Responsibility |
|---|---|
| [`main.py`](main.py) | Initialize services, configure middleware and register routers |
| [`dependencies.py`](dependencies.py) | Expose shared resources and database sessions to handlers |
| [`schemas.py`](schemas.py) | Define document, job, conversation, health and metrics HTTP models |
| [`middleware.py`](middleware.py) | Attach correlation IDs and record HTTP timings |
| [`routers/query.py`](routers/query.py) | Validate authenticated queries and invoke the graph |
| [`routers/conversations.py`](routers/conversations.py) | Manage owned conversations, messages and scope discovery |
| [`routers/ingest.py`](routers/ingest.py) | Handle uploads, jobs, document deletion and BM25 recovery |
| [`routers/identity.py`](routers/identity.py) | Report the authenticated role |
| [`routers/admin.py`](routers/admin.py) | Provide service status and cache maintenance |
| [`routers/admin_config.py`](routers/admin_config.py) | Manage process-local rewrite configuration |
| [`routers/metrics.py`](routers/metrics.py) | Aggregate persistent operational records |
| [`routers/traces.py`](routers/traces.py) | Expose the admin inspector's recent trace window |
| [`routers/health.py`](routers/health.py) | Provide the public dependency probe |

The query route shares its request and response models with [`pipeline/schemas.py`](../pipeline/schemas.py). Keeping those application contracts separate from ORM records lets the API return structured answers without exposing the database representation.
