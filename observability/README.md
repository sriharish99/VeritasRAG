# Request observability

Observability explains what the application did while answering a question. A final response alone cannot show whether a cache was used, which passages reached generation, why the router chose a model or whether a repair added latency. VeritasRAG records those decisions so an administrator can inspect individual requests and monitor behavior across many requests.

The implementation combines structured logs, a recent-request inspector and persistent operational measurements. These serve different purposes: logs describe events as they happen, inspector traces connect the details of one completed request, and database records support dashboard aggregates after a restart. Optional LangSmith tracing adds an external view of graph execution without replacing these application-specific records.

## Three views of the same request

| View | What it contains | Storage and lifetime |
|---|---|---|
| Structured event logs | Stage events, service errors, routing decisions and HTTP timings | Console and rotating `logs/app.log` files |
| Detailed request inspector | Question, answer, evidence previews, decisions, timings and agent activity | Last 50 completed traces in API-process memory |
| Operational metrics | Routes, verdicts, durations, usage and other query measurements | SQLite `query_traces` records |

A correlation ID links a request across these views where callers include it. The API accepts an `X-Correlation-ID` header or creates a UUID, passes it to query processing and echoes it in the response. It identifies an execution, not a conversation or authenticated user. Individual log calls must still supply the ID; it is not injected into every event automatically.

## Start with logs to understand an event

[`structured_logger.py`](structured_logger.py) initializes the shared logging configuration and exposes `get_logger()`. Modules use named Python loggers and attach fields such as `correlation_id`, model, elapsed time or failure reason to each event. The JSON output keeps those values separate from the message, making container logs and local files easier to filter consistently.

The underlying configuration in [`config/logging_config.py`](../config/logging_config.py) writes to standard output and `logs/app.log`. The file rotates at approximately 10 MiB, retaining five backups in addition to the active file, for roughly 60 MiB of application logs. Console output can be collected by Docker, while file output survives container replacement when the logs directory is mounted persistently.

This rotation applies to `app.log`, not every diagnostic file. Routing also writes `logs/routing_log.jsonl`, and PII screening writes `logs/pii_audit.log`; those append-only files have their own formats and are not rotated by the application-log handler. Their retention must therefore be considered separately from the rotating log's size limit.

Logs are useful for events that never become a completed request trace, such as startup failures, interrupted ingestion or a backend exception. They also provide the detailed reason behind a generic HTTP error returned to a client.

## Inspect a completed request as one record

At response assembly, the pipeline creates a [`QueryTrace`](trace_store.py#L11) that brings together the important execution details:

- The original and resolved questions, answer, correlation ID and corpus-version hash.
- The route, model, cache status, fallback status and citation-gate verdict.
- Node timings, generation usage and verification retry count.
- Routing signals, candidate previews and labels identifying which chunks reached generation.
- Flagged sentences and agent planning/search counts, stop reason, tool activity, tokens and elapsed time.

These fields help distinguish different failure causes. If a relevant passage appears in the candidate list but is marked as not sent to generation, the model never had that evidence available. If it was included, the answer and cited excerpts can instead be examined for interpretation or coverage problems. Agent tool activity shows whether an additional search actually occurred rather than assuming agent mode always searches more.

The answer stored here retains the original excerpt numbering. The user-facing answer may have its sources renumbered by first appearance for display, so inspector markers should be read against the original generation evidence rather than assumed to match the displayed source labels.

### Why keep a bounded inspector in memory?

[`TraceStore`](trace_store.py#L50) uses a deque with capacity 50. Adding a new trace automatically evicts the oldest one when full, and a lock protects reads and writes. The admin API exposes recent records through `GET /admin/traces`; the UI uses that endpoint for request inspection.

This provides detailed diagnostics without duplicating every evidence preview and tool log into SQLite. The trade-off is deliberate: a restart loses the inspector window, and separate API processes have separate windows. The limit bounds the number of traces, not the size of each trace. Reads return the selected recent records in their stored chronological order.

The inspection data can contain original questions, answers and unredacted evidence previews. Local storage does not make it non-sensitive. Access is therefore admin-only, and the trace window is distinct from the screened copies sent to cloud models.

## Use persistent measurements to understand overall behavior

After graph execution, the API writes a smaller operational record through the [database layer](../db/README.md#persisted-metrics-and-detailed-traces-serve-different-purposes). These rows preserve request measurements across restarts without storing the inspector's full answers, chunk previews or tool logs.

`GET /admin/metrics` aggregates those records over a selected time window. The dashboard can report cache-hit and route shares, fallback and citation-gate rates, latency percentiles, separate local/cloud generation and rewrite averages, and recorded cloud-token usage. The summaries describe saved requests; an execution that failed before persistence may have logs without a corresponding metrics row.

### Read latency and usage with their boundaries in mind

P50 is the median: half the observed durations are at or below it. P95 describes the slower tail: approximately 95% are at or below that duration. The API uses linear interpolation between sorted observations and reports both all-request and non-cache distributions, so fast cache hits do not hide generation-path latency.

Generation timings include initial generation and any repair attempt. Rewriting and agent planning are measured separately. Local and cloud generation averages exclude cache hits and are split by backend, preventing slow local inference from being attributed to the cloud model. Rewrite averages currently include only calls whose returned question differs from the original wording.

Token accounting follows the same separation. Generation input/output totals include repair; cloud rewrite usage and agent planning tokens are added separately for the cloud usage summary. The dashboard field named `groq_estimated_tokens` is an operational token total, not a currency estimate or provider billing reconciliation.

The detailed trace's `retry_count` counts failed verification attempts, not total model calls. A request can have a rewrite, several planner calls, generation and a repair while those counts remain different. Similarly, pipeline total latency sums node timings, whereas HTTP logging also includes work outside the graph. Neither measures the full browser experience.

Citation-gate pass rates describe the implemented structural checks. They do not measure semantic faithfulness or factual correctness; those are assessed separately in the [evaluation results](../evaluation/RESULTS.md#understanding-the-scores).

## Optional LangSmith graph tracing

[`setup_langsmith_tracing()`](langsmith_tracer.py#L18) configures external tracing before graph construction when `langsmith_api_key` is set. The project name comes from `langsmith_project`, defaulting to `veritasrag`. Without an application key, setup explicitly disables tracing, including a tracing enable flag inherited from the legacy environment setting.

With credentials and successful setup, LangGraph can emit graph and node execution spans. This offers an external view of workflow structure and timing. The custom Groq and Ollama clients are not automatically instrumented as detailed LLM spans, so adding a key does not reproduce every token counter, evidence-inclusion label or dashboard metric in LangSmith. Richer provider-call tracing would require additional instrumentation.

Inputs and outputs are hidden by default because graph state contains original questions, history and policy evidence. The helper sets `LANGSMITH_HIDE_INPUTS` and `LANGSMITH_HIDE_OUTPUTS` unless explicit values already exist, honoring legacy hide settings as defaults where present. Overriding visibility can send those payloads to the external service; hiding them does not guarantee that all metadata or error messages are non-sensitive.

Local logs, recent traces and persistent metrics work without LangSmith. Keeping them independent supports local use and preserves the application-specific inspector and admin dashboard even when external tracing is disabled.

## Design boundaries

Observability writes are generally best-effort where they occur in request processing. A failed detailed-trace or metrics write is logged rather than replacing an answer that is already available. That keeps diagnostics from becoming a requirement for serving every response, but means the recorded views are not an audit-complete ledger of all activity.

The implementation favors a small local operational setup: structured files, a bounded inspector and SQLite aggregates. It does not provide distributed trace storage, automatic retention for every file or database row, or a centralized monitoring service. These choices keep the running application inspectable without adding infrastructure solely for diagnostics.

## Code map

| File | Responsibility |
|---|---|
| [`structured_logger.py`](structured_logger.py) | Initialize and expose shared application logging |
| [`trace_store.py`](trace_store.py) | Define detailed request traces and the bounded in-memory store |
| [`langsmith_tracer.py`](langsmith_tracer.py) | Configure optional external graph tracing and payload visibility |
| [Logging configuration](../config/logging_config.py) | Format JSON output and rotate the application log |
| [Pipeline response node](../pipeline/nodes/response_node.py) | Assemble completed-request diagnostics |
| [API query handler](../api/routers/query.py) | Persist operational measurements after graph execution |
| [Metrics endpoint](../api/routers/metrics.py) | Aggregate database records for the dashboard |
| [Traces endpoint](../api/routers/traces.py) | Expose recent inspector records to administrators |
