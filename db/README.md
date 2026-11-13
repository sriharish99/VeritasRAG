# Application persistence

The database preserves the application information that must survive a browser session or process restart: conversations, authentication records, registered documents, ingestion jobs and operational query measurements. It allows the UI and API to recover that information rather than relying on the current Streamlit session or an in-memory list.

VeritasRAG uses SQLite through SQLAlchemy for these records. Searchable policy text and embeddings live in Qdrant, the BM25 index has its own persisted file, and semantic answer-cache entries live in a separate Qdrant collection. SQLite connects those operations to application identities, conversation history and document revisions; it does not duplicate the search indexes.

## Why SQLite when the project already uses Qdrant?

The stores answer different questions. Qdrant finds passages similar to a question and returns their evidence payloads. The application also needs operations such as loading a conversation's messages in order, checking who owns it, finding an ingestion job by ID and aggregating requests over a time window. Those are structured record and relationship queries rather than vector searches.

SQLite provides transactions, constraints and indexed queries without another database server. That suits a locally deployed application with a modest write workload. SQLAlchemy maps the tables to Python objects and centralizes connection and session handling, while keeping database operations separate from API handlers and graph nodes.

The trade-off is limited write concurrency compared with a server database. This implementation does not configure WAL mode or a custom busy timeout, and it is not designed as a distributed persistence service. Moving to a server database would require revisiting connection configuration, concurrency and deployment behavior rather than assuming a connection-string change is sufficient.

## What is stored where?

| Store | Persistent contents | Main use |
|---|---|---|
| SQLite | Conversations, messages, token hashes, document registry, ingestion jobs and query measurements | Application state, ownership, history and metrics |
| Qdrant policy collection | Chunk text, embeddings and citation metadata | Dense retrieval and source payload lookup |
| Qdrant semantic-cache collection | Question embeddings, answers, citations, corpus versions and expiry metadata | Reuse of accepted answers |
| BM25 file | Keyword model, chunk IDs, text and document metadata | Keyword retrieval |

The SQLite path defaults to `data/veritasrag.db` and can be changed with `DB_PATH`. The provided Docker configuration mounts the project's `data` directory into the backend, so replacing a container does not itself remove the database. Search data also needs its own persistence; retaining SQLite alone does not preserve a usable retrieval corpus.

## From a conversation to a saved exchange

When a conversation is created, its record stores a UUID, session ID, owner token hash, optional document-name restriction and timestamps. The session ID groups conversations for the interface. The authenticated token hash establishes ownership; knowing a session or conversation ID alone is not authorization.

The API supplies the owner filter when listing, reading or deleting conversations and checks ownership before running a query. Repository helpers permit trusted internal callers to omit that filter, and the pipeline conversation store loads by conversation ID. Authorization therefore belongs at the API boundary; it is not automatically enforced by every database helper. Trusted offline evaluation can create unowned conversations that ordinary API callers cannot access.

Once a query finishes, [`save_conversation_turn()`](repository.py#L62) commits the user question and assistant response together. The assistant message also stores serialized citations, verification verdict and model identifier. Conversation `updated_at` is updated in the same transaction, allowing the UI to list recently active chats.

Messages use an integer sequence for ordering, independently of their public UUIDs and timestamps. The user message is flushed first to obtain its sequence before the assistant message is added, without committing a partial exchange. This makes history ordering stable even when timestamps are close together. Deleting a conversation through the repository removes its messages through the ORM relationship cascade.

### Loading history for the next question

[`SQLiteConversationStore`](conversation_store.py#L21) implements the persistence interface used by the [pipeline](../pipeline/README.md#1-establish-the-conversation-context). Each call opens its own session, loads or saves the requested data, and closes the session before returning. The shared store object does not keep a mutable database session between requests.

For rewriting, it loads the newest twelve messages by sequence and returns them oldest first, corresponding to the configured six recent exchanges. It returns the stored document filter alongside the history so the next question retains its evidence scope. This is a read window, not a retention limit: older messages remain in the database. The conversation API can separately return up to the latest thousand messages for display.

A missing conversation raises an error instead of becoming an unrestricted empty chat. A failed save rolls back and propagates to the caller; the pipeline decides whether that failure should prevent response delivery. In the current response flow, it logs a persistence failure and can still return the answer, so successful answer delivery does not guarantee the exchange was saved.

These records outlive a Streamlit session, but rediscovery also depends on the API and UI providing the appropriate owner and session identifiers. A token identifies the owner; it does not by itself select every conversation from every UI session.

## Registering documents and tracking corpus revisions

A successful ingestion creates or updates an entry through [`DocumentRegistry`](document_registry.py#L67). The logical document name is the primary key and identifies what a later upload replaces. The record includes the file-derived document ID, chunk count, ingestion revision and timestamps; it does not contain the original PDF or extracted chunk text.

The first ingestion starts at revision 1. Each subsequent registry upsert for that name increments the revision, even when the file-derived ID is unchanged. This records an ingestion revision rather than claiming the source bytes necessarily changed. The original ingestion timestamp is retained, while `updated_at` reflects the new operation.

The document ID is derived from file bytes by the ingestion layer. Identical content uploaded under different logical names can therefore share an ID. Registry deletion by document ID removes all such aliases, consistent with the API's file-identity deletion behavior across the stores.

### How revisions protect semantic-cache reuse

The registry computes a corpus hash from sorted tuples of logical name, document ID and revision. A change to any registered revision changes that hash, allowing the [semantic cache](../pipeline/README.md#2-reuse-an-answer-when-it-is-safe-to-do-so) to reject answers associated with an earlier corpus state.

Recomputing the hash for every question would repeatedly query the same registry. Instead, the module caches it in memory and marks it dirty after a successful registry write. A lock coordinates recomputation and invalidation within the process. An empty registry or a lookup failure returns an empty hash so cache callers can skip reads and writes.

This is a lightweight choice for the current process model. The invalidation flag is not shared between independent workers, so a process that has already cached a hash will not automatically discover another worker's registry update. Multiple API workers would need a shared invalidation strategy or refreshed version reads.

The registry is updated after ingestion writes the search indexes. SQLite, Qdrant and BM25 do not participate in one transaction; a later failure does not roll back successful writes in another store. The [ingestion documentation](../ingestion/README.md#re-ingestion-replaces-a-logical-document) describes that write order and its recovery limits.

## Ingestion jobs separate uploads from processing

An upload can return a job ID before parsing and embedding finish. The `ingestion_jobs` table keeps the document name, current status, timestamps and eventual document ID, chunk count or error message. The API can poll that row without relying on the upload request remaining open.

Jobs start as `queued`, move to `processing`, and end as `complete` or `failed`. The update helper records completion time for terminal statuses. The status values are managed by application code; the table is a status record, not a durable work queue or a database-enforced state machine.

Processing runs in an API background thread. If that process stops, a queued or processing row can remain even though no worker is active. Persisting a job record therefore improves visibility but does not provide automatic replay or resumption after a crash.

## Authentication records contain hashes, not bearer tokens

The `api_keys` table maps a token hash to its role and creation time. The token-creation script supplies the hash, and the authentication layer hashes incoming bearer credentials before looking them up. The raw credential cannot be recovered from the stored record.

The [authentication layer](../auth/README.md#authenticate-a-request) accepts supported `user` and `admin` roles and enforces endpoint permissions. Administrators can use user-facing operations as well as administrative endpoints, but conversation ownership is still associated with the particular token hash.

The current key schema has no expiry or revocation field. Removing a key record makes subsequent lookups fail, but there is no lifecycle-management workflow in this database layer. Protecting the database file remains necessary: token hashing does not encrypt conversations, queries or other stored content.

## Persisted metrics and detailed traces serve different purposes

After a query, API handling can save an operational row in `query_traces`. It records the original and rewritten questions, correlation and session identifiers, cache/backend route, model, fallback and verification state, retry count, routing signals, stage timings, citation count, token usage and corpus-version hash.

Generation usage includes repair attempts. Cloud rewrite usage and agent planning usage have separate fields, allowing the metrics API to include those costs without treating them as final-answer generation. An index on `created_at` supports queries over a selected time window.

These rows power persistent operational summaries such as latency percentiles, route distribution, cache-hit rate and recorded token usage. They are not semantic-quality scores: the meaning of a citation-gate pass differs from the faithfulness and correctness metrics produced by [offline evaluation](../evaluation/README.md#what-the-metrics-mean).

The database query-trace table does not store full generated answers, retrieved chunk previews or complete agent tool logs. Full answers belong to conversation messages when saved, while the observability layer keeps a bounded in-memory inspector trace with more execution detail. A restart can therefore preserve aggregate metrics and conversations without preserving the inspector's recent detailed records. The current database helpers also do not automatically prune old messages, jobs or metric rows.

## Connections, transactions and startup

Database access has three parts: startup prepares the database, each request or background operation opens a session to work with records, and a transaction determines which changes are saved together. [`session.py`](session.py) provides the shared setup for these operations.

### Startup prepares the database

When `session.py` is imported, it reads `DB_PATH` from the environment or local `.env`, using `data/veritasrag.db` by default. Relative paths are resolved from the application's working directory. It creates the parent directory and configures a SQLAlchemy engine, which manages connections to the database file, and a session factory for later operations.

API startup then calls `create_tables()`. This loads the table definitions from `models.py` and creates any missing tables. A fresh installation therefore does not need a separate database-creation script. Existing records remain in place when the application restarts.

Creating missing tables does not update the structure of existing ones. For example, adding a column to a Python model does not automatically add it to an existing SQLite table. Such a change requires a database migration, or a deliberate reset when the existing data can be discarded.

### Sessions organize each operation's database work

A session is the application's working context for reading and changing records. API requests receive a request-scoped session, background jobs manage their own sessions, and the conversation-store adapter opens a new session for each load or save. The engine is shared, but one mutable session is not shared across concurrent operations.

This distinction matters because database work can run in worker threads. SQLite's connection-level same-thread check is disabled to permit that access, but SQLAlchemy sessions are still not safe to use concurrently. Each caller must keep its session confined to its own operation and close it afterward. The API dependency and conversation-store adapter handle that cleanup for their callers.

Every new SQLite connection also enables foreign-key enforcement. This protects relationships such as a message belonging to an existing conversation, regardless of which connection performs the write.

### Transactions keep related writes together

A transaction groups changes until they are committed, making them permanent, or rolled back, discarding the uncommitted work. Repository write helpers commit their operations; read helpers do not commit. For example, saving a conversation turn inserts the user message, inserts the assistant response and updates the conversation timestamp before one commit. A flush assigns the user message's sequence number along the way, but does not make that partial turn permanent.

If a write fails, the caller must roll back before reusing the session. The conversation-store adapter does this explicitly and propagates the error so the pipeline can decide how to respond. Closing a session releases its database resources and ends any remaining uncommitted transaction; it does not implicitly save changes.

These transaction guarantees apply within SQLite. They do not extend to Qdrant or the BM25 file, which is why document ingestion still needs an explicit write order and can leave partial progress across stores if a later step fails.

## Code map

| File | Responsibility |
|---|---|
| [`models.py`](models.py) | Define conversations, messages, keys, document records, jobs and query measurements |
| [`session.py`](session.py) | Configure SQLite, foreign keys, sessions and initial table creation |
| [`repository.py`](repository.py) | Read and write conversations, credentials, jobs and operational traces |
| [`conversation_store.py`](conversation_store.py) | Adapt persistence to the pipeline's history-loading and exchange-saving interface |
| [`document_registry.py`](document_registry.py) | Maintain logical document revisions and the process-local corpus hash |

The database gives the application continuity between requests and restarts. It complements the search stores by preserving who owns a conversation, what was discussed, which document revision is registered and how requests performed.
