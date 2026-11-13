# User interface

The Streamlit UI provides two experiences: a policy chat for asking questions and reading sources, and an administrative dashboard for managing documents and inspecting requests. Both use the same HTTP API, so the interface presents application results rather than implementing its own retrieval, generation or authentication logic.

The entry point is [`streamlit_app.py`](streamlit_app.py). In the default Docker deployment, the interface is available at `http://localhost:8501`. Its backend address comes from `FASTAPI_URL`, which defaults to `http://localhost:8000` outside the container configuration.

## Connect and choose a view

The sidebar begins with a password-style API-token input. Selecting **Connect** calls `/auth/me` to validate the credential and discover its role. Invalid credentials and an unreachable API produce different messages, so a connection failure is not presented as a bad token.

A user token opens chat. An admin token adds a **Chat / Admin Dashboard** selector, allowing the same administrator to ask questions and inspect the application without changing credentials. UI visibility follows the validated role, while the API remains responsible for enforcing permissions. Hiding a control is not the security boundary.

The **Account** section allows changing tokens. This clears the tracked chat, administrative and credential-related session state before returning to the connection screen; it does not delete persisted documents or conversations. Token creation and ownership rules are explained in the [authentication README](../auth/README.md#apply-permissions-and-conversation-ownership).

## Start a conversation with a clear scope

The chat sidebar separates starting a conversation from continuing one. Choose all documents or a registered document under **New Chat**, then create the chat. The UI first asks the API to create the conversation with that scope and only switches the active view after creation succeeds. The main area shows the active scope so the reader can see which corpus their questions use.

Scope belongs to the conversation. Changing the new-chat selector does not change an existing chat; starting another chat applies the new selection. In contrast, **Settings** selects `standard` or `agent` mode for the next question, so mode can change within a conversation without changing its document restriction. The [pipeline README](../pipeline/README.md#3-gather-evidence-for-the-resolved-question) explains what each execution mode does.

Recent chats are listed with timestamps and a shortened document label where applicable. Selecting one reloads its saved messages and scope through the API. **Refresh** updates the conversation and document lists and reloads the current conversation. If document-name discovery fails, the UI provides a retry control and a manual scope field that must match the ingested logical name.

The interface creates a session ID for grouping its chats. SQLite preserves conversations beyond this Streamlit session, but the sidebar lists chats for the current session ID as well as the authenticated owner. A new browser session therefore should not be assumed to rediscover every earlier chat merely because the same token is entered. Documents themselves are stored by the backend and do not disappear when the browser closes.

## Read an answer and inspect its sources

Submitting a question displays the user's message, shows a waiting indicator and sends one request to the API. The response is added to the conversation view once it arrives; token-by-token streaming is not implemented.

Answers include a small outcome label such as **Citation check passed**, **Abstained** or **Cached**. A clarification appears as an explicit question, and the user replies through the normal chat input. The label describes the backend outcome; a citation pass is not a guarantee that every policy claim is correct.

The expandable **Sources** section shows each cited document, PDF page, section and a short source preview. These are source references rather than a full PDF viewer. Keeping them below the answer lets a user check the policy without making the normal chat view an execution-debugging screen.

Administrators additionally see the model label, observed request duration and a **Diagnostics** expander containing the correlation ID. That ID connects the answer to **Admin Dashboard > Request Inspector**. Normal users do not see these diagnostic controls.

Reloaded messages retain saved answers, citations, model metadata and verdicts. Request-only information such as cache status, observed UI duration and correlation ID is not reconstructed from conversation history, so those details may be absent after reload.

### A timeout does not establish that processing failed

A query can continue on the backend after the UI's HTTP request times out. The interface therefore reports an unknown outcome and asks the user to refresh saved conversation history before resubmitting. This reduces accidental duplicate execution. Other request errors are shown separately, without inventing a successful answer or source list.

The response duration shown in chat measures the UI's wait for the API call. It has a different boundary from the pipeline's individual stage timings; details of those measurements are covered in the [observability README](../observability/README.md#read-latency-and-usage-with-their-boundaries-in-mind).

## Operate the application through three admin views

The dashboard separates general operation, document work and individual-request diagnosis so administrators can move directly to the task they need.

### Overview: understand current behavior

**Overview** shows dependency status, document/cache counts and operational summaries. A selectable seven-, thirty- or ninety-day window applies to persistent metrics such as cache-hit rate, latency percentiles, backend distribution and recorded cloud-token usage. Generation and rewrite averages are separated by local and cloud backend, and generation includes repair work.

The stage chart uses recent in-memory traces rather than the complete database window. It excludes cached requests, combines indexed attempts into their stages and displays stages in pipeline order. The captions distinguish this recent sample from persistent summaries so the two are not mistaken for the same population.

### Documents: upload, track and maintain the corpus

**Documents** lists registered document names, chunk counts, ingestion times and revisions. An administrator uploads one PDF, HTML or text file with a logical document name; both the UI and API enforce the 50 MiB limit. The name determines replacement behavior when re-ingesting, as described in the [ingestion README](../ingestion/README.md#re-ingestion-replaces-a-logical-document).

Each upload receives its own job ID. The UI tracks up to three active jobs, while the backend processes corpus writes one at a time within its process. Job status is checked during relevant page renders or when **Refresh status** is pressed, not through a continuous polling timer. Terminal jobs leave the active list and appear in recent ingestion results. Closing the UI does not cancel backend processing, but the UI's tracked-job list is session state rather than a durable job-history browser.

Document deletion requires confirmation and identifies logical names sharing the same file identity. **Advanced Maintenance** similarly requires confirmation before clearing semantic answers or rebuilding BM25. Rebuild is intended for recovery, not a routine step after successful ingestion. The same area lets an admin select the follow-up rewrite backend; the server owns that setting, and it resets to its configured default after an API restart.

Notifications survive the immediate Streamlit rerun so the result of an administrative action remains visible. A successful upload submission is kept distinct from completed ingestion: the job still needs to finish before the document is usable.

### Request Inspector: explain a particular answer

**Request Inspector** combines a recent outcome summary with a selectable request trace. It shows the original question, rewritten question when different, answer, route, verification result, timings, routing signals and retrieved candidate previews. Inclusion labels distinguish candidates found during retrieval from excerpts actually sent to generation.

The inspector also shows flagged sentences when available. A failed gate can have no sentence-level flags if the failure came from truncation or invalid citation indices. Its **Failed attempts** count refers to verification failures, not the total number of model calls.

Detailed inspection is limited to the latest 50 live traces and resets with the API process. The dashboard's selected time window governs persistent summaries, not the retention of this in-memory trace list. This distinction lets the UI offer both a lightweight diagnostic view and longer-lived operational metrics without implying that all execution details are stored permanently.

## Why Streamlit and a separate API client?

Streamlit makes it practical to build chat, forms, tables and diagnostic charts in Python alongside the rest of the project. Its rerun model is a good fit for submitting a request and then displaying structured results, while expanders keep sources and technical details out of the main reading flow.

The cost is explicit session-state management. Widget values, current conversation, pending confirmations and tracked jobs must remain consistent as the script reruns. This implementation uses session state for temporary UI context and the API for persisted application records. It does not treat the browser session as the document store.

[`api_client.py`](api_client.py) centralizes HTTP calls, bearer headers and timeouts. Read requests use shorter timeouts than generation, maintenance or upload submission. Tokens are sent in authorization headers rather than URLs, and HTTP failures are raised for the view to interpret. The client does not automatically retry a timed-out query or administrative write, avoiding an assumption that repeating the operation is harmless.

This separation keeps the UI focused on navigation, presentation and user feedback. The [API documentation](../api/README.md#endpoint-reference) defines endpoint behavior, the [database documentation](../db/README.md#what-is-stored-where) explains persistence, and the [evaluation results](../evaluation/RESULTS.md) describe measured answer quality.

## Code map

| File | Responsibility |
|---|---|
| [`streamlit_app.py`](streamlit_app.py) | Configure the page, connect credentials, switch views and clear session state |
| [`user_mode.py`](user_mode.py) | Manage conversations, scope selection, query submission, answers and sources |
| [`api_client.py`](api_client.py) | Send authenticated HTTP requests and apply operation-specific timeouts |
| [`admin_mode/__init__.py`](admin_mode/__init__.py) | Select the admin view and summary time window |
| [`admin_mode/panel_operational.py`](admin_mode/panel_operational.py) | Render overview metrics, documents, jobs and maintenance controls |
| [`admin_mode/panel_quality.py`](admin_mode/panel_quality.py) | Render recent verification outcomes and request inspection |
