# Document ingestion

Ingestion turns policy documents into searchable evidence. It extracts text, identifies sections, splits the content into manageable fragments, and stores those fragments with the metadata needed to cite their source.

This matters because answer quality starts before a question is asked. A retrieved passage needs enough context to explain the rule, and its document, section and page must describe that passage accurately. Generation cannot reliably recover a condition that was lost during extraction or correct a misleading section label.

VeritasRAG uses one set of chunks for two complementary retrieval methods: dense vector search for semantic similarity and BM25 for keyword matching. Ingestion prepares both indexes; the [retrieval layer](../retrieval/README.md#why-use-both-dense-and-keyword-search) combines their results when answering a question.

## How a document becomes searchable

```mermaid
flowchart TD
    A[Document file and logical document name] --> B[Compute content-derived document ID]
    B --> C[Extract page-oriented text]
    C --> D[Remove repeated non-table lines]
    D --> E[Detect headings and retain section ancestry]
    E --> F[Normalize each section span]
    F --> G[Split into overlapping token-sized bodies]
    G --> H[Add document, section and page header]
    H --> I[Generate local embeddings]
    I --> J[Upsert chunks into Qdrant]
    J --> K[Remove obsolete chunks for the same document name]
    K --> L[Replace document entries in BM25 and persist index]
    L --> M[Return document ID, chunk count and elapsed time]
```

The entry point is [`ingest_document()`](pipeline.py#L36). It accepts a file path, a document name, and shared vector-store and BM25 instances.

The API surrounds this operation with upload validation, background-job tracking and document-registry updates. The ingestion function itself does not manage user authentication or job status. This separation lets document processing remain independent of the interface used to upload a file.

## Extraction preserves structure and source location

### PDFs

[`PyMuPDFParser`](parsers/pymupdf_parser.py#L49) enables layout analysis and extracts Markdown in page chunks. Markdown provides useful structural signals, including headings and tables, while page metadata preserves the original PDF page number. Empty extracted pages are skipped without renumbering the remaining pages.

OCR is disabled. The supported path is therefore a PDF with extractable text; scanned pages require a separate OCR capability. Layout analysis helps interpret the document but does not guarantee correct reading order, heading levels or table relationships.

A literal `#` in a policy can resemble a Markdown heading. The parser compares heading candidates against lines extracted directly from the PDF and escapes exact matches that already contain the hash character. This preserves the sentence as content rather than treating it as a new section. Matching depends on consistent extraction: wrapping or spacing differences can prevent a match.

### HTML and text

[`UnstructuredParser`](parsers/unstructured_parser.py#L13) partitions non-PDF files into elements and joins their text by page metadata. When page metadata is unavailable, it uses page 1 as a synthetic location. The API currently accepts PDF, HTML and plain-text uploads.

Both parsers return the same `ParsedPage` contract, so downstream processing does not need separate chunking implementations for each format. The non-PDF path does not reconstruct Markdown heading levels from element types, so section detection depends on the extracted text's remaining structure.

## Structure is identified before presentation is removed

Cleanup happens in two stages because headings are useful for locating sections but their Markdown markers are unnecessary in the final evidence text.

First, [`remove_repeated_headers_footers()`](normalizer.py#L60) removes identical non-table lines appearing on at least three distinct extracted pages, provided the line is longer than five characters. Table rows beginning with `|` are excluded from this filtering. This reduces repeated page furniture that could otherwise dominate search results.

Next, [`section_detector.py`](section_detector.py) identifies heading positions in the remaining page text. Only after the section spans are known does normalization remove presentation markers and repair text within each span.

Normalization applies Unicode compatibility normalization, joins hyphenated line breaks, removes control characters and Markdown heading/emphasis markers, and reduces whitespace and decorative fills. Paragraph breaks and Markdown table rows are retained where possible.

Repeated-line removal is a frequency heuristic, not a layout-aware header classifier. Genuine policy text repeated on several pages can also be removed. Representative extracted documents should therefore be inspected when introducing a substantially different document format.

## Section labels provide context without a fixed document template

The section detector uses Markdown headings as a primary structural signal, with text-pattern fallbacks for numbered uppercase titles, parenthesized titles, and section/article labels. Numbered titles must satisfy the uppercase-title check even when Markdown marks them as headings. A standalone uppercase line without Markdown or a recognized fallback pattern is not automatically accepted.

As headings are encountered, the detector maintains their hierarchy across pages. A chunk label combines the current heading with its nearest recorded ancestor, for example:

```text
LEAVE AND ATTENDANCE > 5.3 LEAVE TYPE 3: HALF PAY LEAVE
```

The parent distinguishes similarly named subsections in different parts of a document. When a new heading replaces a branch, its previous descendants are discarded from the ancestry state.

Text before the first heading on a page uses the section carried from the previous page. Before any heading has been found, the fallback label is `Page N`. A heading-only span creates no chunk, but its label carries forward so content on the next page can retain that context.

This is a lightweight structural approach rather than a semantic heading classifier. It avoids requiring one fixed heading level for every policy document, but depends on extraction and formatting. A wrongly recognized heading can still produce an incorrect label; hierarchy is context, not proof that the passage belongs to the requested policy.

## Chunking balances context, retrieval and citation precision

[`chunker.py`](chunker.py) splits each detected section span independently. The current defaults in [`config/constants.py`](../config/constants.py) are:

| Setting | Current value | Purpose |
|---|---:|---|
| Body size | 350 tokens | Keep evidence fragments small enough for focused retrieval and prompt assembly |
| Overlap | 60 tokens | Preserve nearby context around splits within the same section span |
| Page boundary | Always respected | Give each chunk one unambiguous source page |

The recursive splitter prefers paragraph boundaries, then newlines, sentence-like separators, spaces and finally characters. These preferences improve readability but do not guarantee that every clause or table row remains intact. Overlap applies within a section span, not across section or page boundaries.

Recursive splitting is used because the document's detected sections already provide meaningful boundaries, while token limits keep the resulting fragments manageable. Compared with fixed character windows, it can respect paragraph and line boundaries while measuring size in embedding tokens. Semantic chunking would add similarity-based boundary decisions and usually additional embedding work, with thresholds to tune and variable-sized outputs that still need a size limit. It can be useful when topic boundaries are not explicit, but is not automatically better for structured policies. This project uses section-aware recursive splitting as a simpler, reproducible baseline; the trade-off is that related clauses can still be separated and must be recovered together during retrieval.

Every accepted heading starts a new span. Several short subsections are therefore not automatically merged just because their combined text would fit within 350 tokens. Longer spans are split by the token budget, and short non-empty fragments are retained. This favors explicit section boundaries over uniform chunk sizes.

Chunks never span multiple pages. That makes page citations straightforward, at the cost of splitting a policy or table continued on the next page. Answering a broad policy question may require retrieving several chunks rather than finding the entire policy in one fragment.

### Token counts follow the embedding model

The current embedding model is Ollama's `nomic-embed-text`. The chunker loads `tokenizer.json` from `nomic-ai/nomic-embed-text-v1.5` through the lightweight `tokenizers` library. It does not load embedding-model weights into the chunker process. The asset is resolved through the Hugging Face cache at module import, so an uncached environment needs access to download it.

Token budgets are model-specific. A generation tokenizer can assign a different count to the same text, so its count is not used to size embedding inputs. Changing the embedding model requires reviewing its tokenizer, input limit and vector dimension together.

For example, `tiktoken`'s `cl100k_base` uses a different vocabulary and splitting scheme from this embedding tokenizer. A chunk counted as 350 tokens by one can have substantially more tokens under the other, particularly for unusual extracted text. Passing raw strings counted with `tiktoken` to an embedding service is technically valid; the risk is an inaccurate size estimate that can lead to rejected or truncated inputs. Using the embedding model's tokenizer reduces that mismatch rather than relying on a guessed conversion factor. Generation prompt budgets remain a separate concern.

The 350-token setting applies to the body. A contextual header is added afterward:

```text
[Document: Example HR Policy | Section: Leave > Paternity Leave | Page: 83]
<normalized policy text>
```

The complete header-prefixed text is embedded and indexed. The header supplies useful document and section context when a fragment contains only conditions or a continuation of a rule. It also adds tokens, so 350 is not a hard limit on the final embedding input. This tokenizer count includes its configured special tokens and should not be treated as an exact guarantee of the serving runtime's input count.

## Metadata makes evidence traceable

[`schemas.py`](schemas.py) defines the shared page, chunk and ingestion-result contracts. Each stored chunk contains:

| Field | Meaning |
|---|---|
| `chunk_id` | Deterministic point identifier derived from document name and the complete header-prefixed text |
| `doc_id` | Content-derived identifier for the source file |
| `doc_name` | Logical document name used for filtering and replacement |
| `section` | Detected section label, including nearest-parent context where available |
| `page_no` | Source PDF page number, or supplied/synthetic page for other formats |
| `text` | Header-prefixed, normalized chunk text |
| `contextual_header` | The source-context prefix stored separately |
| `source_type`, `parser_type` | Input-format and extraction-path labels |
| `ingestion_timestamp` | UTC time attached when the chunk is created |

The document ID uses the first 128 bits of the file's SHA-256 digest, formatted as a UUID. The chunk ID similarly uses a UUID-formatted 128-bit digest prefix, but hashes the logical name and full chunk text rather than file bytes. Identical text with identical header metadata shares a chunk ID; different page headers distinguish otherwise identical clauses on separate pages.

Qdrant stores the embedding as the point vector and the remaining chunk metadata as its payload; the point ID is the chunk ID. Retrieval can construct document, section and page citations from separate fields without parsing the header. These fields also help diagnose whether an answer problem originated in extraction, section labeling, retrieval or generation.

## Two indexes serve different retrieval needs

### Dense vectors in Qdrant

[`embedder.py`](embedder.py) sends raw text to the local Ollama embedding service using `nomic-embed-text`. The current implementation expects 768-dimensional vectors. `embed_batch()` processes texts sequentially in input order to limit concurrent inference pressure; it is not a single batched service request.

Each request has a 30-second timeout. Connection failures, timeouts and server errors receive up to three total attempts with backoff. Client errors, malformed responses and unexpected vector dimensions fail immediately. If any embedding fails, the ingestion call stops before its vector-write stage.

[`VectorStore`](vector_store.py#L34) upserts embedded chunks into the shared `hr_policies` collection using cosine distance. Documents share the collection and are distinguished through metadata; uploading a file does not create a separate collection for it.

Qdrant provides persistent vector search together with metadata filtering, point-ID updates and document-scoped deletion. Those operations fit the project's need to retrieve cited evidence, restrict searches to a document and replace policy revisions. A dedicated service also keeps vector storage independent of the API process. The cost is another service to operate and coordinate with BM25 and SQLite; a simpler embedded index could suit a smaller prototype, but would require its own persistence and metadata-management choices.

Dense search helps match a question to passages with different wording. BM25 complements it by rewarding matching terms that semantic similarity can overlook. Here, the keyword side is a separate BM25 index, not a Qdrant sparse-vector collection. Candidate fusion and reranking belong to the retrieval layer.

### Keywords in BM25

[`BM25Index`](bm25_index.py#L21) indexes the same header-prefixed text using lowercase whitespace tokenization. This gives retrieval an exact-term signal alongside semantic similarity, particularly useful for policy names, identifiers and specialized terms.

Updating a document rebuilds corpus-wide BM25 term statistics. The index remains in memory for searches and is persisted to the configured local pickle file, currently `data/bm25_index.pkl`. A shared reentrant lock keeps its model and metadata consistent within the process. Saving writes and flushes a temporary file before replacing the destination.

This is a simple choice for a modest document corpus: it avoids operating another search service. Its trade-offs are full-corpus rebuilds, in-process memory use and simple punctuation-sensitive tokenization. The pickle is trusted application state and must not be loaded from an untrusted source.

## Re-ingestion replaces a logical document

The document name is the replacement key. Uploading updated content under the same name replaces that logical document; using a different name retains it as another document.

The write order is deliberate:

1. Extract, chunk and embed the new document.
2. Upsert its new points into Qdrant.
3. Delete old points with that document name, preserving the incoming chunk IDs.
4. Replace that document's BM25 entries, rebuild the index and save it.
5. Return the result so the API can update the document registry and complete the job.

Writing new vectors before deleting obsolete ones reduces the chance of removing usable evidence before replacement content is ready. Stable chunk IDs allow unchanged fragments to be overwritten rather than duplicated. BM25 replacement by name also prevents repeated ingestion from accumulating duplicate corpus entries.

Qdrant, BM25 and SQLite are separate stores, so this sequence is not an all-or-nothing transaction. A failure after a successful write can leave partial progress; ingestion does not roll back earlier storage operations. The API serializes its corpus writes within one process, but that does not provide cross-process transaction coordination or a durable job queue.

An empty extraction returns a zero-chunk result without replacing existing indexed content. The API treats this as a failed ingestion rather than publishing a usable document revision.

The document registry provides corpus-version information used by semantic-cache validation. `ingest_document()` does not clear the semantic cache itself. Although `VectorStore` also exposes cache operations for other layers, the answer cache is separate from the policy evidence collection.

## Privacy screening is a transmission concern

[`pii_shield.py`](pii_shield.py) lives in this package as a shared utility, but it is not a stage in `ingest_document()`. Source text remains unredacted in the local vector and keyword stores. Cloud callers screen transmission copies of queries, conversation text or retrieved evidence as appropriate.

Keeping source evidence intact preserves its local searchability and citation value. Redacting only transmission copies also lets approved policy contacts remain available through an explicitly supplied allowlist, without permanently altering the stored source.

The utility uses Presidio with a shared spaCy engine and custom pattern recognizers for Indian identifiers. It supports person names, email addresses, phone numbers, PAN and Aadhaar-like strings. Detected values are replaced with entity tokens such as `[PERSON]` or `[EMAIL]`. Exact, case-insensitive allowlist exemptions apply only to names and email addresses, not identifier detections.

Audit records contain entity types, character positions, source labels and correlation IDs rather than detected values. Detection remains best-effort: policy terms can be mistaken for names, and sensitive text can be missed. This utility does not enforce document authorization or defend against prompt injection.

## Responsibilities and files

| File | Responsibility |
|---|---|
| [`pipeline.py`](pipeline.py) | Coordinate one document's processing and index writes |
| [`parsers/base_parser.py`](parsers/base_parser.py) | Define the common page-oriented extraction interface |
| [`parsers/pymupdf_parser.py`](parsers/pymupdf_parser.py) | Extract PDF Markdown, pages and literal hash handling |
| [`parsers/unstructured_parser.py`](parsers/unstructured_parser.py) | Extract non-PDF elements through the same page contract |
| [`section_detector.py`](section_detector.py) | Recognize heading positions and track ancestry |
| [`normalizer.py`](normalizer.py) | Remove repeated lines and normalize section text |
| [`chunker.py`](chunker.py) | Split section spans and attach context and identity |
| [`embedder.py`](embedder.py) | Request local embeddings with bounded retries |
| [`vector_store.py`](vector_store.py) | Manage Qdrant evidence and shared cache storage operations |
| [`bm25_index.py`](bm25_index.py) | Maintain and persist the keyword index |
| [`schemas.py`](schemas.py) | Define extracted pages, stored chunks and ingestion summaries |
| [`pii_shield.py`](pii_shield.py) | Produce redacted transmission copies for cloud callers |

Ingestion finishes when usable chunks and both search indexes are available. Query rewriting, hybrid retrieval, reranking, evidence selection, answer generation and citation verification belong to later layers. The [evaluation results](../evaluation/RESULTS.md) assess the resulting application, while this layer provides the source evidence those stages depend on.
