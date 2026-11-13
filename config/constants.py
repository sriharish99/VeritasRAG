"""Pipeline limits and defaults.

Chunk sizes use the ingestion tokenizer; prompt budgets use the generation token
counter. Revisit budgets and routing thresholds when changing models or the corpus.
Deployment-specific settings are defined in config.settings.
"""

# Chunking: overlap preserves local context but does not guarantee intact clauses.
CHUNK_SIZE_TOKENS: int = 350
CHUNK_OVERLAP_TOKENS: int = 60

# Retrieval: candidate pools are fused before reranking and evidence-budget fitting.
RETRIEVAL_TOP_K: int = 60

# Rank smoothing controls how strongly reciprocal rank fusion favours top results.
RRF_K: int = 60

# Standard retrieval output count, not a guarantee of how many excerpts reach generation.
RERANK_TOP_N: int = 5

# Evidence-only input budgets. Whole chunks are omitted when they do not fit.
CONTEXT_BUDGET_CLOUD: int = 1800
CONTEXT_BUDGET_LOCAL: int = 1200

# Semantic cache: similarity alone does not guarantee equivalent questions.
# Corpus-version and expiry checks are applied separately.
CACHE_THRESHOLD: float = 0.95
CACHE_TTL_DAYS: int = 7

# Standard-mode routing selects local generation only when all four checks pass.
# Scores are model-dependent signals, not calibrated correctness probabilities.
ROUTING_TOP1: float = 0.85
ROUTING_GAP: float = 0.20
ROUTING_QUERY_LEN: int = 25
ROUTING_ENTITIES: int = 3

# One answer repair uses the same evidence; another verification failure falls back.
MAX_RETRY_COUNT: int = 1

# User-facing response when generation or verification cannot produce a usable answer.
FALLBACK_MESSAGE: str = (
    "I cannot answer this based on available policy documents. "
    "Please contact HR directly for assistance."
)

# Total input ceilings, including instructions, question, evidence and repair content.
# Output limits are configured in the clients; input plus output must fit the model.
TOTAL_PROMPT_BUDGET_CLOUD: int = 8192
TOTAL_PROMPT_BUDGET_LOCAL: int = 7168

# Generation-input length guard; this is not a prompt-injection detector.
MAX_QUERY_TOKENS: int = 500

# Bounded agent: search calls exclude terminal selection/clarification calls.
# These limits bound work per invocation; they do not enforce provider rate limits.
AGENT_MAX_TOOL_CALLS: int = 2
AGENT_MAX_PLANNING_CALLS: int = 3

# Cloud planning model identifier; must support the agent's tool-calling interface.
AGENT_PLANNING_MODEL: str = "openai/gpt-oss-120b"

# Character cap for initial planning content and individual tool-result messages.
AGENT_MAX_INPUT_CHARS: int = 4000

# Planning output allowance includes reasoning tokens when the backend counts them.
AGENT_MAX_OUTPUT_TOKENS: int = 2048
AGENT_PLANNING_TIMEOUT_S: int = 30

# Maximum recent user/assistant pairs considered by query rewriting.
# The rewriter additionally trims history to its own input budget.
CONVERSATION_HISTORY_WINDOW: int = 6

# Separate collections keep document retrieval and cached answers independent.
COLLECTION_HR_POLICIES: str = "hr_policies"
COLLECTION_SEMANTIC_CACHE: str = "semantic_cache"

# Must match embedding output dimensions and both collection vector configurations.
# Embedding-model changes require rebuilding affected vectors, indexes and caches.
EMBEDDING_DIM: int = 768
