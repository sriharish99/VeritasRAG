# Chunking
CHUNK_SIZE: int = 700
CHUNK_OVERLAP: int = 120

# Retrieval
RETRIEVAL_TOP_K: int = 60       # candidates from both BM25 and dense retrieval
RRF_K: int = 60                 # RRF smoothing constant
RERANK_TOP_N: int = 5           # final chunks after cross-encoder re-ranking

# Semantic cache
CACHE_THRESHOLD: float = 0.96   # cosine similarity threshold for a cache hit
CACHE_TTL_DAYS: int = 7         # entries older than this are invalidated

# Deterministic router
ROUTING_TOP1: float = 0.85      # reranker top-1 score must exceed this -> local
ROUTING_GAP: float = 0.20       # gap between top-1 and top-5 must exceed this -> local
ROUTING_QUERY_LEN: int = 25     # query token count must be below this -> local
ROUTING_ENTITIES: int = 3       # named entity count must be below this -> local

# NLI verification
NLI_THRESHOLD: float = 0.50     # entailment score below this triggers retry
MAX_RETRY_COUNT: int = 2        # maximum retries before falling back

# Generation
FALLBACK_MESSAGE: str = (
    "I cannot answer this based on available policy documents."
    "Please contact HR directly for assistance."
)

# Qdrant collections
COLLECTION_HR_POLICIES: str = "hr_policies"
COLLECTION_SEMANTIC_CACHE: str = "semantic_cache"
EMBEDDING_DIM: int = 768        # nomic-embed-text output dimension