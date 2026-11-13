"""Named inference experiments and the reviewed v2 dataset record contract.

The runner supplies these settings directly to the graph. Semantic answer caching
is disabled through NoOpSemCache so each question exercises the requested path.
The dataset contract is shared by ablation and held-out regression questions.
"""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class RunConfig:
    name: str
    description: str
    rewrite_backend: str = "cloud"       # "cloud" | "local"
    mode: str = "standard"


@dataclass
class V2GoldenItem:
    id: str
    question: str
    ground_truth: str
    required_facts: List[str]
    reference_contexts: List[dict]
    category: str
    difficulty: str
    doc_name: str
    expected_behavior: str
    turn_order: int
    parent_id: Optional[str] = None
    conversation_group: Optional[str] = None
    expected_standalone_question: Optional[str] = None


class NoOpSemCache:
    """
    Disable semantic answer reuse and insertion without deleting application caches.
    Every question proceeds beyond the cache check; rewriting still runs before it.
    """
    def check(self, *args, **kwargs):
        return None

    def store(self, *args, **kwargs) -> bool:
        return False


CONFIGS: dict = {
    "cloud_rewrite_no_cache": RunConfig(
        name="cloud_rewrite_no_cache",
        description="Cloud rewrite, semantic cache bypassed, standard mode",
        rewrite_backend="cloud",
        mode="standard",
    ),
    "local_rewrite_no_cache": RunConfig(
        name="local_rewrite_no_cache",
        description="Local rewrite, semantic cache bypassed, standard mode",
        rewrite_backend="local",
        mode="standard",
    ),
    "agent_cloud_rewrite_no_cache": RunConfig(
        name="agent_cloud_rewrite_no_cache",
        description="Cloud rewrite, semantic cache bypassed, selected agent questions",
        rewrite_backend="cloud",
        mode="agent",
    ),
}
