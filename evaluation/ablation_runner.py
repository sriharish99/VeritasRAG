"""Generate persisted pipeline answers for later, separate quality scoring.

Run the complete standard baseline first:
    python evaluation/ablation_runner.py --config cloud_rewrite_no_cache

Then compare selected comparison/multi-section questions in agent mode:
    python evaluation/ablation_runner.py --config agent_cloud_rewrite_no_cache --baseline-results evaluation/results/<baseline>_inference.json

Use --ids q_006 q_026 to choose a reviewed subset without editing the dataset.
Agent follow-ups replay prerequisite baseline turns rather than generating a
different history. Support turns are excluded from the comparison results.

Cloud calls are paced individually within this process. Token reservations are
estimates, not native provider counts; returned usage and rate-limit responses
remain authoritative. Do not share the account quota with other workloads during
a run. No quality judge is called by this script.
"""
import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import List

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

# Initialise the ML runtime before importing graph clients.
import sentence_transformers  # noqa: E402, F401

from evaluation.cloud_rate_limit import CloudRateLimiter  # noqa: E402
from evaluation.experiment_configs import CONFIGS, NoOpSemCache, RunConfig, V2GoldenItem  # noqa: E402

_RESULTS_DIR = _ROOT / "evaluation/results"
_DEFAULT_DATASET = _ROOT / "evaluation/golden_dataset_ablation_v2.json"
_MULTI_TOPIC_CATEGORIES = {"comparison", "multi-section"}


@contextmanager
def _paced_cloud_clients(settings, limiter):
    """Inject paced clients only for this offline graph run, then restore adapters."""
    from groq import Groq
    import generation.clients.groq_client as generation_client
    import pipeline.nodes.agent_node as agent_node

    client = Groq(api_key=settings.groq_api_key, max_retries=0)
    proxy = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: limiter.create(client, **kwargs)
    )))
    previous = generation_client._client, agent_node._groq_client
    generation_client._client = agent_node._groq_client = proxy
    try:
        yield
    finally:
        generation_client._client, agent_node._groq_client = previous
        client.close()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_hash() -> str:
    digest = hashlib.sha256()
    for directory in ("agent", "config", "db", "generation", "ingestion",
                      "observability", "pipeline", "retrieval", "verification"):
        for path in sorted((_ROOT / directory).rglob("*.py")):
            digest.update(path.relative_to(_ROOT).as_posix().encode())
            digest.update(path.read_bytes())
    for filename in ("ablation_runner.py", "experiment_configs.py", "cloud_rate_limit.py"):
        digest.update((_ROOT / "evaluation" / filename).read_bytes())
    return digest.hexdigest()


def _load_dataset(path: Path) -> List[V2GoldenItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Dataset must be a non-empty JSON array.")
    return [V2GoldenItem(**entry) for entry in raw]


def _validate_dataset(items: List[V2GoldenItem]) -> None:
    duplicates = [key for key, count in Counter(item.id for item in items).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate question IDs: {duplicates}")
    by_id = {item.id: item for item in items}
    for item in items:
        if not item.id or not item.question.strip():
            raise ValueError("Every item needs an ID and a non-empty question.")
        if item.expected_behavior not in {"answer", "refuse", "clarify"}:
            raise ValueError(f"{item.id}: unsupported expected_behavior.")
        if not isinstance(item.required_facts, list) or not isinstance(item.reference_contexts, list):
            raise ValueError(f"{item.id}: facts and contexts must be lists.")
        if not isinstance(item.turn_order, int) or item.turn_order < 1:
            raise ValueError(f"{item.id}: invalid turn order.")
        if item.turn_order == 1 and item.parent_id:
            raise ValueError(f"{item.id}: first turn cannot have a parent.")
        if item.turn_order > 1:
            parent = by_id.get(item.parent_id)
            if (not parent or not item.conversation_group
                    or parent.conversation_group != item.conversation_group
                    or parent.turn_order != item.turn_order - 1
                    or parent.doc_name != item.doc_name):
                raise ValueError(f"{item.id}: inconsistent conversation parent.")
    groups = {}
    for item in items:
        if item.conversation_group:
            groups.setdefault(item.conversation_group, []).append(item.turn_order)
    if any(len(turns) != len(set(turns)) for turns in groups.values()):
        raise ValueError("Conversation groups cannot contain duplicate turn orders.")


def _select_items(items, config: RunConfig, ids):
    by_id = {item.id: item for item in items}
    if ids:
        unknown = set(ids) - by_id.keys()
        if unknown:
            raise ValueError(f"Unknown selected IDs: {sorted(unknown)}")
        selected = set(ids)
    elif config.mode == "agent":
        selected = {item.id for item in items if item.category in _MULTI_TOPIC_CATEGORIES}
    else:
        selected = set(by_id)
    if not selected:
        raise ValueError("No questions selected.")
    required = set(selected)
    for key in selected:
        parent = by_id[key].parent_id
        while parent:
            required.add(parent)
            parent = by_id[parent].parent_id
    ordered = sorted(
        (item for item in items if item.id in required),
        key=lambda item: (item.conversation_group or f"~{item.id}", item.turn_order),
    )
    return ordered, selected


def _save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _successful(row) -> bool:
    return bool(row) and "error" not in row and not row.get("blocked")


def _create_conversation(doc_name: str) -> str:
    from db.repository import create_conversation
    from db.session import SessionLocal

    with SessionLocal() as db:
        return create_conversation(db, "ablation_runner", doc_name or None).id


def _validate_documents(items):
    from db.document_registry import DocumentRegistry
    from db.session import SessionLocal

    with SessionLocal() as db:
        available = {row.logical_name for row in DocumentRegistry(db).list_all()}
    missing = {item.doc_name for item in items if item.doc_name} - available
    if missing:
        raise ValueError(f"Documents not registered: {sorted(missing)}; available: {sorted(available)}")


async def _invoke_pipeline(graph, item, conversation_id, conversation_store, config):
    from pipeline.schemas import QueryRequest, build_initial_state

    request = QueryRequest(
        query=item.question, conversation_id=conversation_id, session_id="ablation_runner",
        mode=config.mode, rewrite_backend=config.rewrite_backend,
    )
    started = time.monotonic()
    initial = await asyncio.to_thread(build_initial_state, request, conversation_store)
    state = await graph.ainvoke(initial)
    response = state.get("final_response") or {}
    generation = state.get("generation_result")
    row = {
        **asdict(item),
        "mode": config.mode,
        "rewritten_query": state.get("rewritten_query") or item.question,
        "rewrite_failed": bool(state.get("rewrite_failed", False)),
        "answer": response.get("answer", ""),
        # In agent mode these are selected accumulated candidates, not just initial retrieval.
        "retrieval_contexts": [chunk.text for chunk in state.get("chunks") or []],
        "generation_contexts": list(generation.evidence_texts) if generation else [],
        "evidence_chunk_ids": list(generation.evidence_chunk_ids) if generation else [],
        "citations": [
            citation.model_dump() if hasattr(citation, "model_dump") else citation
            for citation in response.get("citations", [])
        ],
        "latency_ms": int((time.monotonic() - started) * 1000),
        "latency_per_node": dict(state.get("latency_per_node") or {}),
        "route": state.get("route") or "none",
        "rewrite_route": state.get("rewrite_route") or "none",
        "model_used": response.get("model_used", ""),
        "verify_verdict": response.get("verify_verdict", ""),
        "cache_hit": bool(response.get("cache_hit", False)),
        "fallback": bool(state.get("fallback", False)),
        "needs_clarification": bool(state.get("needs_clarification", False)),
        "clarification_question": response.get("clarification_question"),
        "retry_count": int(state.get("retry_count", 0)),
        "conversation_id": conversation_id,
        "correlation_id": state.get("correlation_id", ""),
        "prompt_tokens": int(state.get("total_prompt_tokens", 0)),
        "completion_tokens": int(state.get("total_completion_tokens", 0)),
        "rewrite_prompt_tokens": int(state.get("rewrite_prompt_tokens", 0)),
        "rewrite_completion_tokens": int(state.get("rewrite_completion_tokens", 0)),
        "agent_planning_calls": int(state.get("agent_tool_calls", 0)),
        "agent_search_calls": int(state.get("agent_search_calls", 0)),
        "agent_planning_tokens": int(state.get("agent_planning_tokens", 0)),
        "agent_latency_ms": int(state.get("agent_latency_ms", 0)),
        "agent_stop_reason": state.get("agent_stop_reason", ""),
        "agent_tool_calls_log": state.get("agent_tool_calls_log") or [],
    }
    if row["cache_hit"]:
        raise RuntimeError("Evaluation unexpectedly served a semantic cache hit.")
    row["unexpected_outcome"] = item.expected_behavior == "answer" and (
        row["needs_clarification"] or row["fallback"]
        or row["verify_verdict"] not in {"pass"}
    )
    return row


async def run_phase1(items, selected, graph, conversation_store, config,
                     checkpoint, checkpoint_path, limiter, baseline):
    completed = checkpoint["results"]
    groups = {}
    for item in items:
        groups.setdefault(item.conversation_group or item.id, []).append(item)

    # Restart incomplete chains from a fresh parent, avoiding saved prior attempts.
    for group, members in groups.items():
        if not all(_successful(completed.get(item.id)) for item in members):
            for item in members:
                completed.pop(item.id, None)
            checkpoint["conversation_ids"].pop(group, None)
    _save_json(checkpoint_path, checkpoint)

    for group, members in groups.items():
        if all(_successful(completed.get(item.id)) for item in members):
            print(f"SKIP {group}: complete checkpoint group")
            continue
        conversation_id = _create_conversation(members[0].doc_name)
        checkpoint["conversation_ids"][group] = conversation_id
        for item in members:
            support_only = item.id not in selected
            if item.parent_id and not _successful(completed.get(item.parent_id)):
                row = {**asdict(item), "blocked": True, "reason": "Parent execution failed."}
            else:
                print(f"{item.id}: {'baseline context' if support_only and baseline else config.mode}")
                call_start = len(limiter.calls)
                try:
                    if support_only and baseline:
                        source = baseline[item.id]
                        await asyncio.to_thread(
                            conversation_store.save_turn, conversation_id,
                            item.question, source["answer"], source.get("citations", []),
                            source.get("verify_verdict", ""), source.get("model_used"),
                        )
                        row = {**asdict(item), "answer": source["answer"], "replayed_from_baseline": True}
                    else:
                        row = await _invoke_pipeline(
                            graph, item, conversation_id, conversation_store, config,
                        )
                    if item.conversation_group:
                        history, _ = await asyncio.to_thread(
                            conversation_store.load_history, conversation_id,
                        )
                        if (len(history) < 2 or history[-2]["content"] != item.question
                                or history[-1]["content"] != row["answer"]):
                            raise RuntimeError("Conversation turn was not persisted correctly.")
                except Exception as exc:
                    row = {**asdict(item), "error": str(exc)}
                calls = limiter.calls[call_start:]
                row["cloud_requests"] = sum(call["attempted"] for call in calls)
                row["cloud_tokens"] = sum(call["tokens"] for call in calls)
                row["cloud_failed_attempts"] = sum(bool(call["error"]) for call in calls)
                row["cloud_throttle_wait_ms"] = sum(call["wait_ms"] for call in calls)
                if "latency_ms" in row:
                    row["latency_excluding_throttle_ms"] = max(
                        0, row["latency_ms"] - row["cloud_throttle_wait_ms"]
                    )
                # A swallowed final provider failure is an execution error, not a quality score.
                terminal_errors = [call["error"] for call in calls if call["terminal"]]
                if terminal_errors:
                    row["error"] = f"Cloud call failed: {terminal_errors[-1]}"
                row["cloud_call_errors"] = [call["error"] for call in calls if call["error"]]
            row["support_only"] = support_only
            completed[item.id] = row
            _save_json(checkpoint_path, checkpoint)
            print(f"  {'FAILED' if not _successful(row) else 'saved'}")
            if "error" in row:
                print("Execution stopped. Resolve the error, then resume this run.")
                return completed
    return completed


def _metadata(settings, config, path, selected, items, args):
    from config.constants import AGENT_PLANNING_MODEL
    from db.document_registry import get_doc_version_hash

    corpus = get_doc_version_hash()
    if not corpus:
        raise ValueError("No registered corpus revision is available.")
    return {
        "dataset_hash": _file_hash(path), "config": asdict(config),
        "selected_ids": sorted(selected), "execution_ids": [item.id for item in items],
        "generation_model": settings.groq_generation_model,
        "rewrite_model": settings.groq_rewrite_model, "local_model": settings.ollama_model,
        "planning_model": AGENT_PLANNING_MODEL,
        "ollama_base_url": settings.ollama_base_url,
        "corpus_hash": corpus, "bm25_hash": _file_hash(Path(settings.bm25_index_path)),
        "source_hash": _source_hash(), "cloud_rpm": args.cloud_rpm, "cloud_tpm": args.cloud_tpm,
        "latency_note": "latency_ms and stage timings include pacing; use latency_excluding_throttle_ms for comparison",
        "baseline_hash": _file_hash(Path(args.baseline_results)) if args.baseline_results else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate pipeline answers; no RAGAS judging.")
    parser.add_argument("--config", choices=list(CONFIGS), default="cloud_rewrite_no_cache")
    parser.add_argument("--dataset", default=str(_DEFAULT_DATASET))
    parser.add_argument("--ids", nargs="+", help="Optional scored question IDs; parents are included as support.")
    parser.add_argument("--baseline-results", help="Standard inference file required for agent comparisons.")
    parser.add_argument("--cloud-rpm", type=int, default=30)
    parser.add_argument("--cloud-tpm", type=int, default=8000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if Path.cwd() != _ROOT:
        parser.error("Run from the project root so deployment data paths are consistent.")
    if args.resume and not args.run_id:
        parser.error("--resume requires --run-id.")
    if args.run_id and (Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}):
        parser.error("--run-id must be a filename component.")
    config = CONFIGS[args.config]
    if config.mode == "agent" and not args.baseline_results:
        parser.error("Agent comparisons require --baseline-results from the standard run.")
    if config.mode != "agent" and args.baseline_results:
        parser.error("--baseline-results applies only to agent comparisons.")
    dataset_path = Path(args.dataset)
    all_items = _load_dataset(dataset_path)
    _validate_dataset(all_items)
    items, selected = _select_items(all_items, config, args.ids)
    limiter = CloudRateLimiter(args.cloud_rpm, args.cloud_tpm)

    run_id = args.run_id or f"{config.name}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    checkpoint_path = _RESULTS_DIR / f"{run_id}_checkpoint.json"
    inference_path = _RESULTS_DIR / f"{run_id}_inference.json"
    if not args.resume and (checkpoint_path.exists() or inference_path.exists()):
        parser.error("Run ID already exists; use --resume or a different ID.")

    from config.settings import get_settings
    from db.conversation_store import SQLiteConversationStore
    from db.session import create_tables
    from ingestion.bm25_index import BM25Index
    from ingestion.pii_shield import get_nlp_model
    from ingestion.vector_store import VectorStore
    from pipeline.graph import build_graph
    from retrieval.reranker import warmup
    from verification.citation_verifier import CitationVerifier

    settings = get_settings()
    create_tables()
    _validate_documents(items)
    metadata = _metadata(settings, config, dataset_path, selected, items, args)
    baseline = {}
    if args.baseline_results:
        baseline_file = json.loads(Path(args.baseline_results).read_text(encoding="utf-8"))
        baseline_meta = baseline_file["config"]
        if baseline_meta["config"]["mode"] != "standard":
            raise ValueError("Baseline must use standard mode.")
        for key in ("dataset_hash", "corpus_hash", "bm25_hash", "source_hash",
                    "generation_model", "rewrite_model", "local_model", "ollama_base_url"):
            if baseline_meta.get(key) != metadata[key]:
                raise ValueError(f"Baseline mismatch: {key}")
        if baseline_meta["config"]["rewrite_backend"] != config.rewrite_backend:
            raise ValueError("Baseline rewrite backend differs.")
        baseline = {row["id"]: row for row in baseline_file["results"]}
        for item in items:
            row = baseline.get(item.id)
            if not _successful(row):
                raise ValueError(f"Baseline has no successful execution for {item.id}.")

    if args.resume:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        pacing_keys = {"cloud_rpm", "cloud_tpm"}
        previous_settings = {key: value for key, value in checkpoint["meta"].items() if key not in pacing_keys}
        current_settings = {key: value for key, value in metadata.items() if key not in pacing_keys}
        if previous_settings != current_settings:
            raise ValueError("Checkpoint settings, dataset, code or corpus changed; use a new run ID.")
        checkpoint["meta"] = metadata
    else:
        checkpoint = {"meta": metadata, "results": {}, "conversation_ids": {}}
    print(f"Run ID: {run_id}; scored: {len(selected)}; support: {len(items) - len(selected)}")
    print(f"Mode: {config.mode}; cloud pacing: {args.cloud_rpm} RPM / {args.cloud_tpm} TPM")
    print("Keep this corpus and account workload unchanged until the run finishes.")

    warmup()
    nlp = get_nlp_model()
    vector_store = VectorStore(host=settings.qdrant_host, port=settings.qdrant_port)
    bm25 = BM25Index()
    bm25.load(Path(settings.bm25_index_path))
    if not bm25.is_ready:
        raise ValueError("BM25 index is missing or could not be loaded; ingest documents first.")
    store = SQLiteConversationStore()
    graph = build_graph(
        vector_store=vector_store, bm25_index=bm25, sem_cache=NoOpSemCache(),
        citation_verifier=CitationVerifier(), nlp=nlp, conversation_store=store,
    )
    with _paced_cloud_clients(settings, limiter):
        completed = asyncio.run(run_phase1(
            items, selected, graph, store, config, checkpoint, checkpoint_path, limiter, baseline,
        ))
    rows = [
        completed[item.id] for item in items
        if item.id in selected and item.id in completed
    ]
    final = {
        "run_id": run_id, "config": metadata, "dataset": str(dataset_path),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_total": len(selected),
        "n_pending": len(selected) - len(rows),
        "n_completed": sum(_successful(row) for row in rows),
        "n_failed": sum("error" in row for row in rows),
        "n_blocked": sum(bool(row.get("blocked")) for row in rows),
        "n_unexpected": sum(bool(row.get("unexpected_outcome")) for row in rows),
        "results": rows,
        "support_results": [
            completed[item.id] for item in items
            if item.id not in selected and item.id in completed
        ],
    }
    _save_json(inference_path, final)
    print(f"Saved {final['n_completed']}/{len(selected)} executions to {inference_path}")
    print("Review errors and unexpected outcomes before scoring; policy failures remain quality outcomes.")
    print("Inference results are saved for quality scoring and experiment comparison.")
    if final["n_failed"] or final["n_blocked"] or final["n_pending"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
