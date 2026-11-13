"""Render operational metrics, document jobs, and administrative maintenance actions."""
import re
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import requests
import streamlit as st

from ui.api_client import (
    clear_cache,
    delete_document,
    get_admin_config,
    get_admin_status,
    get_documents,
    get_job_status,
    get_metrics,
    get_traces,
    post_ingest,
    rebuild_bm25,
    set_rewrite_backend,
)

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_MAX_ACTIVE_JOBS = 3
_STAGE_ORDER = [
    "query_rewrite", "cache_check", "retrieval",
    "agent", "routing", "generation", "verification",
    "calibration", "response",
]


def _stage_key(key: str) -> str:
    if key.startswith("routing_decision"):
        return "routing"
    if re.match(r"^(retrieval|generation|verification)_\d+$", key):
        return key.rsplit("_", 1)[0]
    return key


def _aggregate_stage_ms(traces: List[Dict[str, Any]]) -> Dict[str, int]:
    """Average stage totals per non-cached request with recorded timing data."""
    stage_sums: Dict[str, int] = {}
    n = 0
    for t in traces:
        if t.get("cache_hit"):
            continue
        lat = t.get("latency_per_node") or {}
        if not lat:
            continue
        n += 1
        query_stage: Dict[str, int] = {}
        for key, ms in lat.items():
            stage = _stage_key(key)
            query_stage[stage] = query_stage.get(stage, 0) + ms
        for stage, ms in query_stage.items():
            stage_sums[stage] = stage_sums.get(stage, 0) + ms
    if n == 0:
        return {}
    return {stage: round(stage_sums[stage] / n) for stage in _STAGE_ORDER if stage in stage_sums}


def _notify(text: str, level: str = "success"):
    st.session_state["admin_notification"] = {"text": text, "level": level}


def _show_notification():
    n = st.session_state.pop("admin_notification", None)
    if n:
        level = n.get("level", "success")
        if level == "success":
            st.success(n["text"])
        elif level == "error":
            st.error(n["text"])
        elif level == "warning":
            st.warning(n["text"])
        else:
            st.info(n["text"])


def _auto_check_jobs(token: str) -> bool:
    """Poll session-tracked jobs during a render and archive terminal outcomes.

    Return whether jobs left the active list so the caller can refresh the view.
    This does not schedule polling or cancel jobs when the browser disconnects.
    """
    active_jobs = st.session_state.get("vr_active_jobs") or []
    if not active_jobs:
        return False
    jobs_to_remove = []
    history = st.session_state.setdefault("vr_job_history", [])
    for job_info in active_jobs:
        job_id = job_info["job_id"]
        doc_name = job_info["doc_name"]
        try:
            job = get_job_status(token, job_id)
            s = job["status"]
            if s == "complete":
                history.append({
                    "doc_name": doc_name,
                    "status": "complete",
                    "chunks": job.get("chunk_count", "?"),
                })
                _notify(f"'{doc_name}' complete - {job.get('chunk_count', '?')} chunks.")
                jobs_to_remove.append(job_id)
                st.session_state.pop("vr_doc_list", None)
            elif s == "failed":
                history.append({
                    "doc_name": doc_name,
                    "status": "failed",
                    "error": job.get("error_message", "unknown"),
                })
                _notify(
                    f"'{doc_name}' failed: {job.get('error_message', 'unknown')}",
                    "error",
                )
                jobs_to_remove.append(job_id)
        except Exception:
            pass
    if jobs_to_remove:
        st.session_state["vr_active_jobs"] = [
            j for j in active_jobs if j["job_id"] not in jobs_to_remove
        ]
        return True
    return False


def render_overview(token: str, days: int):
    _show_notification()

    st.markdown("### System Health")
    try:
        status = get_admin_status(token)
    except requests.exceptions.HTTPError as exc:
        if exc.response.status_code == 403:
            st.error("Admin token required. This token does not have admin rights.", icon="🔒")
            return
        st.error(f"API error: {exc}", icon="🔴")
        return
    except Exception as exc:
        st.error(f"Cannot reach the API: {exc}", icon="🔴")
        return

    hc1, hc2, hc3, hc4, hc5 = st.columns(5)
    hc1.metric("Qdrant", "OK" if status["qdrant_ok"] else "Down")
    hc2.metric("Ollama", "OK" if status["ollama_ok"] else "Down")
    hc3.metric("BM25 index", "Loaded" if status["bm25_loaded"] else "Not loaded")
    hc4.metric("Documents", status["document_count"])
    hc5.metric("Cache entries", status["cache_entry_count"])

    st.divider()

    st.markdown(f"### Summary - last {days} days")
    try:
        m = get_metrics(token, days)
    except Exception as exc:
        st.warning(f"Could not load metrics: {exc}")
        m = None

    if m and m["total_queries"] > 0:
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("Queries", m["total_queries"])
        mc2.metric("Cache hit rate", f"{m['cache_hit_rate']:.1%}")
        mc3.metric("Cloud %", f"{m['cloud_pct']:.1%}")
        mc4.metric("Local %", f"{m['local_pct']:.1%}")
        mc5.metric("Fallback rate", f"{m['fallback_rate']:.1%}")
    elif m:
        st.info(f"No queries in the last {days} days.", icon="ℹ️")

    st.divider()

    st.markdown(f"### Latency - last {days} days")
    if m and m["total_queries"] > 0:
        lc1, lc2, lc3, lc4 = st.columns(4)
        lc1.metric("P50 (all)", f"{m['p50_total_ms'] / 1000:.2f} s",
                   help="All requests including cache hits")
        lc2.metric("P95 (all)", f"{m['p95_total_ms'] / 1000:.2f} s",
                   help="All requests including cache hits")
        lc3.metric("P50 (non-cache)", f"{m['p50_noncached_ms'] / 1000:.2f} s",
                   help="Excludes cache hits; includes generation, fallback and clarification requests")
        lc4.metric("P95 (non-cache)", f"{m['p95_noncached_ms'] / 1000:.2f} s",
                   help="Excludes cache hits; includes generation, fallback and clarification requests")

    try:
        traces = get_traces(token, n=50)
    except Exception:
        traces = []

    stage_ms = _aggregate_stage_ms(traces)
    if stage_ms:
        df_lat = pd.DataFrame(
            {"Stage": list(stage_ms.keys()), "Avg ms": list(stage_ms.values())}
        )
        # Keep stage order explicit when rendering categorical chart labels.
        stage_order = list(df_lat["Stage"])
        chart = (
            alt.Chart(df_lat)
            .mark_bar()
            .encode(
                x=alt.X("Stage:N", sort=stage_order,
                        axis=alt.Axis(labelAngle=-30)),
                y=alt.Y("Avg ms:Q"),
                tooltip=["Stage:N", "Avg ms:Q"],
            )
            .properties(height=200)
        )
        st.caption("Per-stage average · non-cached requests within latest 50 live traces · pipeline order")
        st.altair_chart(chart, use_container_width=True)
    else:
        st.caption("Per-stage breakdown available after at least one non-cached query.")

    if m and m["total_queries"] > 0:
        st.divider()
        st.markdown(f"### Average answer-generation time - last {days} days")
        st.caption(
            "Includes initial generation and any repair; excludes rewrite, retrieval, planning, and verification. "
            "Source: SQLite records for the selected period - different time window from the stage chart above."
        )
        local_n = m.get("avg_local_generation_n", 0)
        cloud_n = m.get("avg_cloud_generation_n", 0)
        local_ms = m.get("avg_local_generation_ms")
        cloud_ms = m.get("avg_cloud_generation_ms")
        gc1, gc2 = st.columns(2)
        gc1.metric(
            f"Local generation (n={local_n})",
            f"{local_ms / 1000:.2f} s" if local_ms is not None else "N/A",
        )
        gc2.metric(
            f"Cloud generation (n={cloud_n})",
            f"{cloud_ms / 1000:.2f} s" if cloud_ms is not None else "N/A",
        )

        local_rw_n = m.get("avg_local_rewrite_n", 0)
        local_rw_ms = m.get("avg_local_rewrite_ms")
        cloud_rw_n = m.get("avg_cloud_rewrite_n", 0)
        cloud_rw_ms = m.get("avg_cloud_rewrite_ms")
        st.caption("Average rewrite time - changed queries only")
        rw1, rw2 = st.columns(2)
        rw1.metric(
            f"Local rewrite (n={local_rw_n})",
            f"{local_rw_ms / 1000:.2f} s" if local_rw_ms is not None else "N/A",
        )
        rw2.metric(
            f"Cloud rewrite (n={cloud_rw_n})",
            f"{cloud_rw_ms / 1000:.2f} s" if cloud_rw_ms is not None else "N/A",
        )

    st.divider()

    st.markdown(f"### Route Distribution - last {days} days")
    if m and m["total_queries"] > 0:
        total = m["total_queries"]
        dist_data = {}
        if m["cache_hit_rate"] > 0:
            dist_data["Cache"] = round(m["cache_hit_rate"] * total)
        if m["local_pct"] > 0:
            dist_data["Local"] = round(m["local_pct"] * total)
        if m["cloud_pct"] > 0:
            dist_data["Cloud"] = round(m["cloud_pct"] * total)
        other = max(0, total - sum(dist_data.values()))
        if other > 0:
            dist_data["Other"] = other
        df_route = pd.DataFrame(
            {"Route": list(dist_data.keys()), "Queries": list(dist_data.values())}
        )
        st.bar_chart(df_route.set_index("Route"), use_container_width=True)
    else:
        st.caption("No data yet.")

    if m and m["total_queries"] > 0:
        st.divider()
        st.markdown(f"### Token Usage (Groq) - last {days} days")
        st.metric(
            "Estimated Groq tokens",
            f"{m['groq_estimated_tokens']:,}",
            help="Recorded cloud generation, rewrite and agent-planning tokens, including repair attempts.",
        )


def render_documents(token: str):
    if _auto_check_jobs(token):
        st.rerun()

    _show_notification()

    st.markdown("### Documents")

    try:
        docs = get_documents(token)
    except requests.exceptions.HTTPError as exc:
        if exc.response.status_code == 403:
            st.error("Admin token required.", icon="🔒")
            return
        st.error(f"API error: {exc}", icon="🔴")
        return
    except Exception as exc:
        st.error(f"Cannot reach the API: {exc}", icon="🔴")
        return

    if docs:
        df_docs = pd.DataFrame([
            {
                "Name": d["doc_name"],
                "Chunks": d.get("chunk_count") or "-",
                "Ingested (UTC)": (d.get("ingested_at") or "")[:16].replace("T", " ") + " UTC",
                "Version": d.get("version", 1),
                "doc_id": d["doc_id"],
            }
            for d in docs
        ])
        st.dataframe(
            df_docs.drop(columns=["doc_id"]),
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Delete a document", expanded=False):
            del_name = st.selectbox(
                "Select document",
                options=[d["doc_name"] for d in docs],
                key="del_doc_select",
            )
            confirm_key = "confirm_del_doc"

            if not st.session_state.get(confirm_key):
                if st.button("Delete", type="secondary", key="del_doc_btn"):
                    st.session_state[confirm_key] = del_name
                    st.rerun()
            else:
                confirmed_name = st.session_state[confirm_key]
                confirmed_doc_id = next(
                    (d["doc_id"] for d in docs if d["doc_name"] == confirmed_name),
                    None,
                )
                affected_names = [
                    d["doc_name"] for d in docs if d["doc_id"] == confirmed_doc_id
                ]
                st.warning(
                    "Permanently delete this file's indexed content and all document names "
                    f"sharing it: {', '.join(affected_names) or confirmed_name}? "
                    "This cannot be undone.",
                    icon="⚠️",
                )
                c1, c2, _ = st.columns([1, 1, 4])
                with c1:
                    if st.button("Yes, delete", type="primary", key="del_doc_confirm"):
                        doc_id = confirmed_doc_id
                        if doc_id:
                            try:
                                delete_document(token, doc_id)
                                _notify(f"Deleted file and document names: {', '.join(affected_names)}.")
                                st.session_state.pop("vr_doc_list", None)
                            except Exception as exc:
                                _notify(
                                    f"Delete may have partially succeeded: {exc}. "
                                    "Check document list before retrying.",
                                    "error",
                                )
                        st.session_state.pop(confirm_key, None)
                        st.rerun()
                with c2:
                    if st.button("Cancel", key="del_doc_cancel"):
                        st.session_state.pop(confirm_key, None)
                        st.rerun()
    else:
        st.info("No documents ingested yet.", icon="📄")

    st.divider()

    active_jobs = st.session_state.get("vr_active_jobs") or []
    job_history = st.session_state.get("vr_job_history") or []

    if active_jobs:
        st.markdown("**Active ingestion jobs**")
        for job_info in active_jobs:
            st.text(f"{job_info['doc_name']}  ({job_info['job_id'][:8]}…)  - in progress")
        if st.button("Refresh status", key="vr_refresh_jobs"):
            if _auto_check_jobs(token):
                st.rerun()
            else:
                st.info("Jobs are still running. Check back in a moment.")

    if job_history:
        st.markdown("**Recent ingestion results**")
        for h in reversed(job_history[-10:]):
            if h["status"] == "complete":
                st.success(f"{h['doc_name']} - complete, {h['chunks']} chunks")
            else:
                st.error(f"{h['doc_name']} - failed: {h.get('error', 'unknown')}")

    st.markdown("**Upload a new document**")
    if len(active_jobs) >= _MAX_ACTIVE_JOBS:
        st.info(
            f"Up to {_MAX_ACTIVE_JOBS} active ingestion jobs tracked; jobs are processed one at a time. "
            "Wait for current jobs to complete before uploading more."
        )
    else:
        with st.form("ingest_form", clear_on_submit=True):
            uploaded = st.file_uploader(
                "File (PDF, HTML, TXT - max 50 MB)",
                type=["pdf", "html", "htm", "txt"],
                max_upload_size=_MAX_UPLOAD_BYTES // (1024 * 1024),
            )
            doc_name_input = st.text_input(
                "Document name",
                placeholder="e.g. Leave Policy 2025",
            )
            ingest_btn = st.form_submit_button("Upload & Ingest", type="primary")

        if ingest_btn:
            if not uploaded:
                st.error("Please select a file.")
            elif uploaded.size > _MAX_UPLOAD_BYTES:
                st.error(
                    f"File is {uploaded.size // (1024 * 1024)} MB, "
                    "which exceeds the 50 MB limit."
                )
            elif not doc_name_input.strip():
                st.error("Please enter a document name.")
            else:
                with st.spinner(f"Uploading '{uploaded.name}'…"):
                    try:
                        resp = post_ingest(
                            token,
                            file_bytes=uploaded.read(),
                            filename=uploaded.name,
                            doc_name=doc_name_input.strip(),
                        )
                        job_id = resp["job_id"]
                        jobs = st.session_state.setdefault("vr_active_jobs", [])
                        jobs.append({"job_id": job_id, "doc_name": doc_name_input.strip()})
                        _notify(
                            f"Queued - job ID: {job_id[:8]}…  "
                            "Use Refresh status to check progress."
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Upload failed: {exc}")

    st.divider()

    with st.expander("Advanced maintenance", expanded=False):
        st.caption("Manage search indexes, cached answers and the follow-up rewrite backend.")

        st.markdown("**BM25 index**")
        st.caption("Rebuild after a failed document delete or if keyword search seems stale.")

        if not st.session_state.get("confirm_rebuild_bm25"):
            if st.button("Rebuild BM25 index", type="secondary", key="rebuild_bm25_btn"):
                st.session_state.confirm_rebuild_bm25 = True
                st.rerun()
        else:
            st.warning("Rebuild the BM25 index from all current Qdrant chunks. Confirm?")
            rb1, rb2, _ = st.columns([1, 1, 4])
            with rb1:
                if st.button("Yes, rebuild", type="primary", key="rebuild_bm25_confirm"):
                    with st.spinner("Rebuilding…"):
                        try:
                            result = rebuild_bm25(token)
                            _notify(f"BM25 rebuilt - {result.get('chunk_count', '?')} chunks indexed.")
                        except Exception as exc:
                            _notify(f"Rebuild failed: {exc}", "error")
                    st.session_state.confirm_rebuild_bm25 = False
                    st.rerun()
            with rb2:
                if st.button("Cancel", key="rebuild_bm25_cancel"):
                    st.session_state.confirm_rebuild_bm25 = False
                    st.rerun()

        st.divider()

        st.markdown("**Semantic cache**")
        st.caption(
            "Auto-cleared whenever a document is deleted. "
            "Clear manually to remove saved answers after document updates or configuration changes."
        )

        if not st.session_state.get("confirm_clear_cache"):
            if st.button("Clear semantic cache", type="secondary", key="clear_cache_btn"):
                st.session_state.confirm_clear_cache = True
                st.rerun()
        else:
            st.warning("This will delete all cached answers. Confirm?")
            col_yes, col_no, _ = st.columns([1, 1, 4])
            with col_yes:
                clear_confirmed = st.button("Yes, clear", type="primary", key="cache_clear_confirm")
            with col_no:
                if st.button("Cancel", key="cache_clear_cancel"):
                    st.session_state.confirm_clear_cache = False
                    st.rerun()

            if clear_confirmed:
                try:
                    with st.spinner("Clearing cached answers..."):
                        clear_cache(token)
                    _notify("Semantic cache cleared.")
                except requests.exceptions.ReadTimeout:
                    _notify(
                        "The request timed out. Cache clearing may have completed. "
                        "Open Overview and check Cache entries before trying again.",
                        "warning",
                    )
                except Exception as exc:
                    _notify(f"Could not clear the semantic cache: {exc}", "error")
                st.session_state.confirm_clear_cache = False
                st.rerun()

        st.divider()

        st.markdown("**Query rewrite backend**")
        st.caption(
            "Controls which LLM rewrites follow-up questions into standalone queries. "
            "Takes effect immediately for all users."
        )

        try:
            cfg = get_admin_config(token)
            current_backend = cfg.get("rewrite_backend", "cloud")
        except Exception:
            current_backend = None

        if current_backend is not None:
            _label = {"cloud": "Cloud (Groq)", "local": "Local (Ollama)"}
            st.caption(f"Active: **{_label.get(current_backend, current_backend)}**")
            rbc1, rbc2, _ = st.columns([1, 1, 4])
            with rbc1:
                if st.button(
                    "Cloud (Groq)",
                    key="rb_cloud_btn",
                    disabled=(current_backend == "cloud"),
                ):
                    try:
                        set_rewrite_backend(token, "cloud")
                        _notify("Rewrite backend → Cloud (Groq).")
                    except Exception as exc:
                        _notify(f"Failed: {exc}", "error")
                    st.rerun()
            with rbc2:
                if st.button(
                    "Local (Ollama)",
                    key="rb_local_btn",
                    disabled=(current_backend == "local"),
                ):
                    try:
                        set_rewrite_backend(token, "local")
                        _notify("Rewrite backend → Local (Ollama).")
                    except Exception as exc:
                        _notify(f"Failed: {exc}", "error")
                    st.rerun()
        else:
            st.warning("Could not load rewrite backend setting.", icon="⚠️")
