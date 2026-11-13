"""Inspect bounded live request traces alongside persisted citation-gate totals."""
from typing import Any, Dict, List

import pandas as pd
import requests
import streamlit as st

from ui.api_client import get_metrics, get_traces

_VERDICT_LABELS = {
    "pass": "Citation check passed",
    "neutral": "Abstained",
    "fail": "Verification gate failed",
    "clarification": "Clarification requested",
}


def render_request_inspector(token: str, days: int):
    try:
        traces = get_traces(token, n=50)
    except requests.exceptions.HTTPError as exc:
        if exc.response.status_code == 403:
            st.error("Admin token required. This token does not have admin rights.", icon="🔒")
            return
        st.error(f"API error loading traces: {exc}", icon="🔴")
        return
    except Exception as exc:
        st.error(f"Cannot reach the API: {exc}", icon="🔴")
        return

    try:
        m = get_metrics(token, days)
    except Exception as exc:
        st.warning(f"Could not load metrics: {exc}")
        m = None

    st.markdown("### Verification - latest 50 live requests")

    total = len(traces)
    cached = sum(1 for t in traces if t.get("cache_hit"))
    passed = sum(1 for t in traces if not t.get("cache_hit") and t.get("verify_verdict") == "pass")
    abstained = sum(1 for t in traces if not t.get("cache_hit") and t.get("verify_verdict") == "neutral")
    failed = sum(1 for t in traces if not t.get("cache_hit") and t.get("verify_verdict") == "fail")

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric(
        "Citation passed",
        passed,
        help="Answers that passed citation checks; factual support and numeric correctness are not assessed",
    )
    mc2.metric(
        "Abstained",
        abstained,
        help="Neutral outcomes, including refusals and generation fallbacks",
    )
    mc3.metric(
        "Gate failed",
        failed,
        help="Final verification failures, including citation issues and truncated output",
    )
    mc4.metric(
        "From cache",
        cached,
        help="Previously saved answers served from semantic cache; verification is not rerun",
    )
    st.caption(
        f"Last 50 live requests (in-memory, resets on restart) · "
        f"{total} requests shown. Persisted totals use the selected time window."
    )

    if m and m["total_queries"] > 0:
        st.caption(
            f"Persisted totals (last {days} days): "
            f"{m['total_queries']} queries · "
            f"{m['verification_pass_rate']:.1%} pass rate · "
            f"{m['fallback_rate']:.1%} fallback rate. "
            "Pass rate excludes cached, neutral and clarification responses."
        )

    if traces:
        st.divider()
        st.markdown("### Failed Verification Attempts")
        st.caption(
            "Counts failed verification attempts, including truncation and invalid citations; "
            "it is not a count of repair calls. Zero also includes cache hits, "
            "clarification and requests without a failed verification attempt."
        )
        retry_counts = pd.Series([t.get("retry_count", 0) for t in traces]).value_counts().sort_index()
        df_retry = pd.DataFrame({
            "Failed attempts": retry_counts.index.astype(str),
            "Queries": retry_counts.values,
        })
        st.bar_chart(df_retry.set_index("Failed attempts"), use_container_width=True)

    flagged = [t for t in traces if not t.get("cache_hit") and t.get("verify_verdict") == "fail"]
    if flagged:
        st.divider()
        st.markdown(f"### Flagged Requests ({len(flagged)})")
        st.caption("Requests whose verification gate failed - latest 50 live requests")
        rows = [
            {
                "Timestamp (UTC)": (t.get("timestamp") or "")[:16].replace("T", " ") + " UTC",
                "Query": (t.get("query") or "")[:60],
                "Route": t.get("route") or "",
                "Failed attempts": t.get("retry_count", 0),
                "Fallback": "Yes" if t.get("fallback") else "No",
            }
            for t in flagged
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Request Inspector")
    st.caption("Last 50 live requests (in-memory, resets on restart)")

    if not traces:
        st.info("No traces available yet - run some queries first.", icon="ℹ️")
        return

    traces_desc = list(reversed(traces))

    cid_to_trace: Dict[str, Dict[str, Any]] = {}
    cid_to_label: Dict[str, str] = {}
    cids: List[str] = []
    for t in traces_desc:
        cid = t.get("correlation_id") or f"trace_{len(cids)}"
        ts = (t.get("timestamp") or "")[:16].replace("T", " ") + " UTC"
        q = (t.get("query") or "")[:55]
        route = t.get("route") or ""
        cache_lbl = " (cache)" if t.get("cache_hit") else ""
        cids.append(cid)
        cid_to_trace[cid] = t
        cid_to_label[cid] = f"{ts}  [{route}{cache_lbl}]  {q}"

    prev_cid = st.session_state.get("quality_selected_cid")
    default_index = cids.index(prev_cid) if prev_cid in cids else 0

    selected_cid = st.selectbox(
        "Select a request",
        options=cids,
        format_func=lambda cid: cid_to_label.get(cid, cid),
        index=default_index,
        key="quality_trace_selector_cid",
    )
    st.session_state["quality_selected_cid"] = selected_cid

    t = cid_to_trace.get(selected_cid)
    if t:
        _render_trace_detail(t)


def _render_trace_detail(t: Dict[str, Any]):
    st.markdown(f"**Correlation ID:** `{t.get('correlation_id', '-')}`")

    verdict = t.get("verify_verdict") or "-"
    oc1, oc2, oc3, oc4 = st.columns(4)
    oc1.metric("Route", (t.get("route") or "-").upper())
    oc2.metric("Cache hit", "Yes" if t.get("cache_hit") else "No")
    oc3.metric("Verification", _VERDICT_LABELS.get(verdict, verdict))
    oc4.metric("Fallback", "Yes" if t.get("fallback") else "No")

    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Model", t.get("model_used") or "-")
    sc2.metric(
        "Failed attempts", t.get("retry_count", 0),
        help="Failed verification attempts, not repair calls; zero does not imply verification ran.",
    )
    sc3.metric("Tokens (p+c)", f"{t.get('total_prompt_tokens', 0)} + {t.get('total_completion_tokens', 0)}")
    sc4.metric("Timestamp", (t.get("timestamp") or "")[:16].replace("T", " "))

    with st.expander("Query & Answer", expanded=True):
        st.markdown("**Original query**")
        st.code(t.get("query") or "-", language=None)
        rewritten = t.get("rewritten_query") or ""
        orig = t.get("query") or ""
        if rewritten and rewritten != orig:
            st.markdown("**Rewritten for retrieval**")
            st.code(rewritten, language=None)
        st.markdown("**Answer**")
        st.markdown(t.get("answer") or "-")

    flagged_sents = t.get("flagged_sentences") or []
    if not t.get("cache_hit"):
        if verdict == "pass":
            label = "Citation checks - passed"
            detail = "Citation checks passed; factual support and numeric correctness are not assessed."
        elif verdict == "fail":
            label = "Verification gate - failed"
            detail = (
                "The final draft failed verification. Failure can include truncation "
                "or invalid citations without sentence-level flags."
            )
        elif verdict == "neutral":
            label = "Verification - neutral"
            detail = "An abstention or generation fallback; this is not a citation-check pass."
        elif verdict == "clarification":
            label = "Verification - not run"
            detail = "Clarification was requested before answer generation."
        else:
            label = "Verification - outcome unavailable"
            detail = "No passing verification outcome was recorded."
        with st.expander(label, expanded=bool(flagged_sents)):
            st.caption(detail)
            for i, sent in enumerate(flagged_sents, 1):
                st.markdown(f"{i}. {sent}")

    lat = t.get("latency_per_node") or {}
    if lat:
        with st.expander("Latency breakdown (ms)", expanded=False):
            df_lat = pd.DataFrame(
                {"Node": list(lat.keys()), "ms": list(lat.values())}
            ).sort_values("ms", ascending=False)
            st.dataframe(df_lat, use_container_width=True, hide_index=True)

    signals = t.get("routing_signals") or {}
    if signals:
        with st.expander("Routing signals", expanded=False):
            sig_rows = [
                {"Signal": k, "Value": round(v, 4) if isinstance(v, float) else v}
                for k, v in signals.items()
            ]
            st.dataframe(pd.DataFrame(sig_rows), use_container_width=True, hide_index=True)

    chunks = t.get("retrieved_chunks") or []
    if chunks:
        with st.expander(f"Retrieved candidates ({len(chunks)} chunks)", expanded=False):
            st.caption(
                "Candidates in generation priority order. "
                "Inclusion labels show which chunks were supplied to answer generation."
            )
            for i, c in enumerate(chunks, 1):
                score = c.get("rerank_score", 0.0)
                st.markdown(
                    f"**[{i}] {c.get('doc_name', '?')}** "
                    f"· p.{c.get('page_no', '?')} "
                    f"· rerank: {score:.3f}"
                )
                included = c.get("sent_to_generation")
                if included is not None:
                    st.caption("Sent to generation" if included else "Not included in generation")
                section = c.get("section", "")
                if section and "|" in section:
                    try:
                        section = section.split("|")[1].strip()
                    except Exception:
                        pass
                if section:
                    st.caption(section)
                if c.get("text_preview"):
                    st.text(c["text_preview"][:300])
                st.divider()
