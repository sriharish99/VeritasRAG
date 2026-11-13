"""
User chat interface for VeritasRAG.

The token is managed by streamlit_app.py and is always set when this module runs.
This module adds its own section to the global sidebar and renders the main chat area.
"""
import json
import time
import uuid
from typing import Optional

import requests as _requests
import streamlit as st

from ui.api_client import (
    create_conversation,
    get_conversation_messages,
    get_document_names,
    list_conversations,
    post_query,
)


def _init():
    defaults = {
        "vr_session_id": lambda: str(uuid.uuid4()),
        "vr_conversation_id": lambda: None,
        "vr_messages": lambda: [],
        "vr_doc_scope": lambda: "",
        "vr_conversations": lambda: [],
        "vr_conv_loaded": lambda: False,
        "vr_conv_error": lambda: None,
        "vr_doc_list": lambda: None,
        "vr_ui_error": lambda: None,
    }
    for key, factory in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = factory()


def _new_chat(token: str, doc_scope: str = "") -> bool:
    """Create the persisted scope before replacing the active chat in session state."""
    scope = doc_scope.strip() or None
    try:
        result = create_conversation(
            token,
            session_id=st.session_state.vr_session_id,
            doc_filter=scope,
        )
        st.session_state.vr_conversation_id = result["conversation_id"]
        st.session_state.vr_messages = []
        st.session_state.vr_doc_scope = scope or ""
        st.session_state.vr_ui_error = None
        _refresh_conv_list(token)
        return True
    except Exception as exc:
        st.session_state.vr_ui_error = f"Failed to start new chat: {exc}"
        return False


def _refresh_conv_list(token: str):
    try:
        st.session_state.vr_conversations = list_conversations(
            token,
            session_id=st.session_state.vr_session_id,
        )
        st.session_state.vr_conv_error = None
    except Exception as exc:
        st.session_state.vr_conv_error = f"Could not load conversation history: {exc}"


def _reload_active_conversation(token: str):
    conv_id = st.session_state.vr_conversation_id
    if not conv_id:
        return
    _load_conversation(
        token,
        {
            "conversation_id": conv_id,
            "doc_filter": st.session_state.vr_doc_scope or None,
        },
    )


def _load_conversation(token: str, conv: dict) -> bool:
    """Restore saved messages; request-only diagnostics are unavailable after reload."""
    try:
        raw_msgs = get_conversation_messages(token, conv["conversation_id"])
        messages = []
        for m in raw_msgs:
            if m["role"] == "user":
                messages.append({"role": "user", "content": m["content"]})
            else:
                citations = []
                if m.get("citations_json"):
                    try:
                        citations = json.loads(m["citations_json"])
                    except Exception:
                        pass
                messages.append({
                    "role": "assistant",
                    "content": m["content"],
                    "citations": citations,
                    "verify_verdict": m.get("verify_verdict"),
                    "model_used": m.get("model_used"),
                    "cache_hit": None,
                    "correlation_id": None,
                    "response_ms": None,
                })
        st.session_state.vr_conversation_id = conv["conversation_id"]
        st.session_state.vr_messages = messages
        st.session_state.vr_doc_scope = conv.get("doc_filter") or ""
        st.session_state.vr_ui_error = None
        return True
    except Exception as exc:
        st.session_state.vr_ui_error = f"Failed to load conversation: {exc}"
        return False


def _fetch_doc_list(token: str):
    if st.session_state.vr_doc_list is not None:
        return
    try:
        st.session_state.vr_doc_list = get_document_names(token)
    except Exception:
        st.session_state.vr_doc_list = "FAILED"


def _render_sidebar(token: str):
    with st.sidebar:
        st.markdown("**New Chat**")
        _fetch_doc_list(token)
        doc_list = st.session_state.vr_doc_list

        if isinstance(doc_list, list) and doc_list:
            st.selectbox(
                "Scope",
                options=["(all documents)"] + doc_list,
                key="vr_new_scope_select",
                help="Restricts the new conversation to this document.",
                label_visibility="collapsed",
            )
        elif doc_list == "FAILED":
            st.text_input(
                "Scope",
                placeholder="e.g. Leave Policy 2025",
                key="vr_new_scope",
                help="Must match the exact document name as it was ingested.",
                label_visibility="collapsed",
            )
            if st.button("Reload scope list", key="vr_retry_doc_list"):
                st.session_state.vr_doc_list = None
                st.rerun()
        else:
            st.text_input(
                "Scope",
                placeholder="e.g. Leave Policy 2025",
                key="vr_new_scope",
                help="Must match the exact document name as it was ingested.",
                label_visibility="collapsed",
            )

        if st.button("New Chat", type="primary", use_container_width=True, key="vr_new_chat_btn"):
            if isinstance(doc_list, list) and doc_list:
                scope_choice = st.session_state.get("vr_new_scope_select", "(all documents)")
                new_scope = "" if scope_choice == "(all documents)" else scope_choice
            else:
                new_scope = st.session_state.get("vr_new_scope", "")
            success = _new_chat(token, new_scope)
            if success:
                st.rerun()

        st.divider()
        st.markdown("**Recent Chats**")

        if not st.session_state.vr_conv_loaded:
            _refresh_conv_list(token)
            st.session_state.vr_conv_loaded = True

        if st.session_state.vr_conv_error:
            st.warning(st.session_state.vr_conv_error, icon="⚠️")

        convs = st.session_state.vr_conversations
        if convs:
            for conv in convs:
                ts = conv.get("updated_at") or conv.get("created_at") or ""
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    label = dt.strftime("%b %d %H:%M")
                except Exception:
                    label = ts[:16].replace("T", " ")
                scope = conv.get("doc_filter") or ""
                if scope:
                    label += f"  ·  {scope[:18]}"
                is_active = conv["conversation_id"] == st.session_state.vr_conversation_id
                if is_active:
                    st.markdown(f"→ **{label}**")
                else:
                    if st.button(label, key=f"conv_{conv['conversation_id']}", use_container_width=True):
                        success = _load_conversation(token, conv)
                        if success:
                            st.rerun()
        elif not st.session_state.vr_conv_error:
            st.caption("No previous chats.")

        if st.button("Refresh", key="vr_refresh_convs", use_container_width=True):
            st.session_state.vr_doc_list = None
            _refresh_conv_list(token)
            _reload_active_conversation(token)
            st.rerun()


def _render_settings():
    """Select execution mode per question without changing the conversation scope."""
    with st.expander("Settings", expanded=False):
        st.markdown("**Query mode**")
        st.caption("Applies to the next question.")
        st.radio(
            "Mode",
            options=["standard", "agent"],
            key="vr_query_mode_value",
            help=(
                "Standard: single retrieval pass.\n\n"
                "Agent: multi-search evidence gathering for complex queries."
            ),
            label_visibility="collapsed",
        )


def _citation_badge(verdict: Optional[str], cache_hit: Optional[bool]) -> str:
    if cache_hit:
        return "Cached"
    if verdict == "pass":
        return "Citation check passed"
    if verdict == "neutral":
        return "Abstained"
    if verdict == "fail":
        return "Citation check failed"
    if verdict == "clarification":
        return ""
    if verdict == "error":
        return "Unknown outcome"
    return ""


def _model_label(model_used: Optional[str]) -> str:
    if not model_used:
        return ""
    if ":" in model_used:
        return "Local"
    if "groq" in model_used.lower():
        return "Cloud (Groq)"
    return f"Cloud ({model_used})"


def _render_message(msg: dict):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
        return

    if msg.get("verify_verdict") == "clarification":
        with st.chat_message("assistant"):
            st.info(f"**Clarification needed:** {msg['content']}", icon="❓")
            if st.session_state.get("vr_role", "user") == "admin":
                correlation_id = msg.get("correlation_id")
                if correlation_id:
                    with st.expander("Diagnostics", expanded=False):
                        st.caption("Request ID - look up in Admin > Request Inspector")
                        st.code(correlation_id, language=None)
        return

    with st.chat_message("assistant"):
        st.markdown(msg["content"])

        is_admin = st.session_state.get("vr_role", "user") == "admin"
        parts = []
        if is_admin:
            model_lbl = _model_label(msg.get("model_used"))
            if model_lbl:
                parts.append(model_lbl)
        badge = _citation_badge(msg.get("verify_verdict"), msg.get("cache_hit"))
        if badge:
            parts.append(badge)
        if is_admin and msg.get("response_ms") is not None:
            parts.append(f"{msg['response_ms']:.0f} ms")
        if parts:
            st.caption("  ·  ".join(parts))

        if msg.get("is_error"):
            return

        citations = msg.get("citations") or []
        if citations:
            with st.expander(f"Sources ({len(citations)})", expanded=False):
                for c in citations:
                    idx = c.get("index", "?")
                    doc_name = c.get("doc_name", "Unknown")
                    page = c.get("page_no", "?")
                    section = c.get("section", "") or c.get("contextual_header", "")
                    if section and "|" in section:
                        try:
                            section = section.split("|")[1].strip()
                        except Exception:
                            pass
                    excerpt = c.get("excerpt", "") or c.get("text", "")
                    st.markdown(f"**[{idx}] {doc_name}** · p.{page}")
                    if section:
                        st.caption(section)
                    if excerpt:
                        st.code(str(excerpt)[:300], language=None)
                    st.divider()

        if is_admin:
            correlation_id = msg.get("correlation_id")
            if correlation_id:
                with st.expander("Diagnostics", expanded=False):
                    st.caption("Request ID - look up in Admin > Request Inspector")
                    st.code(correlation_id, language=None)


def render_user_mode():
    _init()
    token = st.session_state.vr_token

    _render_sidebar(token)

    ui_err = st.session_state.vr_ui_error
    if ui_err:
        st.error(ui_err)
        st.session_state.vr_ui_error = None

    if st.session_state.vr_conversation_id is None:
        success = _new_chat(token, "")
        if not success or st.session_state.vr_conversation_id is None:
            st.error("Could not create a conversation. Check your token and that the API is running.")
            return

    st.markdown("## HR Policy Assistant")

    _render_settings()

    scope = st.session_state.vr_doc_scope
    if scope:
        st.caption(f"Scoped to: **{scope}** - answers only use this document")
    else:
        st.caption("Searching across all ingested HR documents")

    for msg in st.session_state.vr_messages:
        _render_message(msg)

    prompt = st.chat_input("Ask an HR policy question…")
    if prompt:
        user_msg = {"role": "user", "content": prompt}
        st.session_state.vr_messages.append(user_msg)
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.spinner("Searching HR policies…"):
            t0 = time.time()
            try:
                result = post_query(
                    token=token,
                    query=prompt,
                    conversation_id=st.session_state.vr_conversation_id,
                    session_id=st.session_state.vr_session_id,
                    mode=st.session_state.get("vr_query_mode_value", "standard"),
                )
                elapsed_ms = (time.time() - t0) * 1000

                st.session_state.vr_messages.append({
                    "role": "assistant",
                    "content": result.get("answer", "(no answer returned)"),
                    "citations": result.get("citations", []),
                    "verify_verdict": result.get("verify_verdict", ""),
                    "model_used": result.get("model_used", ""),
                    "cache_hit": bool(result.get("cache_hit", False)),
                    "correlation_id": result.get("correlation_id", ""),
                    "response_ms": elapsed_ms,
                })

                _refresh_conv_list(token)

            except _requests.exceptions.Timeout:
                st.session_state.vr_messages.append({
                    "role": "assistant",
                    "content": (
                        "**Request outcome unknown.** "
                        "The connection timed out before a response arrived. "
                        "The backend may still be processing - **do not re-submit** until "
                        "you have checked. Use **Refresh** in the sidebar to reload "
                        "conversation history and check whether an answer was saved."
                    ),
                    "citations": [],
                    "verify_verdict": "error",
                    "model_used": None,
                    "cache_hit": None,
                    "correlation_id": None,
                    "response_ms": None,
                    "is_error": True,
                })

            except Exception as exc:
                st.session_state.vr_messages.append({
                    "role": "assistant",
                    "content": f"**Query failed:** {exc}",
                    "citations": [],
                    "verify_verdict": "error",
                    "model_used": None,
                    "cache_hit": None,
                    "correlation_id": None,
                    "response_ms": None,
                    "is_error": True,
                })

        st.rerun()
