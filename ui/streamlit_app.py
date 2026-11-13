"""Authenticate the browser session and dispatch chat or administrative views."""
import streamlit as st

st.set_option("client.toolbarMode", "viewer")

st.set_page_config(
    page_title="VeritasRAG",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.admin_mode import render_admin_mode  # noqa: E402
from ui.user_mode import render_user_mode    # noqa: E402
from ui.api_client import get_identity   # noqa: E402

_SESSION_KEYS = [
    "vr_session_id",
    "vr_conversation_id",
    "vr_messages",
    "vr_doc_scope",
    "vr_conversations",
    "vr_conv_loaded",
    "vr_conv_error",
    "vr_doc_list",
    "vr_new_scope",
    "vr_new_scope_select",
    "vr_query_mode_value",
    "vr_active_jobs",
    "vr_ui_error",
    "confirm_clear_cache",
    "confirm_del_doc",
    "confirm_rebuild_bm25",
    "admin_notification",
    "vr_job_history",
    "vr_role",
    "vr_mode",
    "vr_admin_view",
    "quality_selected_cid",
    "quality_trace_selector_cid",
    "admin_window",
    "del_doc_select",
    "login_token_input",
    "_connect_error",
    "_clear_login_input",
]


def _clear_session():
    """Discard tracked chat and administrative state when changing credentials."""
    for k in _SESSION_KEYS:
        st.session_state.pop(k, None)


def _logout():
    """Clear credential-related state before Streamlit renders widgets again."""
    _clear_session()
    st.session_state.vr_token = ""


def _connect(token: str) -> str:
    """Resolve a validated role, distinguishing credential and connectivity failures."""
    import requests
    try:
        role = get_identity(token).get("role")
        return role if role in {"admin", "user"} else "unreachable"
    except requests.exceptions.HTTPError as exc:
        if exc.response is not None and exc.response.status_code in {401, 403}:
            return "invalid_token"
        return "unreachable"
    except Exception:
        return "unreachable"


if "vr_token" not in st.session_state:
    st.session_state.vr_token = ""

if st.session_state.pop("_clear_login_input", False):
    st.session_state.pop("login_token_input", None)

with st.sidebar:
    st.markdown("**VeritasRAG**")

    if not st.session_state.vr_token:
        st.caption("HR Policy Assistant")
        st.divider()
        st.markdown("Enter your API token to get started.")
        entered = st.text_input(
            "API Token",
            type="password",
            placeholder="vr_…",
            key="login_token_input",
        )
        if st.button("Connect", type="primary", use_container_width=True, key="login_connect_btn"):
            if not entered.strip():
                st.session_state["_connect_error"] = "Token cannot be empty."
            else:
                role = _connect(entered.strip())
                if role == "unreachable":
                    st.session_state["_connect_error"] = (
                        "Cannot reach the API. Check the server is running."
                    )
                elif role == "invalid_token":
                    st.session_state["_connect_error"] = "Invalid token."
                else:
                    st.session_state.pop("_connect_error", None)
                    st.session_state.vr_token = entered.strip()
                    st.session_state.vr_role = role
                    st.session_state["_clear_login_input"] = True
                    st.rerun()
        err = st.session_state.pop("_connect_error", None)
        if err:
            st.error(err)
        st.stop()

    role = st.session_state.get("vr_role", "user")
    st.caption("Admin" if role == "admin" else "User")

    if role == "admin":
        mode = st.radio(
            "View",
            ["Chat", "Admin Dashboard"],
            key="vr_mode",
            label_visibility="collapsed",
        )
    else:
        mode = "Chat"

    st.divider()
    with st.expander("Account"):
        st.button(
            "Change token", key="global_change_token",
            use_container_width=True, on_click=_logout,
        )

if mode == "Chat":
    render_user_mode()
else:
    render_admin_mode()
