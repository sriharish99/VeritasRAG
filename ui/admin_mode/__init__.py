"""Dispatch administrative views using the authenticated browser session."""
import streamlit as st

from ui.admin_mode.panel_operational import render_overview, render_documents
from ui.admin_mode.panel_quality import render_request_inspector


def render_admin_mode():
    token = st.session_state.get("vr_token", "")

    with st.sidebar:
        view = st.radio(
            "Admin view",
            ["Overview", "Documents", "Request Inspector"],
            key="vr_admin_view",
            label_visibility="collapsed",
        )
        st.divider()
        window = st.selectbox(
            "Time window",
            ["Last 7 days", "Last 30 days", "Last 90 days"],
            index=0,
            key="admin_window",
        )

    days_map = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90}
    days = days_map.get(window, 7)

    st.markdown("## Admin Dashboard")

    if view == "Overview":
        render_overview(token, days)
    elif view == "Documents":
        render_documents(token)
    else:
        render_request_inspector(token, days)
