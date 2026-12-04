"""Main entry point for the VeriDoc Streamlit application."""

from __future__ import annotations

import logging

import streamlit as st

from frontend.api_client import VeriDocAPIClient
from frontend.config import get_frontend_settings
from frontend.exceptions import BackendAPIError, BackendConnectionError
from frontend.pages import get_api_client
from frontend.pages.chat import render_chat_page
from frontend.pages.dashboard import render_dashboard_page
from frontend.pages.documents import render_documents_page
from frontend.pages.evaluation import render_evaluation_page

logger = logging.getLogger(__name__)

NAV_OPTIONS = (
    "Dashboard",
    "Document Library",
    "Ask Documents",
    "Evaluation Dashboard",
)


def _render_sidebar_connectivity(client: VeriDocAPIClient) -> None:
    st.sidebar.caption(f"Backend: `{client.settings.backend_base_url}`")
    try:
        health = client.check_health()
        if health.status == "ok":
            st.sidebar.success("API Connected (DB & Redis OK)")
        else:
            st.sidebar.warning(
                f"API Degraded (DB: {health.checks.database}, Redis: {health.checks.redis})"
            )
    except (BackendConnectionError, BackendAPIError) as exc:
        st.sidebar.error(f"API Unavailable: {exc.message}")


def _render_page(selected_page: str, client: VeriDocAPIClient) -> None:
    if selected_page == "Dashboard":
        render_dashboard_page(client)
        return
    if selected_page == "Document Library":
        render_documents_page(client)
        return
    if selected_page == "Ask Documents":
        render_chat_page(client)
        return
    if selected_page == "Evaluation Dashboard":
        render_evaluation_page(client)
        return

    st.info(f"{selected_page} is not enabled in this build.")


def main() -> None:
    """Configure Streamlit app chrome, sidebar navigation, and active page view."""
    settings = get_frontend_settings()
    st.set_page_config(
        page_title=f"{settings.app_name} — Document Intelligence",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    client = get_api_client()

    with st.sidebar:
        st.title(f"📄 {settings.app_name}")
        st.caption("Citation-Enforced Document Intelligence")
        selected_page = st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            key="veridoc_nav_page",
        )
        st.divider()
        _render_sidebar_connectivity(client)

    _render_page(selected_page, client)


if __name__ == "__main__":
    main()
