"""Page modules and shared client/error helpers for the VeriDoc frontend."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import VeriDocAPIClient
from frontend.config import get_frontend_settings
from frontend.exceptions import BackendAPIError, BackendConnectionError


def get_api_client() -> VeriDocAPIClient:
    """Return a cached or session-bound VeriDocAPIClient."""
    client = st.session_state.get("api_client")
    if isinstance(client, VeriDocAPIClient):
        return client
    return VeriDocAPIClient(settings=get_frontend_settings())


def render_backend_error(exc: Exception, *, context: str = "Backend request failed") -> None:
    """Display safe, user-friendly backend error messages without sensitive internals."""
    if isinstance(exc, BackendConnectionError):
        st.error(f"{context}: {exc.message}")
    elif isinstance(exc, BackendAPIError):
        st.error(f"{context} ({exc.code}, HTTP {exc.status_code}): {exc.message}")
    else:
        st.error(f"{context}: Unexpected error ({type(exc).__name__}).")
