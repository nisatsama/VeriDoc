"""Document processing status display and bounded polling helpers."""

from __future__ import annotations

import time
from collections.abc import Callable

import streamlit as st

from frontend.api_client import VeriDocAPIClient
from frontend.formatting import format_timestamp, get_status_label_and_tone
from frontend.models import (
    TERMINAL_DOCUMENT_STATUSES,
    DocumentStatus,
    DocumentStatusResponseModel,
)


def is_terminal_status(status: DocumentStatus | str) -> bool:
    """Return True only when backend status is COMPLETED or FAILED."""
    try:
        parsed = DocumentStatus(str(status).strip().upper())
    except ValueError:
        return False
    return parsed in TERMINAL_DOCUMENT_STATUSES


def poll_document_until_terminal(
    client: VeriDocAPIClient,
    document_id: str,
    *,
    poll_interval_seconds: float,
    max_checks: int,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_update: Callable[[DocumentStatusResponseModel, int], None] | None = None,
) -> tuple[DocumentStatusResponseModel, int]:
    """Poll document status with an explicit upper bound until COMPLETED or FAILED."""
    checks = 0
    latest = client.get_document_status(document_id)
    checks += 1
    if on_update is not None:
        on_update(latest, checks)

    while not is_terminal_status(latest.document_status) and checks < max_checks:
        sleep_fn(poll_interval_seconds)
        latest = client.get_document_status(document_id)
        checks += 1
        if on_update is not None:
            on_update(latest, checks)

    return latest, checks


def render_status_banner(status_detail: DocumentStatusResponseModel) -> None:
    """Render an honest status banner reflecting actual backend document/job state."""
    label, tone = get_status_label_and_tone(status_detail.document_status.value)
    summary = (
        f"Document Status: **{label}** (`{status_detail.document_status.value}`) · "
        f"Job Status: `{status_detail.job_status.value}` · "
        f"Attempts: {status_detail.attempts}"
    )

    if tone == "success":
        st.success(f"{summary} · Ready for Q&A.")
    elif tone == "warning":
        st.warning(f"{summary} · Background worker is processing this document.")
    elif tone == "error":
        detail = f" · Error: {status_detail.error_message}" if status_detail.error_message else ""
        st.error(f"{summary}{detail}")
    else:
        st.info(f"{summary} · Waiting in background queue.")

    st.caption(
        f"Job ID: `{status_detail.job_id}` · "
        f"Started: {format_timestamp(status_detail.started_at)} · "
        f"Completed: {format_timestamp(status_detail.completed_at)}"
    )
