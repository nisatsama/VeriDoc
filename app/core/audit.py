"""Structured security audit logging without secrets or document bodies."""

from __future__ import annotations

import logging
from typing import Any

audit_logger = logging.getLogger("veridoc.audit")


def emit_audit_event(
    action: str,
    *,
    outcome: str,
    enabled: bool = True,
    request_id: str | None = None,
    actor: str | None = None,
    resource_type: str | None = None,
    resource_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Emit a structured audit log record routed through the redacting formatter."""
    if not enabled:
        return
    payload: dict[str, Any] = {
        "audit_action": action,
        "audit_outcome": outcome,
    }
    if request_id:
        payload["request_id"] = request_id
    if actor:
        payload["actor"] = actor
    if resource_type:
        payload["resource_type"] = resource_type
    if resource_id:
        payload["resource_id"] = resource_id
    if details:
        payload["audit_details"] = details
    audit_logger.info("security_audit_event", extra=payload)
