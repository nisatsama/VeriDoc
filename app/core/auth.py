"""Configurable API-key authentication with constant-time digest matching and tenant namespaces."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass

from app.core.config import Settings
from app.core.exceptions import UnauthorizedError

_NAMESPACE_SAFE_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@dataclass(frozen=True, slots=True)
class AuthenticatedPrincipal:
    """Resolved caller identity and isolation namespace."""

    principal_id: str
    namespace: str
    auth_method: str

    @property
    def owner_id(self) -> str | None:
        """Database owner_id filter; None preserves shared global workspace when auth is off."""
        if self.auth_method == "disabled":
            return None
        return self.namespace


ANONYMOUS_PRINCIPAL = AuthenticatedPrincipal(
    principal_id="anonymous",
    namespace="global",
    auth_method="disabled",
)


def _sha256_hex(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sanitize_namespace(raw: str, *, fallback_digest: str) -> str:
    cleaned = raw.strip()
    if cleaned and _NAMESPACE_SAFE_RE.match(cleaned):
        return cleaned
    return f"key_{fallback_digest[:12]}"


def parse_api_key_registry(raw_config: str | None) -> list[tuple[str, str]]:
    """Parse AUTH_API_KEYS (JSON dict/list or comma-separated `[namespace:]key`) into (ns, sha256)."""
    if not raw_config:
        return []
    stripped = raw_config.strip()
    if not stripped:
        return []

    pairs: list[tuple[str, str]] = []
    if stripped.startswith("{"):
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError("AUTH_API_KEYS JSON object must map namespace -> api_key")
        for ns, key in parsed.items():
            key_str = str(key).strip()
            if not key_str:
                continue
            digest = _sha256_hex(key_str)
            pairs.append((_sanitize_namespace(str(ns), fallback_digest=digest), digest))
        return pairs

    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list):
            raise ValueError("AUTH_API_KEYS JSON list must contain key strings")
        entries = [str(item) for item in parsed]
    else:
        entries = [item for item in stripped.split(",")]

    for entry in entries:
        cleaned = entry.strip()
        if not cleaned:
            continue
        if ":" in cleaned:
            ns_part, key_part = cleaned.split(":", 1)
            key_str = key_part.strip()
            if not key_str:
                continue
            digest = _sha256_hex(key_str)
            pairs.append((_sanitize_namespace(ns_part, fallback_digest=digest), digest))
        else:
            digest = _sha256_hex(cleaned)
            pairs.append((f"key_{digest[:12]}", digest))
    return pairs


def extract_api_key(
    *,
    x_api_key: str | None,
    authorization: str | None,
) -> str | None:
    """Extract caller token from X-API-Key or Authorization: Bearer <token> header."""
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    return None


def authenticate_request(
    settings: Settings,
    *,
    x_api_key: str | None,
    authorization: str | None,
) -> AuthenticatedPrincipal:
    """Authenticate an inbound request against configured API keys using constant-time compare."""
    if not settings.auth_enabled:
        return ANONYMOUS_PRINCIPAL

    raw_keys = (
        settings.auth_api_keys.get_secret_value() if settings.auth_api_keys is not None else None
    )
    try:
        registry = parse_api_key_registry(raw_keys)
    except (ValueError, json.JSONDecodeError) as exc:
        raise UnauthorizedError("Server authentication configuration is invalid.") from exc

    if not registry:
        raise UnauthorizedError("Authentication is enabled, but no API keys are configured.")

    candidate = extract_api_key(x_api_key=x_api_key, authorization=authorization)
    if not candidate:
        raise UnauthorizedError("Missing API key. Supply X-API-Key or Authorization: Bearer.")

    candidate_digest = _sha256_hex(candidate)
    matched_namespace: str | None = None
    # Iterate all entries to avoid early-exit timing variation.
    for namespace, expected_digest in registry:
        if hmac.compare_digest(candidate_digest, expected_digest):
            matched_namespace = namespace

    if matched_namespace is None:
        raise UnauthorizedError("Invalid API key.")

    return AuthenticatedPrincipal(
        principal_id=matched_namespace,
        namespace=matched_namespace,
        auth_method="api_key",
    )
