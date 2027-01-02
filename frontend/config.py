"""Configuration management for the VeriDoc Streamlit frontend."""

from functools import lru_cache
from typing import Annotated

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class FrontendSettings(BaseSettings):
    """Environment-driven settings for the decoupled Streamlit client."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = Field(default="VeriDoc", min_length=1, max_length=100)
    backend_base_url: str = Field(
        default="https://veridoc-api-x8ak.onrender.com",
        min_length=1,
    )
    api_v1_prefix: str = Field(default="/api/v1", min_length=1)
    veridoc_api_key: SecretStr | None = Field(default=None)
    request_timeout_seconds: Annotated[float, Field(gt=0.0, le=300.0)] = 60.0
    upload_timeout_seconds: Annotated[float, Field(gt=0.0, le=300.0)] = 90.0
    max_upload_size_mb: Annotated[int, Field(ge=1, le=200)] = 20
    status_poll_interval_seconds: Annotated[float, Field(ge=1.0, le=60.0)] = 2.0
    status_poll_max_checks: Annotated[int, Field(ge=1, le=300)] = 45
    default_top_k: Annotated[int, Field(ge=1, le=20)] = 5

    @field_validator("backend_base_url")
    @classmethod
    def normalize_backend_base_url(cls, value: str) -> str:
        """Strip whitespace and trailing slash and validate HTTP(S) scheme."""
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("backend_base_url must start with http:// or https://")
        return cleaned

    @field_validator("api_v1_prefix")
    @classmethod
    def normalize_api_prefix(cls, value: str) -> str:
        """Ensure API prefix begins with '/' and has no trailing '/'."""
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            raise ValueError("api_v1_prefix must start with '/'")
        if len(cleaned) > 1 and cleaned.endswith("/"):
            cleaned = cleaned.rstrip("/")
        return cleaned

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload payload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def api_base_url(self) -> str:
        """Resolved base URL including the versioned API prefix."""
        return f"{self.backend_base_url}{self.api_v1_prefix}"


@lru_cache(maxsize=1)
def get_frontend_settings() -> FrontendSettings:
    """Return cached frontend settings from env vars, falling back to Streamlit st.secrets."""
    import os

    overrides: dict[str, str] = {}
    try:
        import streamlit as st

        secrets_obj = getattr(st, "secrets", None)
        if secrets_obj is not None:
            for field_name in FrontendSettings.model_fields:
                env_key = field_name.upper()
                if env_key in os.environ:
                    continue
                if env_key in secrets_obj:
                    overrides[field_name] = str(secrets_obj[env_key])
    except Exception:
        # Local CLI/unit-test environments may not have a Streamlit secrets.toml.
        pass

    return FrontendSettings(**overrides)  # type: ignore[arg-type]
