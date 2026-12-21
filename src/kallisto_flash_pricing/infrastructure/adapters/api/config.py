"""Fail-closed runtime configuration for Project Kallisto HTTP Driving Adapter.

Enforces strict staging/production configuration guards using Pydantic v2
(no pydantic_settings dependency required).
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


class KallistoRuntimeConfig(BaseModel):
    """Strict runtime configuration refusing unsafe settings in staging/production."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    environment: Literal["local", "test", "staging", "production"] = "local"
    database_path: str = ":memory:"
    auth_required: bool = False
    approved_release_sha256: str = ""
    max_p99_latency_us: float = 1500.0

    @model_validator(mode="after")
    def _validate_protected_environment(self) -> KallistoRuntimeConfig:
        if self.environment in ("staging", "production"):
            if self.database_path == ":memory:":
                raise ValueError("Protected environments cannot run with ':memory:' DuckDB")
            if not self.auth_required:
                raise ValueError("Protected environments require auth_required=True")
            if len(self.approved_release_sha256) != 64:
                raise ValueError(
                    "Protected environments require a 64-char hex approved_release_sha256"
                )
        if self.max_p99_latency_us <= 0.0:
            raise ValueError("max_p99_latency_us must be positive")
        return self

    @classmethod
    def from_env(cls) -> KallistoRuntimeConfig:
        """Load configuration from KALLISTO_* environment variables."""
        env_name = os.getenv("KALLISTO_ENV", "local")
        return cls(
            environment=env_name,  # type: ignore[arg-type]
            database_path=os.getenv("KALLISTO_DB_PATH", ":memory:"),
            auth_required=os.getenv("KALLISTO_AUTH_REQUIRED", "false").lower() == "true",
            approved_release_sha256=os.getenv("KALLISTO_RELEASE_SHA256", ""),
            max_p99_latency_us=float(os.getenv("KALLISTO_MAX_P99_US", "1500.0")),
        )
