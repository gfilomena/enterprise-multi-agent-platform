"""Typed, validated configuration. Secrets come from the environment only."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EMAP_", env_file=".env", extra="ignore")

    # LLM
    # "demo" = free canned answers (default, so nothing is billed by accident); "anthropic" = real
    llm_provider: Literal["demo", "anthropic"] = "demo"
    llm_model: str = "claude-opus-5-5"
    llm_api_key: SecretStr | None = None

    llm_max_tokens: int = Field(default=16000, ge=256)
    llm_fallbacks: bool = True  # server-side refusal fallback
    search_max_uses: int = Field(default=5, ge=1, le=20)
    llm_max_attempts: int = Field(default=3, ge=1, le=10)
    llm_retry_base_delay_s: float = Field(default=0.5, ge=0)
    llm_retry_max_delay_s: float = Field(default=8.0, ge=0)

    # Persistence: "memory" or "sqlite:///path/to/file.db" (postgres planned)
    checkpoint_url: str = "memory"

    # Execution limits (hard guardrails enforced by the Supervisor)
    max_iterations: int = Field(default=3, ge=1, le=10)
    max_concurrency: int = Field(default=4, ge=1, le=32)
    task_timeout_s: float = Field(default=120.0, gt=0)
    token_budget: int = Field(default=200_000, gt=0)
