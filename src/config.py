"""
polyhier configuration.

Loading order (each step overrides the previous):
  1. Defaults hardcoded here
  2. .env file in the working directory (if present — never required)
  3. Real environment variables

This means a .env file works for local development while CI/production
sets variables directly in the environment. No config file format to
maintain, no parser to break.

Required for live LLM classification
--------------------------------------
  POLYHIER_OPENROUTER_API_KEY   Your OpenRouter API key.
                                 Get one at https://openrouter.ai/keys

All other variables are optional and fall back to their defaults.

Usage
-----
  from src.config import cfg

  if cfg.openrouter_api_key:
      from src.llm.openrouter import OpenRouterLLM
      llm = OpenRouterLLM()
  else:
      from src.mock_llm.client import MockLLM
      llm = MockLLM()
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Load .env if present — silently a no-op if the file doesn't exist
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(".env"), override=False)
except ImportError:
    pass   # dotenv is optional; if not installed, only real env vars apply


@dataclass(frozen=True)
class Config:
    # ── OpenRouter ─────────────────────────────────────────────────────────
    # Required to use live classification via OpenRouter.
    # Set POLYHIER_OPENROUTER_API_KEY in your environment or .env file.
    openrouter_api_key: str | None = field(
        default_factory=lambda: os.getenv("POLYHIER_OPENROUTER_API_KEY")
    )

    # Model used for poly-hierarchical classification calls.
    # Any model available on OpenRouter works; defaults to a capable,
    # cost-effective open-weight model.
    openrouter_classify_model: str = field(
        default_factory=lambda: os.getenv(
            "POLYHIER_CLASSIFY_MODEL",
            "nousresearch/hermes-3-llama-3.1-70b",
        )
    )

    # OpenRouter base URL — override only if you're self-hosting a compatible proxy.
    openrouter_base_url: str = field(
        default_factory=lambda: os.getenv(
            "POLYHIER_OPENROUTER_BASE_URL",
            "https://openrouter.ai/api/v1",
        )
    )

    # Optional: shown in OpenRouter dashboard under your key's usage.
    openrouter_site_url: str = field(
        default_factory=lambda: os.getenv("POLYHIER_SITE_URL", "")
    )
    openrouter_site_name: str = field(
        default_factory=lambda: os.getenv("POLYHIER_SITE_NAME", "polyhier")
    )

    # ── Graph store ────────────────────────────────────────────────────────
    # Path to the relate directory store.  A directory (not a .rl file) is
    # required so read-only connections can run beside the writer.
    store_path: str = field(
        default_factory=lambda: os.getenv("POLYHIER_STORE_PATH", "./polyhier_graph")
    )

    # ── Classification ─────────────────────────────────────────────────────
    # Maximum number of context entries returned per retrieval call.
    retrieval_limit: int = field(
        default_factory=lambda: int(os.getenv("POLYHIER_RETRIEVAL_LIMIT", "10"))
    )

    # ── Proxy servers ──────────────────────────────────────────────────────
    hermes_upstream_url: str | None = field(
        default_factory=lambda: os.getenv("POLYHIER_HERMES_UPSTREAM_URL")
    )
    pi_upstream_url: str | None = field(
        default_factory=lambda: os.getenv("POLYHIER_PI_UPSTREAM_URL")
    )

    proxy_host: str = field(
        default_factory=lambda: os.getenv("POLYHIER_PROXY_HOST", "0.0.0.0")
    )
    proxy_port: int = field(
        default_factory=lambda: int(os.getenv("POLYHIER_PROXY_PORT", "9000"))
    )

    # ── Misc ───────────────────────────────────────────────────────────────
    log_level: str = field(
        default_factory=lambda: os.getenv("POLYHIER_LOG_LEVEL", "INFO")
    )

    # ── Derived helpers ────────────────────────────────────────────────────

    @property
    def has_openrouter(self) -> bool:
        """True when an OpenRouter API key is configured."""
        return bool(self.openrouter_api_key)

    def assert_openrouter(self) -> None:
        """Raise a clear error if the key is missing."""
        if not self.has_openrouter:
            raise EnvironmentError(
                "POLYHIER_OPENROUTER_API_KEY is not set.\n"
                "  • Add it to your .env file:  POLYHIER_OPENROUTER_API_KEY=sk-or-...\n"
                "  • Or export it:              export POLYHIER_OPENROUTER_API_KEY=sk-or-...\n"
                "  • Get a key at:              https://openrouter.ai/keys"
            )

    def summary(self) -> str:
        """Human-readable config summary (safe to log — key is masked)."""
        key_display = (
            f"{self.openrouter_api_key[:8]}…" if self.openrouter_api_key else "not set"
        )
        return (
            f"polyhier config\n"
            f"  POLYHIER_OPENROUTER_API_KEY  : {key_display}\n"
            f"  POLYHIER_CLASSIFY_MODEL      : {self.openrouter_classify_model}\n"
            f"  POLYHIER_OPENROUTER_BASE_URL : {self.openrouter_base_url}\n"
            f"  POLYHIER_STORE_PATH          : {self.store_path}\n"
            f"  POLYHIER_RETRIEVAL_LIMIT     : {self.retrieval_limit}\n"
            f"  POLYHIER_HERMES_UPSTREAM_URL : {self.hermes_upstream_url or '(mock)'}\n"
            f"  POLYHIER_PI_UPSTREAM_URL     : {self.pi_upstream_url or '(mock)'}\n"
            f"  POLYHIER_PROXY_HOST          : {self.proxy_host}\n"
            f"  POLYHIER_PROXY_PORT          : {self.proxy_port}\n"
            f"  POLYHIER_LOG_LEVEL           : {self.log_level}\n"
        )


# Module-level singleton — import this everywhere.
cfg = Config()
