"""
polyhier configuration.

Loading order (each step overrides the previous):
  1. Defaults hardcoded here
  2. .env file in the working directory (if present — never required)
  3. Real environment variables

Required for live LLM classification — set ONE provider's vars:

  OpenRouter:
    POLYHIER_OPENROUTER_API_KEY   key from https://openrouter.ai/keys
    POLYHIER_OPENROUTER_MODEL     optional, default: nousresearch/hermes-3-llama-3.1-70b

  Ollama cloud:
    OLLAMA_API_KEY                key from https://ollama.com/settings/keys
    POLYHIER_OLLAMA_MODEL         required, e.g. llama3.2 — no default

Provider selection (auto-detect, in priority order):
  1. POLYHIER_LLM_PROVIDER env var  — explicit: "openrouter" | "ollama" | "mock"
  2. POLYHIER_OPENROUTER_API_KEY set → openrouter
  3. POLYHIER_OLLAMA_MODEL set       → ollama
  4. fallback                        → mock (no API calls, for testing)

Usage
-----
  from src.config import cfg
  from src.llm.factory import make_llm
  llm = make_llm()   # resolves automatically
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(".env"), override=False)
except ImportError:
    pass


@dataclass(frozen=True)
class Config:
    # ── Provider selection ─────────────────────────────────────────────────
    # Explicit override. Leave unset for auto-detection.
    llm_provider: str | None = field(
        default_factory=lambda: os.getenv("POLYHIER_LLM_PROVIDER")
    )

    # ── OpenRouter ─────────────────────────────────────────────────────────
    openrouter_api_key: str | None = field(
        default_factory=lambda: os.getenv("POLYHIER_OPENROUTER_API_KEY")
    )
    openrouter_model: str = field(
        default_factory=lambda: os.getenv(
            "POLYHIER_OPENROUTER_MODEL",
            "nousresearch/hermes-3-llama-3.1-70b",
        )
    )
    openrouter_base_url: str = field(
        default_factory=lambda: os.getenv(
            "POLYHIER_OPENROUTER_BASE_URL",
            "https://openrouter.ai/api/v1",
        )
    )
    openrouter_site_url: str = field(
        default_factory=lambda: os.getenv("POLYHIER_SITE_URL", "")
    )
    openrouter_site_name: str = field(
        default_factory=lambda: os.getenv("POLYHIER_SITE_NAME", "polyhier")
    )

    # ── Ollama cloud ───────────────────────────────────────────────────────
    # Cloud endpoint: https://ollama.com/v1  (OpenAI-compatible)
    # Local endpoint: http://localhost:11434/v1  (set POLYHIER_OLLAMA_BASE_URL)
    #
    # Key uses Ollama's own env var name (OLLAMA_API_KEY, no POLYHIER_ prefix)
    # so existing exports work without renaming. Cloud requires a key; local
    # Ollama ignores it (pass any string or omit).
    #
    # Model has NO default — availability depends on your account/local pulls.
    # Browse cloud models: https://ollama.com/search?c=cloud
    ollama_api_key: str | None = field(
        default_factory=lambda: os.getenv("OLLAMA_API_KEY")
    )
    ollama_model: str | None = field(
        default_factory=lambda: os.getenv("POLYHIER_OLLAMA_MODEL")
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv(
            "POLYHIER_OLLAMA_BASE_URL",
            "https://ollama.com/v1",
        )
    )

    # ── Graph store ────────────────────────────────────────────────────────
    store_path: str = field(
        default_factory=lambda: os.getenv("POLYHIER_STORE_PATH", "./polyhier_graph")
    )

    # ── Classification ─────────────────────────────────────────────────────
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
        return bool(self.openrouter_api_key)

    @property
    def has_ollama(self) -> bool:
        # Model is the hard requirement; key is optional for local.
        return bool(self.ollama_model)

    def assert_openrouter(self) -> None:
        if not self.openrouter_api_key:
            raise EnvironmentError(
                "POLYHIER_OPENROUTER_API_KEY is not set.\n"
                "  • Add it to your .env file:  POLYHIER_OPENROUTER_API_KEY=sk-or-...\n"
                "  • Or export it:              export POLYHIER_OPENROUTER_API_KEY=sk-or-...\n"
                "  • Get a key at:              https://openrouter.ai/keys"
            )

    def assert_ollama(self) -> None:
        if not self.ollama_model:
            raise EnvironmentError(
                "POLYHIER_OLLAMA_MODEL is not set.\n"
                "  • Add it to your .env file:  POLYHIER_OLLAMA_MODEL=llama3.2\n"
                "  • Or export it:              export POLYHIER_OLLAMA_MODEL=llama3.2\n"
                "  • Browse cloud models:       https://ollama.com/search?c=cloud\n"
                "  • For cloud also set:        OLLAMA_API_KEY=<your-key>\n"
                "  • Get a key at:              https://ollama.com/settings/keys"
            )

    def summary(self) -> str:
        """Human-readable config summary — keys are masked to first 8 chars."""
        def _mask(v: str | None) -> str:
            return f"{v[:8]}…" if v else "not set"

        return (
            f"polyhier config\n"
            f"  POLYHIER_LLM_PROVIDER        : {self.llm_provider or '(auto)'}\n"
            f"  --- OpenRouter ---\n"
            f"  POLYHIER_OPENROUTER_API_KEY  : {_mask(self.openrouter_api_key)}\n"
            f"  POLYHIER_OPENROUTER_MODEL    : {self.openrouter_model}\n"
            f"  POLYHIER_OPENROUTER_BASE_URL : {self.openrouter_base_url}\n"
            f"  --- Ollama ---\n"
            f"  OLLAMA_API_KEY               : {_mask(self.ollama_api_key)}\n"
            f"  POLYHIER_OLLAMA_MODEL        : {self.ollama_model or 'not set'}\n"
            f"  POLYHIER_OLLAMA_BASE_URL     : {self.ollama_base_url}\n"
            f"  --- Store / Proxy ---\n"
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
