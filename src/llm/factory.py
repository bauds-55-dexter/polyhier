"""
LLM factory.

Provider selection (in priority order):
  1. POLYHIER_LLM_PROVIDER env var  — explicit: "openrouter" | "ollama" | "mock"
  2. POLYHIER_OPENROUTER_API_KEY set → openrouter
  3. POLYHIER_OLLAMA_MODEL set       → ollama  (key optional for local)
  4. fallback                        → mock

Usage
-----
  from src.llm.factory import make_llm

  llm = make_llm()               # auto-detect
  llm = make_llm("openrouter")   # force OpenRouter  — raises if key missing
  llm = make_llm("ollama")       # force Ollama      — raises if model missing
  llm = make_llm("mock")         # always MockLLM, no API calls
"""

from __future__ import annotations

import logging
from typing import Any

from ..config import cfg

log = logging.getLogger(__name__)

_VALID = {"openrouter", "ollama", "mock"}


def make_llm(provider: str | None = None) -> Any:
    """
    Return an LLM client for classification.

    All returned objects implement:
        .classify(text: str, hierarchies: list[str]) -> dict[str, str]
    """
    resolved = provider or _auto_detect()

    if resolved not in _VALID:
        raise ValueError(
            f"Unknown LLM provider {resolved!r}. "
            f"Valid values: {', '.join(sorted(_VALID))}.\n"
            "Set POLYHIER_LLM_PROVIDER or ensure the right API key / model is configured."
        )

    if resolved == "openrouter":
        from .openrouter import OpenRouterLLM
        cfg.assert_openrouter()
        log.info("LLM provider: OpenRouter (model=%s)", cfg.openrouter_model)
        return OpenRouterLLM()

    if resolved == "ollama":
        from .ollama import OllamaLLM
        cfg.assert_ollama()
        mode = "cloud" if cfg.ollama_api_key else "local"
        log.info("LLM provider: Ollama %s (model=%s, url=%s)", mode, cfg.ollama_model, cfg.ollama_base_url)
        return OllamaLLM()

    # mock
    from ..mock_llm.client import MockLLM
    log.info("LLM provider: MockLLM (no live API — set a provider key to use a real model)")
    return MockLLM()


def _auto_detect() -> str:
    # Explicit override wins
    if cfg.llm_provider:
        return cfg.llm_provider.lower().strip()
    # Key-based detection
    if cfg.has_openrouter:
        return "openrouter"
    if cfg.has_ollama:
        return "ollama"
    return "mock"
