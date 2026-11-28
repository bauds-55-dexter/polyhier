"""
LLM factory.

Returns the best available LLM based on current configuration.
Callers should use this rather than importing MockLLM or OpenRouterLLM
directly, so swapping providers requires only an env var change.

  from src.llm.factory import make_llm
  llm = make_llm()          # OpenRouterLLM if key present, MockLLM otherwise
  llm = make_llm("mock")    # always MockLLM
  llm = make_llm("openrouter")  # OpenRouterLLM — raises if key missing
"""

from __future__ import annotations

import logging
from typing import Any

from ..config import cfg

log = logging.getLogger(__name__)


def make_llm(provider: str | None = None) -> Any:
    """
    Return an LLM client for classification.

    Parameters
    ----------
    provider : "openrouter" | "mock" | None
               None → auto-detect: use OpenRouter if key is set, else Mock.

    Returns an object with:
        .classify(text: str, hierarchies: list[str]) -> dict[str, str]
    """
    resolved = provider or _auto_detect()

    if resolved == "openrouter":
        from .openrouter import OpenRouterLLM
        cfg.assert_openrouter()
        log.info("LLM provider: OpenRouter (model=%s)", cfg.openrouter_classify_model)
        return OpenRouterLLM()

    if resolved == "mock":
        from ..mock_llm.client import MockLLM
        log.info("LLM provider: MockLLM (no API key — set POLYHIER_OPENROUTER_API_KEY for live classification)")
        return MockLLM()

    raise ValueError(
        f"Unknown LLM provider {resolved!r}. "
        "Valid values: 'openrouter', 'mock'."
    )


def _auto_detect() -> str:
    if cfg.has_openrouter:
        return "openrouter"
    return "mock"
