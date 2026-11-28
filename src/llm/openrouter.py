"""
OpenRouter LLM client for poly-hierarchical classification.

OpenRouter exposes an OpenAI-compatible /v1/chat/completions endpoint that
routes to hundreds of models. We use it for the classification call only —
the same `.classify(text, hierarchies)` interface that MockLLM implements,
so it drops straight into PolyHierClassifier with no other changes.

Required env var
----------------
  POLYHIER_OPENROUTER_API_KEY   sk-or-v1-...

Optional env vars
-----------------
  POLYHIER_CLASSIFY_MODEL       Default: nousresearch/hermes-3-llama-3.1-70b
  POLYHIER_OPENROUTER_BASE_URL  Default: https://openrouter.ai/api/v1
  POLYHIER_SITE_URL             Shown in your OpenRouter dashboard
  POLYHIER_SITE_NAME            Shown in your OpenRouter dashboard

Wire format (OpenRouter /v1/chat/completions)
--------------------------------------------
Request:
  POST https://openrouter.ai/api/v1/chat/completions
  Authorization: Bearer sk-or-v1-...
  HTTP-Referer: <POLYHIER_SITE_URL>
  X-Title: <POLYHIER_SITE_NAME>
  Content-Type: application/json

  {
    "model": "nousresearch/hermes-3-llama-3.1-70b",
    "messages": [
      {"role": "system", "content": "<classification prompt>"},
      {"role": "user",   "content": "Classify this text:\n\n<text>"}
    ],
    "response_format": {"type": "json_object"},
    "temperature": 0
  }

Response:
  {
    "id": "gen-...",
    "model": "nousresearch/hermes-3-llama-3.1-70b",
    "choices": [{
      "message": {
        "role": "assistant",
        "content": "{\"genre\": \"genre_scifi\", \"era\": \"era_2010s\", \"theme\": \"theme_identity\"}"
      },
      "finish_reason": "stop"
    }],
    "usage": {"prompt_tokens": 180, "completion_tokens": 24, "total_tokens": 204}
  }
"""

from __future__ import annotations

import json
import logging

import httpx

from ..config import cfg

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Classification system prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a poly-hierarchical content classifier.

Classify the given text under every applicable hierarchy. Return valid JSON only — no prose, no markdown, no code fences.

Each key is a hierarchy name. Each value is the single best-matching node ID from that hierarchy.
Omit any hierarchy you cannot determine with confidence.

Example output:
{"genre": "genre_scifi", "era": "era_2010s", "theme": "theme_identity"}
"""


# ---------------------------------------------------------------------------
# OpenRouterLLM
# ---------------------------------------------------------------------------

class OpenRouterLLM:
    """
    Live LLM classifier backed by OpenRouter.

    Implements the same interface as MockLLM so it's a drop-in replacement
    inside PolyHierClassifier.

    Parameters
    ----------
    model    : OpenRouter model string. Overrides POLYHIER_CLASSIFY_MODEL.
    api_key  : Override for POLYHIER_OPENROUTER_API_KEY. Normally leave None
               and set the env var instead.
    timeout  : HTTP timeout in seconds.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
    ):
        self._api_key  = api_key or cfg.openrouter_api_key
        self._model    = model   or cfg.openrouter_classify_model
        self._base_url = cfg.openrouter_base_url.rstrip("/")
        self._timeout  = timeout
        self._headers  = {
            "Authorization":  f"Bearer {self._api_key}",
            "Content-Type":   "application/json",
            **({"HTTP-Referer": cfg.openrouter_site_url} if cfg.openrouter_site_url else {}),
            **({"X-Title":      cfg.openrouter_site_name} if cfg.openrouter_site_name else {}),
        }
        # Reuse a single httpx client across calls
        self._client = httpx.Client(
            base_url=self._base_url,
            headers=self._headers,
            timeout=self._timeout,
        )

    # ------------------------------------------------------------------
    # Public interface (matches MockLLM)
    # ------------------------------------------------------------------

    def classify(self, text: str, hierarchies: list[str]) -> dict[str, str]:
        """
        Classify text into poly-hierarchical tags via OpenRouter.

        Returns dict of hierarchy → node_id. Missing hierarchies are omitted
        rather than guessed.
        """
        cfg.assert_openrouter()

        payload = {
            "model":    self._model,
            "messages": [
                {"role": "system", "content": self._build_system_prompt(hierarchies)},
                {"role": "user",   "content": f"Classify this text:\n\n{text}"},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }

        log.debug("OpenRouter classify: model=%s text=%r", self._model, text[:60])

        try:
            resp = self._client.post("/chat/completions", json=payload)
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"OpenRouter API error {e.response.status_code}: {e.response.text}"
            ) from e

        raw = resp.json()
        content = raw["choices"][0]["message"]["content"]

        try:
            tags: dict[str, str] = json.loads(content)
        except json.JSONDecodeError as e:
            log.warning("OpenRouter returned non-JSON: %r", content)
            raise RuntimeError(f"OpenRouter returned non-JSON content: {content!r}") from e

        # Filter to only requested hierarchies
        return {h: v for h, v in tags.items() if h in hierarchies}

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OpenRouterLLM":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_system_prompt(hierarchies: list[str]) -> str:
        """Inject the requested hierarchy names into the classification prompt."""
        hier_line = ", ".join(hierarchies)
        return f"{_SYSTEM_PROMPT}\nHierarchies to classify under: {hier_line}"
