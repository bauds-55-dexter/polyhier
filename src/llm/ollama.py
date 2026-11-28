"""
Ollama cloud LLM client for poly-hierarchical classification.

Ollama cloud exposes an OpenAI-compatible API at https://ollama.com/v1.
A local Ollama server is NOT required — this is direct cloud access.

Docs: https://docs.ollama.com/cloud/api
OpenAI-compat ref: https://docs.ollama.com/api/openai-compatibility

Required env vars
-----------------
  OLLAMA_API_KEY          Your Ollama API key.
                           Create one at https://ollama.com/settings/keys.
                           Ollama's own convention — no POLYHIER_ prefix.

  POLYHIER_OLLAMA_MODEL   Model to use for classification, e.g. llama3.2,
                           gemma4:31b, mistral. No default — availability
                           depends on your account. Browse cloud models at
                           https://ollama.com/search?c=cloud

Optional env vars
-----------------
  POLYHIER_OLLAMA_BASE_URL  Default: https://ollama.com/v1
                             Override to http://localhost:11434/v1 for local.

Wire format (OpenAI-compatible /v1/chat/completions)
----------------------------------------------------
Request:
  POST https://ollama.com/v1/chat/completions
  Authorization: Bearer <OLLAMA_API_KEY>
  Content-Type: application/json

  {
    "model": "llama3.2",
    "messages": [
      {"role": "system", "content": "<classification prompt>"},
      {"role": "user",   "content": "Classify this text:\\n\\n<text>"}
    ],
    "response_format": {"type": "json_object"},
    "temperature": 0
  }

Response:
  {
    "id": "chatcmpl-...",
    "model": "llama3.2",
    "choices": [{
      "message": {
        "role": "assistant",
        "content": "{\\"genre\\": \\"genre_scifi\\", \\"era\\": \\"era_2010s\\"}"
      },
      "finish_reason": "stop"
    }],
    "usage": {"prompt_tokens": 180, "completion_tokens": 18, "total_tokens": 198}
  }
"""

from __future__ import annotations

import json
import logging

import httpx

from ..config import cfg

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a poly-hierarchical content classifier.

Classify the given text under every applicable hierarchy. \
Return valid JSON only — no prose, no markdown fences, no explanation.

Each key is a hierarchy name. Each value is the single best-matching node ID.
Omit any hierarchy you cannot determine with confidence.

Example output:
{"genre": "genre_scifi", "era": "era_2010s", "theme": "theme_identity"}
"""


class OllamaLLM:
    """
    Live LLM classifier backed by Ollama cloud.

    Implements the same .classify() interface as MockLLM and OpenRouterLLM —
    drop-in replacement inside PolyHierClassifier.

    Parameters
    ----------
    model    : Model name override. Normally set via POLYHIER_OLLAMA_MODEL.
    api_key  : Key override. Normally set via OLLAMA_API_KEY.
    base_url : URL override. Normally set via POLYHIER_OLLAMA_BASE_URL.
    timeout  : HTTP timeout in seconds.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
    ):
        cfg.assert_ollama()

        self._model    = model    or cfg.ollama_model
        self._base_url = (base_url or cfg.ollama_base_url).rstrip("/")
        self._timeout  = timeout

        resolved_key = api_key or cfg.ollama_api_key
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"

        self._client = httpx.Client(
            base_url=self._base_url,
            headers=headers,
            timeout=self._timeout,
        )

    def classify(self, text: str, hierarchies: list[str]) -> dict[str, str]:
        """Classify text into poly-hierarchical tags via Ollama cloud."""
        payload = {
            "model":   self._model,
            "messages": [
                {"role": "system", "content": self._build_system_prompt(hierarchies)},
                {"role": "user",   "content": f"Classify this text:\n\n{text}"},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }

        log.debug("Ollama classify: model=%s text=%r", self._model, text[:60])

        try:
            resp = self._client.post("/chat/completions", json=payload)
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Ollama API error {e.response.status_code}: {e.response.text}"
            ) from e

        raw = resp.json()
        content = raw["choices"][0]["message"]["content"]

        try:
            tags: dict[str, str] = json.loads(content)
        except json.JSONDecodeError as e:
            log.warning("Ollama returned non-JSON: %r", content)
            raise RuntimeError(
                f"Ollama returned non-JSON content: {content!r}"
            ) from e

        return {h: v for h, v in tags.items() if h in hierarchies}

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaLLM":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    @staticmethod
    def _build_system_prompt(hierarchies: list[str]) -> str:
        return f"{_SYSTEM_PROMPT}\nHierarchies to classify under: {', '.join(hierarchies)}"
