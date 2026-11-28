"""
Hermes API Proxy

Sits between any agent/client and the Hermes LLM endpoint.
The agent sends a standard /v1/chat/completions request; the proxy:

  1. Intercepts the request
  2. Extracts the last user message
  3. Runs polyhier classify + retrieve
  4. Injects retrieved context into the system prompt
  5. Forwards the augmented request to the real (or mock) Hermes backend
  6. Stores the assistant response back into the graph
  7. Returns the response to the caller unchanged

No agent code changes required — just point BASE_URL at the proxy.

Wire format
-----------
Incoming (from any agent):
  POST /v1/chat/completions
  {"model": "hermes-3-70b", "messages": [...], ...}

Outgoing (to real Hermes or mock):
  Same shape, with system message prepended/augmented.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from ....store.graph import GraphStore
from ....classifier.engine import PolyHierClassifier


def build_app(classifier: PolyHierClassifier, upstream_url: str | None = None) -> FastAPI:
    """
    Build and return the FastAPI proxy application.

    Parameters
    ----------
    classifier   : PolyHierClassifier wired to the relate graph store
    upstream_url : Real Hermes endpoint (e.g. http://hermes-host:8000).
                   If None, a mock upstream is used.
    """
    app = FastAPI(title="polyhier × Hermes proxy")
    _upstream = _MockUpstream() if upstream_url is None else _RealUpstream(upstream_url)

    _CONTEXT_HEADER = (
        "\n\n## Polyhier retrieved context\n"
        "These entries were retrieved from the poly-hierarchical context store "
        "based on the current message. Prioritise them when answering.\n\n"
    )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        body: dict = await request.json()
        messages: list[dict] = body.get("messages", [])
        model: str = body.get("model", "hermes-3-70b")

        # Extract session id from custom header or generate one
        session_id = request.headers.get("X-Session-Id", str(uuid.uuid4()))

        # Pull last user message
        user_msg = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )

        # 1. Classify + retrieve
        result = classifier.ingest(
            text=user_msg,
            session_id=session_id,
            role="user",
        )

        # 2. Augment system message
        augmented = list(messages)
        if result.retrieved:
            snippets = "\n".join(
                f"- [{r['role']}] {r['text'][:120]}" for r in result.retrieved[:6]
            )
            # Find existing system message or create one
            sys_idx = next(
                (i for i, m in enumerate(augmented) if m.get("role") == "system"),
                None,
            )
            context_block = f"{_CONTEXT_HEADER}{snippets}"
            if sys_idx is not None:
                augmented[sys_idx] = {
                    **augmented[sys_idx],
                    "content": augmented[sys_idx]["content"] + context_block,
                }
            else:
                augmented.insert(0, {"role": "system", "content": context_block.strip()})

        # 3. Forward to upstream
        upstream_body = {**body, "messages": augmented}
        upstream_response = _upstream.call(upstream_body)

        # 4. Store assistant reply
        assistant_content = (
            upstream_response.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        if assistant_content:
            classifier.ingest(
                text=assistant_content,
                session_id=session_id,
                role="assistant",
            )

        return JSONResponse(content=upstream_response)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "entries": classifier.store.count_entries()}

    return app


# ---------------------------------------------------------------------------
# Upstream implementations
# ---------------------------------------------------------------------------

class _MockUpstream:
    """Mock Hermes backend for testing without a live Hermes server."""

    _counter = 0

    def call(self, body: dict) -> dict:
        self._counter += 1
        messages = body.get("messages", [])
        user_msg = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        has_context = any(
            "Polyhier retrieved context" in m.get("content", "")
            for m in messages
            if m.get("role") == "system"
        )
        prefix = "[proxy-augmented] " if has_context else ""
        lower = user_msg.lower()

        if "redemption" in lower:
            content = (
                f"{prefix}Redemption is central to The Shawshank Redemption (1994) "
                "and Pulp Fiction (1994). Both are in the 1990s era and explore "
                "characters seeking moral rehabilitation under pressure."
            )
        elif "nolan" in lower:
            content = (
                f"{prefix}Christopher Nolan's filmography in the graph spans "
                "The Dark Knight (2000s), Inception and Interstellar (2010s), "
                "and Tenet (2020s). Time manipulation is a recurring motif."
            )
        elif "identity" in lower:
            content = (
                f"{prefix}Identity is explored in The Dark Knight, Blade Runner 2049, "
                "and The Matrix. All three ask what makes a person real or legitimate."
            )
        else:
            content = (
                f"{prefix}I have access to context from the poly-hierarchical store. "
                f"Your query — '{user_msg[:80]}' — is noted. "
                "Could you narrow the question to a theme, era, or director?"
            )

        return {
            "id": f"hermes-proxy-mock-{self._counter:04d}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "hermes-3-70b"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": sum(len(m.get("content", "").split()) for m in messages),
                "completion_tokens": len(content.split()),
                "total_tokens": 0,
            },
        }


class _RealUpstream:
    """Forward requests to a real Hermes endpoint."""

    def __init__(self, base_url: str):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"

    def call(self, body: dict) -> dict:
        import httpx
        resp = httpx.post(self.url, json=body, timeout=60)
        resp.raise_for_status()
        return resp.json()
