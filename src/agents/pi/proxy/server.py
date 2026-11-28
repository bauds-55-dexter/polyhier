"""
Pi API Proxy — transparent HTTP layer.

The proxy sits between any caller and the Pi API.  The caller sends a
standard Pi /v1/chat request; the proxy is completely transparent — no
caller code changes needed, just point BASE_URL at the proxy host.

Flow
----
  caller  →  POST /v1/chat  →  [proxy]
                                  ├─ classify + retrieve (polyhier)
                                  ├─ inject [CONTEXT] block into messages
                                  ├─ forward augmented request → Pi API (or mock)
                                  ├─ store assistant reply
                                  └─ return Pi response unchanged to caller

Pi has no system role.  Context is injected as the first synthetic
user+assistant message pair so the model treats it as background knowledge.

Wire format (Pi /v1/chat)
--------------------------
Request  → {"model": "pi-3", "messages": [...], "session": "<id>"}
Response ← {"id": "...", "model": "pi-3",
             "message": {"role": "assistant", "content": "..."},
             "usage": {"input_tokens": N, "output_tokens": M}}
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ....classifier.engine import PolyHierClassifier


def build_app(classifier: PolyHierClassifier, upstream_url: str | None = None) -> FastAPI:
    """
    Build and return the FastAPI Pi proxy.

    Parameters
    ----------
    classifier   : PolyHierClassifier wired to the relate graph store
    upstream_url : Real Pi API base URL.  None → mock upstream.
    """
    app = FastAPI(title="polyhier × Pi proxy")
    _upstream = _MockPiUpstream() if upstream_url is None else _RealPiUpstream(upstream_url)

    @app.post("/v1/chat")
    async def chat(request: Request) -> JSONResponse:
        body: dict = await request.json()
        messages: list[dict] = list(body.get("messages", []))
        model: str = body.get("model", "pi-3")

        # Session id: from body field or header
        session_id = body.get("session") or request.headers.get("X-Session-Id", str(uuid.uuid4()))

        # Last user message
        user_msg = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )

        # 1. Classify + retrieve
        result = classifier.ingest(text=user_msg, session_id=session_id, role="user")

        # 2. Inject context block (Pi has no system role)
        if result.retrieved:
            snippets = "\n".join(
                f"  • [{r['role']}] {r['text'][:100]}" for r in result.retrieved[:6]
            )
            ctx_msg = f"[CONTEXT] Relevant prior knowledge:\n{snippets}"
            # Prepend as synthetic user+assistant pair so Pi treats it as background
            messages = [
                {"role": "user",      "content": ctx_msg},
                {"role": "assistant", "content": "Understood, I'll use that context."},
            ] + messages

        # 3. Forward to upstream Pi
        upstream_body = {**body, "messages": messages, "session": session_id}
        upstream_response = _upstream.call(upstream_body)

        # 4. Store assistant reply
        assistant_content = upstream_response.get("message", {}).get("content", "")
        if assistant_content:
            classifier.ingest(
                text=assistant_content,
                session_id=session_id,
                role="assistant",
            )

        return JSONResponse(content=upstream_response)

    @app.get("/health")
    async def health() -> dict:
        return {
            "status":  "ok",
            "entries": classifier.store.count_entries(),
        }

    return app


# ---------------------------------------------------------------------------
# Upstream implementations
# ---------------------------------------------------------------------------

class _MockPiUpstream:
    _counter = 0

    def call(self, body: dict) -> dict:
        self._counter += 1
        messages = body.get("messages", [])
        # Find injected context if present
        ctx_items: list[str] = []
        for msg in messages:
            if msg["role"] == "user" and msg["content"].startswith("[CONTEXT]"):
                ctx_items = msg["content"].splitlines()[1:]

        user_msg = next(
            (m["content"] for m in reversed(messages)
             if m.get("role") == "user" and not m["content"].startswith("[CONTEXT]")),
            "",
        )
        has_ctx = bool(ctx_items)
        prefix  = "[pi-proxy+context] " if has_ctx else "[pi-proxy] "
        lower   = user_msg.lower()

        if "dune" in lower or "survival" in lower:
            content = (
                f"{prefix}Survival themes anchor Dune (2021) and Interstellar (2014). "
                "Both put protagonists in environments where human endurance is the "
                "only resource — desert planet vs dying Earth."
            )
        elif "rebellion" in lower or "matrix" in lower:
            content = (
                f"{prefix}The Matrix (1999) is the defining rebellion film of its era. "
                "Neo, Morpheus and Trinity don't resist the system — they expose its "
                "unreality, which is a more radical act."
            )
        elif "identity" in lower:
            content = (
                f"{prefix}Identity crises run through Blade Runner 2049, The Dark Knight "
                "and The Matrix. All three ask: what grants a being legitimacy, continuity "
                "or selfhood?"
            )
        else:
            content = (
                f"{prefix}Noted. '{user_msg[:80]}' is a good starting point. "
                "I have context available. Want to drill into theme, era, or director?"
            )

        return {
            "id":      f"pi-proxy-mock-{self._counter:04d}",
            "model":   body.get("model", "pi-3"),
            "message": {"role": "assistant", "content": content},
            "usage":   {
                "input_tokens":  sum(len(m.get("content","").split()) for m in messages),
                "output_tokens": len(content.split()),
            },
        }


class _RealPiUpstream:
    def __init__(self, base_url: str):
        self.url = base_url.rstrip("/") + "/v1/chat"

    def call(self, body: dict) -> dict:
        import httpx
        resp = httpx.post(self.url, json=body, timeout=60)
        resp.raise_for_status()
        return resp.json()
