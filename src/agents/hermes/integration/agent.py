"""
Hermes Agent Integration — jack-in approach.

Two modes:

1. patch_hermes_client(client, classifier)
   Monkey-patches an existing Hermes client object at runtime.
   The client's .chat() method is replaced with a wrapper that runs
   polyhier classify → retrieve → augment before the original call,
   then stores the response after.  The Hermes client never knows it happened.
   The caller's code is unchanged.

2. HermesAgent(classifier, ...)
   A fork wrapper that owns a Hermes client internally and applies the same
   augmentation pipeline.  Use this when starting from scratch rather than
   retrofitting an existing client instance.

Wire format (Hermes /v1/chat/completions — OpenAI-compatible)
--------------------------------------------------------------
Request:
  POST /v1/chat/completions
  {
    "model":       "hermes-3-70b",
    "messages":    [{"role": "system"|"user"|"assistant", "content": "..."}],
    "temperature": 0.7,
    "max_tokens":  2048
  }

Response:
  {
    "id":      "chatcmpl-0001",
    "object":  "chat.completion",
    "model":   "hermes-3-70b",
    "choices": [{"index": 0,
                 "message": {"role": "assistant", "content": "..."},
                 "finish_reason": "stop"}],
    "usage":   {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165}
  }
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ....store.graph import GraphStore
from ....classifier.engine import PolyHierClassifier


# ---------------------------------------------------------------------------
# Wire types
# ---------------------------------------------------------------------------

@dataclass
class HermesMessage:
    role: str    # "system" | "user" | "assistant"
    content: str


@dataclass
class HermesRequest:
    """Wire format for a Hermes /v1/chat/completions request."""
    model: str
    messages: list[HermesMessage]
    temperature: float = 0.7
    max_tokens: int = 2048
    stream: bool = False

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in self.messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": self.stream,
        }


@dataclass
class HermesResponse:
    """Wire format for a Hermes /v1/chat/completions response."""
    id: str
    model: str
    content: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": self.content},
                "finish_reason": self.finish_reason,
            }],
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
            },
        }


# ---------------------------------------------------------------------------
# Mock Hermes endpoint
# ---------------------------------------------------------------------------

class _MockHermesEndpoint:
    """Simulates a Hermes /v1/chat/completions endpoint."""

    def __init__(self, model: str = "hermes-3-70b"):
        self.model = model
        self._counter = 0

    def call(self, req: HermesRequest) -> HermesResponse:
        self._counter += 1
        messages = req.messages
        user_msg = next((m.content for m in reversed(messages) if m.role == "user"), "")
        sys_msg  = next((m.content for m in messages if m.role == "system"), "")
        has_ctx  = "## Retrieved context" in sys_msg
        prefix   = "[hermes+context] " if has_ctx else "[hermes] "
        lower    = user_msg.lower()

        if "redemption" in lower or "hope" in lower:
            content = (
                f"{prefix}The Shawshank Redemption (1994) is the canonical treatment "
                "of hope. Pulp Fiction (1994) treats redemption ironically via Jules. "
                "Both sit in the 1990s / drama-crime era of the graph."
            )
        elif "nolan" in lower or "2010s" in lower:
            content = (
                f"{prefix}Nolan's 2010s output: Inception (2010), The Dark Knight Rises "
                "(2012), Interstellar (2014), Dunkirk (2017). "
                "Time and identity are the recurring motifs."
            )
        elif "sci-fi" in lower or "scifi" in lower:
            content = (
                f"{prefix}Sci-fi entries in the graph: The Matrix (1999), Inception, "
                "Interstellar, Blade Runner 2049, Dune, Tenet. "
                "Identity and survival dominate the thematic space."
            )
        else:
            content = (
                f"{prefix}I have graph context available. "
                f"Your query — '{user_msg[:80]}' — is noted. "
                "Could you narrow by theme, era, or director?"
            )

        return HermesResponse(
            id=f"hermes-mock-{self._counter:04d}",
            model=self.model,
            content=content,
            prompt_tokens=sum(len(m.content.split()) for m in messages),
            completion_tokens=len(content.split()),
        )


# ---------------------------------------------------------------------------
# Context injection helper
# ---------------------------------------------------------------------------

_CONTEXT_HEADER = (
    "\n\n## Retrieved context\n"
    "Entries retrieved from the poly-hierarchical context store. "
    "Use these to inform your answer.\n\n"
)

def _inject_context(messages: list[dict], retrieved: list[dict]) -> list[dict]:
    """Augment the system message with retrieved context, or prepend one."""
    if not retrieved:
        return messages
    snippets = "\n".join(
        f"- [{r['role']}] {r['text'][:120]}" for r in retrieved[:6]
    )
    block = f"{_CONTEXT_HEADER}{snippets}"
    msgs = list(messages)
    sys_idx = next((i for i, m in enumerate(msgs) if m.get("role") == "system"), None)
    if sys_idx is not None:
        msgs[sys_idx] = {**msgs[sys_idx], "content": msgs[sys_idx]["content"] + block}
    else:
        msgs.insert(0, {"role": "system", "content": block.strip()})
    return msgs


# ---------------------------------------------------------------------------
# patch_hermes_client — jack-in to an existing Hermes client
# ---------------------------------------------------------------------------

def patch_hermes_client(hermes_client: Any, classifier: PolyHierClassifier) -> None:
    """
    Monkey-patch an existing Hermes client so polyhier runs transparently
    on every call.  The client is mutated in place; callers are unaffected.

    Compatible with any client that exposes:
        client.chat(messages, session_id="...") -> dict   (OpenAI-style)
    """
    if getattr(hermes_client, "_polyhier_patched", False):
        return  # idempotent

    original_chat = getattr(hermes_client, "chat", None)
    if original_chat is None:
        raise AttributeError("hermes_client has no .chat() method to patch")

    def patched_chat(messages: list[dict], session_id: str = "default", **kwargs):
        user_msg = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        # Classify + retrieve
        result = classifier.ingest(text=user_msg, session_id=session_id, role="user")
        # Inject context into messages
        augmented = _inject_context(messages, result.retrieved)
        # Call original
        response = original_chat(augmented, session_id=session_id, **kwargs)
        # Store assistant reply
        assistant_text = (
            response.get("choices", [{}])[0].get("message", {}).get("content", "")
            if isinstance(response, dict) else str(response)
        )
        if assistant_text:
            classifier.ingest(text=assistant_text, session_id=session_id, role="assistant")
        return response

    hermes_client.chat = patched_chat
    hermes_client._polyhier_patched = True


# ---------------------------------------------------------------------------
# HermesAgent — fork wrapper
# ---------------------------------------------------------------------------

class HermesAgent:
    """
    Fork of the Hermes client loop with polyhier built in.

    Use this when writing a new Hermes integration from scratch.
    """

    def __init__(
        self,
        classifier: PolyHierClassifier,
        model: str = "hermes-3-70b",
        base_system_prompt: str = "You are a helpful assistant with access to a film knowledge graph.",
        endpoint: "_MockHermesEndpoint | None" = None,
    ):
        self.classifier = classifier
        self.model = model
        self.base_system = base_system_prompt
        self._endpoint = endpoint or _MockHermesEndpoint(model)
        self._last_request:  HermesRequest  | None = None
        self._last_response: HermesResponse | None = None

    def chat(self, user_message: str, session_id: str = "default") -> str:
        # 1. Ingest + classify + retrieve
        result = self.classifier.ingest(
            text=user_message, session_id=session_id, role="user",
        )

        # 2. Build system prompt with retrieved context
        system_content = self.base_system
        if result.retrieved:
            snippets = "\n".join(
                f"- [{r['role']}] {r['text'][:120]}" for r in result.retrieved[:6]
            )
            system_content += f"{_CONTEXT_HEADER}{snippets}"

        # 3. Build conversation from in-session history
        history = self.classifier.get_context_window(session_id, limit=12)
        messages: list[HermesMessage] = [HermesMessage("system", system_content)]
        for entry in history[:-1]:
            messages.append(HermesMessage(entry["role"], entry["text"]))
        messages.append(HermesMessage("user", user_message))

        # 4. Call Hermes
        req = HermesRequest(model=self.model, messages=messages)
        self._last_request  = req
        resp = self._endpoint.call(req)
        self._last_response = resp

        # 5. Store assistant reply
        self.classifier.ingest(
            text=resp.content, session_id=session_id, role="assistant",
        )
        return resp.content

    def dump_last_exchange(self) -> dict:
        return {
            "request":  self._last_request.to_dict()  if self._last_request  else {},
            "response": self._last_response.to_dict() if self._last_response else {},
        }
