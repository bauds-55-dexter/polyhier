"""
Pi Agent Integration — jack-in approach.

Two modes:

1. patch_pi_client(client, classifier)
   Monkey-patches an existing Pi client object at runtime.
   The client's .chat() / .send_message() method is replaced with a wrapper
   that runs polyhier classify → retrieve → augment before the original call,
   then stores the response after.  The Pi client never knows it happened.

2. PiAgent(classifier, ...)
   A thin fork wrapper that owns its own Pi client internally and applies the
   same augmentation pipeline.  Useful when you are starting from scratch
   rather than retrofitting an existing Pi client instance.

Wire format (Pi API — https://api.heypi.com/v1)
------------------------------------------------
Request:
  POST /v1/chat
  {
    "model":    "pi-3",
    "messages": [{"role": "user"|"assistant", "content": "..."}],
    "session":  "<session_id>"
  }

Response:
  {
    "id":      "pi-resp-0001",
    "model":   "pi-3",
    "message": {"role": "assistant", "content": "..."},
    "usage":   {"input_tokens": 120, "output_tokens": 45}
  }

Note: Pi does not use a "system" role.  Context is injected as the first
user message in the conversation prepended with a [CONTEXT] block.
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
class PiRequest:
    model: str
    messages: list[dict[str, str]]
    session: str

    def to_dict(self) -> dict:
        return {
            "model":    self.model,
            "messages": self.messages,
            "session":  self.session,
        }


@dataclass
class PiResponse:
    id: str
    model: str
    content: str
    input_tokens: int = 0
    output_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "id":      self.id,
            "model":   self.model,
            "message": {"role": "assistant", "content": self.content},
            "usage":   {
                "input_tokens":  self.input_tokens,
                "output_tokens": self.output_tokens,
            },
        }


# ---------------------------------------------------------------------------
# Mock Pi backend
# ---------------------------------------------------------------------------

class _MockPiBackend:
    _counter = 0

    def call(self, req: PiRequest) -> PiResponse:
        self._counter += 1
        user_msg = next(
            (m["content"] for m in reversed(req.messages) if m["role"] == "user"),
            "",
        )
        # Detect injected context block
        context_lines = []
        for msg in req.messages:
            if msg["role"] == "user" and msg["content"].startswith("[CONTEXT]"):
                context_lines = msg["content"].splitlines()[1:]
        has_context = bool(context_lines)
        prefix = "[pi+context] " if has_context else "[pi] "
        lower = user_msg.lower()

        if "dune" in lower or "villeneuve" in lower:
            content = (
                f"{prefix}Denis Villeneuve's Dune (2021) and Blade Runner 2049 (2017) "
                "both deal with identity and survival in vast, hostile environments. "
                "Villeneuve foregrounds silence and scale where others use exposition."
            )
        elif "hope" in lower or "shawshank" in lower:
            content = (
                f"{prefix}Hope as a theme peaks in The Shawshank Redemption. "
                "Andy's patient endurance and the final escape to Zihuatanejo make it "
                "one of the most direct treatments of hope in 1990s cinema."
            )
        elif "matrix" in lower or "rebellion" in lower:
            content = (
                f"{prefix}The Matrix (1999) frames rebellion through epistemology — "
                "you can't fight a system you can't see. Neo's arc is less about "
                "physical resistance than recognising the simulation for what it is."
            )
        else:
            content = (
                f"{prefix}That's an interesting angle. "
                f"Based on what I know — '{user_msg[:80]}' — "
                "I'd need a bit more specificity. "
                "Are you looking at a theme, an era, or a particular director?"
            )

        return PiResponse(
            id=f"pi-mock-{self._counter:04d}",
            model=req.model,
            content=content,
            input_tokens=sum(len(m["content"].split()) for m in req.messages),
            output_tokens=len(content.split()),
        )


# ---------------------------------------------------------------------------
# Context injection helper (Pi has no system role)
# ---------------------------------------------------------------------------

def _build_context_block(retrieved: list[dict], max_items: int = 6) -> str:
    """
    Build a [CONTEXT] prefix block injected as the first user message.
    Pi does not support a system role, so we prepend context inline.
    """
    if not retrieved:
        return ""
    lines = ["[CONTEXT] Prior relevant entries from the knowledge graph:"]
    for r in retrieved[:max_items]:
        lines.append(f"  • [{r['role']}] {r['text'][:100]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# patch_pi_client  — jack-in to an existing Pi client
# ---------------------------------------------------------------------------

def patch_pi_client(pi_client: Any, classifier: PolyHierClassifier) -> None:
    """
    Monkey-patch an existing Pi client so polyhier runs transparently
    on every call.  The client's original send/chat method is wrapped;
    the client object itself is mutated in place.

    Compatible with any client that exposes:
        client.chat(messages, session_id) -> response_dict
    or
        client.send_message(text, session_id) -> str

    After patching the client behaves identically from the caller's
    perspective — polyhier is invisible.
    """
    if hasattr(pi_client, "_polyhier_patched"):
        return   # idempotent

    # --- patch .chat() ---
    original_chat = getattr(pi_client, "chat", None)
    if original_chat is not None:
        def patched_chat(messages: list[dict], session_id: str = "default", **kwargs):
            user_msg = next(
                (m["content"] for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            result = classifier.ingest(text=user_msg, session_id=session_id, role="user")
            ctx = _build_context_block(result.retrieved)
            if ctx:
                # Prepend context as first user message
                messages = [{"role": "user", "content": ctx}] + list(messages)
            response = original_chat(messages, session_id=session_id, **kwargs)
            # Store assistant reply
            assistant_text = (
                response.get("message", {}).get("content", "")
                if isinstance(response, dict)
                else str(response)
            )
            if assistant_text:
                classifier.ingest(text=assistant_text, session_id=session_id, role="assistant")
            return response
        pi_client.chat = patched_chat

    # --- patch .send_message() ---
    original_send = getattr(pi_client, "send_message", None)
    if original_send is not None:
        def patched_send(text: str, session_id: str = "default", **kwargs):
            result = classifier.ingest(text=text, session_id=session_id, role="user")
            ctx = _build_context_block(result.retrieved)
            augmented = f"{ctx}\n\n{text}" if ctx else text
            response = original_send(augmented, session_id=session_id, **kwargs)
            reply = response if isinstance(response, str) else str(response)
            classifier.ingest(text=reply, session_id=session_id, role="assistant")
            return response
        pi_client.send_message = patched_send

    pi_client._polyhier_patched = True


# ---------------------------------------------------------------------------
# PiAgent — fork wrapper
# ---------------------------------------------------------------------------

class PiAgent:
    """
    Fork of the Pi client loop with polyhier built in.

    Use this when you're writing a new integration from scratch and want
    full control over the augmentation pipeline.  Under the hood it owns
    a _MockPiBackend (swap for a real httpx call).

    Pi context injection strategy
    ------------------------------
    Pi has no system role.  We inject retrieved context as the first message
    in the conversation with a [CONTEXT] sentinel so the model treats it as
    background knowledge rather than a conversational turn.
    """

    def __init__(
        self,
        classifier: PolyHierClassifier,
        model: str = "pi-3",
        backend: "_MockPiBackend | None" = None,
    ):
        self.classifier = classifier
        self.model = model
        self._backend = backend or _MockPiBackend()
        self._last_request:  PiRequest  | None = None
        self._last_response: PiResponse | None = None

    def chat(self, user_message: str, session_id: str = "default") -> str:
        """Send a message, with polyhier augmentation applied."""

        # 1. Ingest + classify + retrieve
        result = self.classifier.ingest(
            text=user_message,
            session_id=session_id,
            role="user",
        )

        # 2. Build message list (Pi: no system role)
        history = self.classifier.get_context_window(session_id, limit=12)
        messages: list[dict[str, str]] = []

        # Inject context block as synthetic first user message
        ctx = _build_context_block(result.retrieved)
        if ctx:
            messages.append({"role": "user", "content": ctx})
            messages.append({"role": "assistant", "content": "Understood. I'll keep that context in mind."})

        # Replay session history (excluding the entry we just wrote)
        for entry in history[:-1]:
            messages.append({"role": entry["role"], "content": entry["text"]})

        # Append current user message
        messages.append({"role": "user", "content": user_message})

        # 3. Call Pi backend
        req = PiRequest(model=self.model, messages=messages, session=session_id)
        self._last_request  = req
        resp = self._backend.call(req)
        self._last_response = resp

        # 4. Store assistant reply
        self.classifier.ingest(
            text=resp.content,
            session_id=session_id,
            role="assistant",
        )

        return resp.content

    def dump_last_exchange(self) -> dict:
        return {
            "request":  self._last_request.to_dict()  if self._last_request  else {},
            "response": self._last_response.to_dict() if self._last_response else {},
        }
