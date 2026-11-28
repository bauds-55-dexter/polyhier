# HERMES.md — polyhier × Hermes integration guide

## Wire format

Hermes follows the OpenAI `/v1/chat/completions` schema.

**Request**
```json
{
  "model": "hermes-3",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "Tell me about the ship's AI."}
  ]
}
```

**Response**
```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "The ship's AI is ..."},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 42, "completion_tokens": 18, "total_tokens": 60}
}
```

---

## Integration mode A — fork (`HermesAgent`)

Instantiate `HermesAgent` instead of your own HTTP client. It wraps the full call loop: classify → store → inject → forward → store reply.

```python
from src.store.graph import GraphStore
from src.classifier.decision import KeywordDecisionModel
from src.classifier.engine import PolyHierClassifier
from src.mock_llm.client import MockLLM
from src.agents.hermes.integration.agent import HermesAgent

store      = GraphStore("./my_graph")
classifier = PolyHierClassifier(store, KeywordDecisionModel(), MockLLM())

agent = HermesAgent(
    classifier=classifier,
    upstream_url="http://hermes-host:8000",
    session_id="sess-001",
)

reply = agent.chat(
    messages=[{"role": "user", "content": "Tell me about the ship's AI."}],
    model="hermes-3",
)
print(reply)
```

Each `chat()` call automatically stores the user message and the assistant reply, and injects any retrieved context before forwarding to Hermes.

---

## Integration mode B — jack-in (`patch_hermes_client`)

If you already have a client object that talks to Hermes, use `patch_hermes_client` to mutate it in place. The client's existing `chat()` (or equivalent) method is replaced with a wrapped version. **The caller is completely unaware** — it continues calling the client exactly as before.

```python
from src.agents.hermes.integration.agent import patch_hermes_client

# existing_client is whatever object your codebase already uses to call Hermes
patch_hermes_client(
    client=existing_client,
    classifier=classifier,
    session_id="sess-001",
)

# Nothing else changes — your codebase keeps calling existing_client.chat(...)
response = existing_client.chat(messages=[...], model="hermes-3")
```

The patch is applied once at startup. The original method reference is closed over and called by the wrapper after context injection.

---

## Proxy mode

The proxy is a FastAPI application that sits between your agent and Hermes. It intercepts every request, runs classification and injection, then forwards to the real Hermes.

**Start the proxy**
```python
import uvicorn
from src.store.graph import GraphStore
from src.classifier.decision import KeywordDecisionModel
from src.classifier.engine import PolyHierClassifier
from src.mock_llm.client import MockLLM
from src.agents.hermes.proxy.server import build_app

store      = GraphStore("./my_graph")
classifier = PolyHierClassifier(store, KeywordDecisionModel(), MockLLM())
app        = build_app(classifier, upstream_url="http://hermes-host:8000")

uvicorn.run(app, host="0.0.0.0", port=9000)
```

**Point your agent at the proxy**

Change one environment variable (or constant) in your agent:
```
BASE_URL=http://localhost:9000
```

No other code changes are needed.

**Session tracking**

Pass the `X-Session-Id` header to group messages into a session:
```
X-Session-Id: sess-001
```

If the header is absent the proxy generates a UUID session ID per request.

---

## Context injection detail

Retrieved context is appended to the system message under a `## Retrieved context` heading:

```
You are a helpful assistant.

## Retrieved context
[user] Tell me about the ship's AI.
[assistant] The ship's AI manages life support and navigation.
```

If the incoming request has no system message, a new one is prepended containing only the retrieved context.

---

## Swapping the mock Hermes endpoint for a real one

Pass `upstream_url` when building the app or constructing `HermesAgent`:

```python
app = build_app(classifier, upstream_url="http://hermes-host:8000")
# or
agent = HermesAgent(classifier=classifier, upstream_url="http://hermes-host:8000", session_id="s1")
```

The default (`http://localhost:8000`) is the mock server started by `main.py`.

---

## Proxy endpoint reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/chat/completions` | Classify, inject context, proxy to upstream Hermes, store reply |
| `GET` | `/health` | Returns `{"status": "ok", "entries": N}` where N is total stored entries |
