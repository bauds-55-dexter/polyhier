# PI.md — polyhier × Pi integration guide

## Wire format

Pi uses its own `/v1/chat` format. It is **not** OpenAI-compatible.

**Request**
```json
{
  "model": "pi-2",
  "session": "sess-001",
  "messages": [
    {"role": "user", "content": "Tell me about the ship's AI."}
  ]
}
```

**Response**
```json
{
  "id": "pi-resp-...",
  "message": {
    "role": "assistant",
    "content": "The ship's AI manages life support and navigation."
  },
  "usage": {
    "input_tokens": 12,
    "output_tokens": 9
  }
}
```

Key differences from OpenAI format:
- Top-level `message` object, not `choices` array.
- `input_tokens` / `output_tokens`, not `prompt_tokens` / `completion_tokens`.
- Request carries a `session` field for session tracking.

---

## Pi has no system role — context injection via `[CONTEXT]`

Pi does not accept a `system` role message. Retrieved context is injected as a **synthetic exchange** at the head of the message list before the request is forwarded:

```json
[
  {"role": "user",      "content": "[CONTEXT]\n[user] Tell me about the ship's AI.\n[assistant] The ship's AI manages life support."},
  {"role": "assistant", "content": "Understood, I have the context."},
  {"role": "user",      "content": "What are its safety protocols?"}
]
```

The `[CONTEXT]` sentinel lets any downstream logic identify injected turns. The synthetic pair is prepended so Pi treats it as early conversation history.

---

## Integration mode A — fork (`PiAgent`)

```python
from src.store.graph import GraphStore
from src.classifier.decision import KeywordDecisionModel
from src.classifier.engine import PolyHierClassifier
from src.mock_llm.client import MockLLM
from src.agents.pi.integration.agent import PiAgent

store      = GraphStore("./my_graph")
classifier = PolyHierClassifier(store, KeywordDecisionModel(), MockLLM())

agent = PiAgent(
    classifier=classifier,
    upstream_url="http://pi-host:8000",
    session_id="sess-001",
)

reply = agent.chat(
    messages=[{"role": "user", "content": "What are its safety protocols?"}],
    model="pi-2",
)
print(reply)
```

Each `chat()` call stores the user message, retrieves matching context, injects it as a synthetic pair, forwards to Pi, and stores the reply.

---

## Integration mode B — jack-in (`patch_pi_client`)

`patch_pi_client` mutates an existing client object in place. It wraps `.chat()` and, if present, `.send_message()` — both are replaced transparently. The caller continues using the same client object without any changes.

```python
from src.agents.pi.integration.agent import patch_pi_client

# existing_client is whatever object your codebase already uses to call Pi
patch_pi_client(
    client=existing_client,
    classifier=classifier,
    session_id="sess-001",
)

# Your code is unchanged — keep calling the client normally
response = existing_client.chat(messages=[...], model="pi-2")
# or, if your client exposes send_message:
response = existing_client.send_message("What are its safety protocols?")
```

Both methods are wrapped in a single call. If `.send_message()` does not exist on the client, only `.chat()` is patched and no error is raised.

---

## Proxy mode

**Start the proxy**
```python
import uvicorn
from src.store.graph import GraphStore
from src.classifier.decision import KeywordDecisionModel
from src.classifier.engine import PolyHierClassifier
from src.mock_llm.client import MockLLM
from src.agents.pi.proxy.server import build_app

store      = GraphStore("./my_graph")
classifier = PolyHierClassifier(store, KeywordDecisionModel(), MockLLM())
app        = build_app(classifier, upstream_url="http://pi-host:8000")

uvicorn.run(app, host="0.0.0.0", port=9000)
```

**Point your agent at the proxy**

```
BASE_URL=http://localhost:9000
```

**Session tracking**

The proxy reads the session ID from the request body's `"session"` field first. If that is absent it falls back to the `X-Session-Id` request header. If neither is present it generates a UUID for the request.

---

## Proxy endpoint reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/chat` | Classify, inject `[CONTEXT]` pair, proxy to upstream Pi, store reply |
| `GET` | `/health` | Returns `{"status": "ok", "entries": N}` where N is total stored entries |
