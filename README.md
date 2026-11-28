# polyhier

**polyhier** is a context augmentation plugin for AI agents. It classifies every message into a poly-hierarchical graph, persists it to [relate](https://relatedb.ai) — an embedded, file-backed Cypher graph database — and retrieves the most relevant prior context before each LLM call. The result is an agent that never loses context to compaction, regardless of session length.

---

## The Problem

Standard context management strategies — sliding windows, summarisation, truncation — treat recency as a proxy for relevance. When the window fills, older content is discarded regardless of whether it is still load-bearing. The agent forgets decisions already made, constraints established, and domain knowledge exchanged. Output quality degrades over long sessions and the user is forced to re-explain what the agent should already know.

Compression does not solve this. What survives a summary is shaped by the summariser's heuristics, not by what turns out to matter later.

---

## The Solution

polyhier keeps context alive by making it retrievable rather than resident. Every message is:

1. **Classified** — an LLM (or mock) assigns it to nodes across multiple independent hierarchies (genre, era, theme, director, …)
2. **Stored** — written to a relate graph as a `ContextEntry` node, tagged to its classification nodes
3. **Retrieved on demand** — a decision model checks each incoming message; if it triggers, the graph returns matching prior entries, which are injected into the prompt before the LLM call

Nothing is ever deleted. Context that left the active window is in the graph and remains queryable.

**Key properties:**

- **Persistence across compaction** — entries in the graph survive indefinitely regardless of active-window pressure
- **Multi-axis classification** — each entry is tagged across multiple hierarchies; retrieval combines them precisely
- **Decision-model-driven** — the plugin decides when and what to retrieve; the agent doesn't manage memory explicitly
- **Lossless fidelity** — retrieved content is the original text, not a compressed approximation

---

## Storage: relate (relatedb.ai)

polyhier uses **[relate](https://relatedb.ai)** as its graph store. relate is an open-source, embedded Cypher graph database — it runs inside your Python process, writes to a directory or a single `.rl` file, and requires no server, no signup, and no background process.

```bash
pip install relate-db
```

relate speaks openCypher / GQL. The polyhier graph schema:

```cypher
// Hierarchy roots — one per axis (genre, era, director, theme, …)
(:HierarchyRoot {name})
  -[:HAS_LEVEL]->
(:HierarchyNode {id, label, hierarchy, depth})
  -[:PARENT_OF]->
(:HierarchyNode …)

// Context entries — every message, classified and stored
(:ContextEntry {id, text, session_id, seq, role, created_at})
  -[:TAGGED]->
(:HierarchyNode …)
```

relate's directory store format allows concurrent reads beside a single writer, which polyhier uses to let reads happen on any thread while writes stay on a dedicated executor thread.

---

## Architecture

```
user message
     │
     ▼
PolyHierClassifier.ingest()
     ├── LLM.classify(text, hierarchies)   → tags: {genre: "genre_scifi", era: "era_2010s", …}
     ├── GraphStore.store_entry()           → writes ContextEntry + TAGGED edges to relate graph
     └── DecisionModel.decide(state)
              │  should_retrieve=True
              ▼
         GraphStore.search(hierarchies, node_ids)
              │  returns matching ContextEntry rows
              ▼
         inject into prompt  →  LLM call  →  store assistant reply
```

---

## Project Structure

```
polyhier/
├── src/
│   ├── store/
│   │   └── graph.py              # relate-db graph store (GraphStore, ContextEntry, ClassificationNode)
│   ├── classifier/
│   │   ├── decision.py           # DecisionModel ABC + KeywordDecisionModel
│   │   └── engine.py             # PolyHierClassifier — classify → store → retrieve
│   ├── mock_llm/
│   │   └── client.py             # MockLLM + wire types (hot-swappable)
│   └── agents/
│       ├── hermes/
│       │   ├── integration/
│       │   │   └── agent.py      # HermesAgent (fork) + patch_hermes_client (jack-in)
│       │   └── proxy/
│       │       └── server.py     # FastAPI transparent proxy for Hermes
│       └── pi/
│           ├── integration/
│           │   └── agent.py      # PiAgent (fork) + patch_pi_client (jack-in)
│           └── proxy/
│               └── server.py     # FastAPI transparent proxy for Pi
├── docs/
│   ├── HERMES.md                 # Hermes integration guide
│   ├── PI.md                     # Pi integration guide
│   └── DECISION_MODEL.md         # How to extend or replace the decision model
├── AGENTS.md                     # Agent-facing quickstart and file index
├── ARCHITECTURE.md               # Full internals reference
├── main.py                       # End-to-end demo
└── requirements.txt
```

---

## Quick Start

```bash
pip install relate-db fastapi uvicorn httpx
python main.py
```

The demo seeds 10 movies into the relate graph, runs Hermes and Pi agents in both fork and jack-in modes, fires both proxies, and prints the full wire exchange for each.

---

## Integration Modes

polyhier works in two distinct modes for each agent.

### Integration (fork or jack-in)

Polyhier runs **inside** the agent's call loop. No network hop. Full access to agent state.

**Fork** — you own the loop:

```python
from src.store.graph import GraphStore
from src.classifier.decision import KeywordDecisionModel
from src.classifier.engine import PolyHierClassifier
from src.mock_llm.client import MockLLM
from src.agents.hermes.integration.agent import HermesAgent

store      = GraphStore("./my_graph")
classifier = PolyHierClassifier(store, KeywordDecisionModel(), MockLLM())
agent      = HermesAgent(classifier)

reply = agent.chat("Which films explore redemption?", session_id="s1")
```

**Jack-in** — patch an existing client object in place; the caller is unaware:

```python
from src.agents.hermes.integration.agent import patch_hermes_client

patch_hermes_client(your_existing_hermes_client, classifier)
# your_existing_hermes_client.chat() now runs polyhier transparently
```

### Proxy (transparent HTTP layer)

Polyhier runs as a FastAPI service between the caller and the LLM API. No agent code changes — just point `BASE_URL` at the proxy.

```python
import uvicorn
from src.agents.hermes.proxy.server import build_app

app = build_app(classifier, upstream_url="http://your-hermes-host:8000")
uvicorn.run(app, host="0.0.0.0", port=9000)
```

The proxy intercepts `POST /v1/chat/completions`, injects retrieved context, forwards to Hermes, stores the reply, and returns the response unchanged.

---

## Supported Agents

| Agent | Integration | Proxy | Guide |
|-------|-------------|-------|-------|
| Hermes | `HermesAgent` / `patch_hermes_client` | `POST /v1/chat/completions` | [docs/HERMES.md](docs/HERMES.md) |
| Pi | `PiAgent` / `patch_pi_client` | `POST /v1/chat` | [docs/PI.md](docs/PI.md) |

Hermes uses the OpenAI-compatible wire format and supports a system role; context is appended to the system message. Pi uses a different wire format and has no system role; context is injected as a synthetic `[CONTEXT]` user+assistant pair at the head of the conversation.

---

## Swapping the LLM Classifier

The `MockLLM` in `src/mock_llm/client.py` implements a `.classify(text, hierarchies) → dict` interface. Replace it with any object exposing the same method to use a real model:

```python
class MyRealLLM:
    def classify(self, text: str, hierarchies: list[str]) -> dict[str, str]:
        # call OpenAI / Anthropic / local model
        # return {"genre": "genre_scifi", "theme": "theme_identity", …}
        ...

classifier = PolyHierClassifier(store, KeywordDecisionModel(), MyRealLLM())
```

---

## Extending the Decision Model

Subclass `DecisionModel` to control when and what polyhier retrieves. See [docs/DECISION_MODEL.md](docs/DECISION_MODEL.md) for a full guide including a `LowBudgetDecisionModel` example that fires retrieval when the token budget drops below a threshold.

---

## Further Reading

- [AGENTS.md](AGENTS.md) — agent-facing quickstart and file index by task
- [ARCHITECTURE.md](ARCHITECTURE.md) — internals: data flow, schema, threading model, component table
- [docs/HERMES.md](docs/HERMES.md) — Hermes wire format, integration, proxy
- [docs/PI.md](docs/PI.md) — Pi wire format, integration, proxy
- [docs/DECISION_MODEL.md](docs/DECISION_MODEL.md) — custom decision models
- [relatedb.ai](https://relatedb.ai) — relate documentation

---

## License

MIT
