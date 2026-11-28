# ARCHITECTURE.md — polyhier internals

## Data flow

```
user message
     │
     ▼
PolyHierClassifier.ingest()
     │
     ▼
MockLLM.classify()
     │  returns hierarchy → node_id mappings
     ▼
GraphStore.store_entry()
     │  writes ContextEntry node + TAGGED edges
     ▼
DecisionModel.decide()
     │  returns RetrievalDecision
     ▼
GraphStore.search()   ← (skipped if should_retrieve=False)
     │  returns matching ContextEntry list
     ▼
context injected into prompt
     │
     ▼
LLM call  (Hermes / Pi / other)
     │
     ▼
store assistant reply  →  GraphStore.store_entry()
```

---

## Component table

| Component | File | Responsibility |
|---|---|---|
| `GraphStore` | `src/store/graph.py` | Read/write [relate](https://relatedb.ai) graph; manage nodes and edges |
| `PolyHierClassifier` | `src/classifier/engine.py` | Orchestrate classify → store → decide → search |
| `DecisionModel` (ABC) | `src/classifier/decision.py` | Decide whether and what to retrieve |
| `KeywordDecisionModel` | `src/classifier/decision.py` | Built-in keyword-based decision implementation |
| `MockLLM` | `src/mock_llm/client.py` | Stub LLM classifier; replace with a real one |
| `HermesAgent` | `src/agents/hermes/integration/agent.py` | Fork integration for Hermes |
| `patch_hermes_client` | `src/agents/hermes/integration/agent.py` | Jack-in integration for Hermes |
| Hermes proxy | `src/agents/hermes/proxy/server.py` | FastAPI proxy for Hermes `/v1/chat/completions` |
| `PiAgent` | `src/agents/pi/integration/agent.py` | Fork integration for Pi |
| `patch_pi_client` | `src/agents/pi/integration/agent.py` | Jack-in integration for Pi |
| Pi proxy | `src/agents/pi/proxy/server.py` | FastAPI proxy for Pi `/v1/chat` |

---

## Graph schema (Cypher)

```cypher
// Hierarchy root — one per named hierarchy (genre, theme, topic, …)
CREATE (:HierarchyRoot {name: "genre"})

// Hierarchy node — a single classification bucket
CREATE (:HierarchyNode {
  id:        "genre_scifi",   // globally unique
  label:     "Science Fiction",
  hierarchy: "genre",
  depth:     1                // 0 = root level
})

// Tree structure
CREATE (parent:HierarchyNode)-[:PARENT_OF]->(child:HierarchyNode)

// Context entry — one per stored message
CREATE (:ContextEntry {
  id:         "uuid-...",
  text:       "Tell me about the ship's AI.",
  session_id: "sess-abc",
  seq:        3,              // position in session
  role:       "user",         // "user" | "assistant"
  created_at: "2024-01-01T00:00:00Z"
})

// Classification edge
CREATE (entry:ContextEntry)-[:TAGGED]->(node:HierarchyNode)

// (HAS_LEVEL links HierarchyRoot to depth levels, internal use)
CREATE (root:HierarchyRoot)-[:HAS_LEVEL]->(node:HierarchyNode)
```

---

## [relate](https://relatedb.ai) threading model

- **Connections are thread-affine.** A connection opened on thread A must not be used on thread B.
- **Writer** — `GraphStore` pins all write operations to a single background thread using `ThreadPoolExecutor(max_workers=1)`. Callers `await` or `.result()` on the returned future.
- **Reads** — each read operation opens a fresh `read_only=True` connection on the calling thread and closes it when the read is complete. Multiple threads can read concurrently alongside the single writer.

---

## `ClassifyResult` dataclass

| Field | Type | Description |
|---|---|---|
| `tags` | `dict[str, str]` | hierarchy → node_id for every matched classification |
| `retrieved` | `list[ContextEntry]` | prior entries returned by the search, empty if retrieval skipped |
| `decision` | `RetrievalDecision` | the decision object returned by the decision model |
| `entry_id` | `str` | UUID of the newly stored `ContextEntry` |

---

## `RetrievalDecision` dataclass

| Field | Type | Description |
|---|---|---|
| `should_retrieve` | `bool` | whether to run a graph search at all |
| `hierarchies` | `list[str]` | hierarchy names to search within |
| `node_ids` | `list[str]` | specific `HierarchyNode.id` values to match against |
| `reason` | `str` | human-readable explanation (useful for logging) |

---

## Context injection — Hermes vs Pi

**Hermes** uses the OpenAI-compatible `/v1/chat/completions` format, which supports a `system` role message. Retrieved context is appended to the existing system message under a `## Retrieved context` heading (or a new system message is prepended if none exists).

**Pi** uses its own `/v1/chat` format and has no `system` role. Retrieved context is injected as a synthetic exchange at the head of the message list: a `user` turn containing `[CONTEXT]\n<retrieved text>` followed by an `assistant` turn acknowledging it. This keeps Pi's message structure valid while making prior context available.

---

## Running the proxy as a standalone service

```python
import uvicorn
from src.store.graph import GraphStore
from src.classifier.decision import KeywordDecisionModel
from src.classifier.engine import PolyHierClassifier
from src.mock_llm.client import MockLLM
from src.agents.hermes.proxy.server import build_app

store      = GraphStore("./my_graph")
classifier = PolyHierClassifier(store, KeywordDecisionModel(), MockLLM())
app        = build_app(classifier, upstream_url="http://your-hermes-host:8000")

uvicorn.run(app, host="0.0.0.0", port=9000)
```

For Pi, swap in `src.agents.pi.proxy.server.build_app` and point `upstream_url` at the Pi host.
