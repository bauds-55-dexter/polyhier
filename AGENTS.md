# AGENTS.md — polyhier quick reference

## What is polyhier?

polyhier gives language-model agents infinite effective context by classifying every message into a set of overlapping hierarchies (genre, theme, topic, tone, …) and storing the result as a graph node in **[relate](https://relatedb.ai)**, an open-source embedded Cypher graph database that runs inside your process with no server or signup required. When a new message arrives, a decision model checks whether prior context is relevant; if it is, matching nodes are retrieved from the graph and injected into the next prompt. No vector database, no external service — just a directory on disk.

---

## Quick start

```bash
pip install relate-db fastapi uvicorn httpx
python main.py
```

---

## Core loop (plain text)

1. A user message arrives.
2. `PolyHierClassifier.ingest()` sends it to `MockLLM.classify()`, which returns a set of hierarchy → node mappings (e.g. `{"genre": "scifi", "theme": "identity"}`).
3. `GraphStore.store_entry()` writes a `ContextEntry` node and creates `TAGGED` edges to the matching `HierarchyNode` nodes.
4. `DecisionModel.decide()` examines the current state (message, session, token budget) and decides whether retrieval should happen.
5. If retrieval is triggered, `GraphStore.search()` returns prior entries that share the same hierarchy nodes.
6. Those entries are injected into the prompt before the LLM call.
7. The assistant reply is classified and stored the same way.

---

## Graph schema

| Node label | Key properties |
|---|---|
| `HierarchyRoot` | `name` |
| `HierarchyNode` | `id`, `label`, `hierarchy`, `depth` |
| `ContextEntry` | `id`, `text`, `session_id`, `seq`, `role`, `created_at` |

| Relationship | Meaning |
|---|---|
| `(ContextEntry)-[:TAGGED]->(HierarchyNode)` | entry belongs to this classification node |
| `(HierarchyNode)-[:PARENT_OF]->(HierarchyNode)` | hierarchy tree edge |

---

## Integration modes

| Mode | How it works | Agent code changes? |
|---|---|---|
| **Fork / jack-in** (Integration) | Wrap or patch the agent's internal HTTP call. `HermesAgent` / `PiAgent` subclass the call loop; `patch_hermes_client` / `patch_pi_client` mutate an existing client object in place. | Yes — you call polyhier's wrapper or patcher. |
| **Proxy** | A FastAPI server sits in front of the upstream LLM endpoint, intercepts every `/v1/chat/completions` (Hermes) or `/v1/chat` (Pi) call, runs classification + injection, then forwards to upstream. | No — just change `BASE_URL`. |

---

## Which file to read first

| Goal | File(s) |
|---|---|
| Store and retrieve context | `src/store/graph.py` |
| Plug into Hermes (fork/jack-in) | `src/agents/hermes/integration/agent.py` |
| Plug into Pi (fork/jack-in) | `src/agents/pi/integration/agent.py` |
| Swap the LLM classifier | `src/mock_llm/client.py`, `src/classifier/decision.py` |
| Run the Hermes proxy | `src/agents/hermes/proxy/server.py` |
| Run the Pi proxy | `src/agents/pi/proxy/server.py` |

---

## [relate](https://relatedb.ai) notes

- **Embedded** — no server process to start. The database is a directory on disk.
- **Concurrency** — multiple read-only connections can open simultaneously alongside a single writer. The writer is pinned to one thread via `ThreadPoolExecutor(max_workers=1)`.
