# polyhier

**polyhier** is a context augmentation plugin for AI agents that retrieves relevant historical context through searches over a poly-hierarchical classification structure, guided by a decision model.

---

## Overview

Large language model agents operating in long sessions are fundamentally constrained by context window limits. As sessions grow, compaction mechanisms discard older content to make room for new input — and with it, decisions made, constraints established, domain knowledge exchanged, and intermediate reasoning steps. The agent effectively forgets. Output quality degrades, continuity breaks, and the user must re-explain what should already be known.

**polyhier** addresses this by maintaining a persistent, structured store of context history that the agent can query at any point in a session. Rather than a flat log or a single-axis taxonomy, context entries are organized across a poly-hierarchical structure — meaning each entry can belong to multiple classification hierarchies simultaneously (e.g. by topic, by task, by entity, by temporal scope). A decision model determines when and what to retrieve, surfacing the right prior context at the right moment without flooding the agent's active window.

---

## The Problem

Standard compaction strategies — sliding windows, summarization, truncation — share a common failure mode: they treat recency as a proxy for relevance. Older context is dropped or compressed regardless of whether it is still load-bearing for the current task. The result:

- **Missing constraints**: requirements or boundaries established early in a session are no longer visible.
- **Broken continuity**: the agent loses track of decisions already made, leading to contradictions or repeated work.
- **Degraded output quality**: without access to the full reasoning history, responses become shallower, less precise, and less coherent over time.
- **User burden**: the human is forced to re-supply context the system should have retained.

This is not a problem that better summarization fully solves. Compression is lossy by design. What survives a summary is shaped by the summarizer's heuristics, not by what turns out to matter later.

---

## The Solution

polyhier keeps context alive by making it retrievable rather than resident. Instead of holding everything in the active window, it indexes context into a structured store and retrieves only what is relevant to the current state of the conversation.

The poly-hierarchical classification model is central to this. Each context entry is tagged across multiple independent classification axes, enabling retrieval that is precise even when queries are broad. A decision model — operating over the current agent state, task type, and conversation trajectory — determines retrieval timing and scope, so the agent is not burdened with managing memory explicitly.

**Key properties:**

- **Persistence across compaction**: context that leaves the active window is not lost — it is indexed and remains queryable for the full duration of the session.
- **Multi-axis classification**: entries are classified along multiple hierarchies simultaneously, enabling retrieval by topic, task, entity, recency, or any combination.
- **Decision-model-driven retrieval**: the plugin decides when to fetch and what to surface, reducing noise and keeping the active context focused.
- **Lossless fidelity**: retrieved context is the original content, not a compressed approximation. Details that matter are present in full.

---

## Utility

The practical effect is that agents operating over long sessions behave as though they have access to their full history, without the cost of carrying it all in the active window.

- Sessions that previously degraded after a few thousand tokens maintain coherence over tens of thousands.
- Decisions, constraints, and domain knowledge established early remain accessible throughout.
- The agent produces output that reflects the complete history of the task, not just the recent slice.
- Users spend less time re-explaining and correcting, and more time on the actual work.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Poly-Hierarchical Classifier                         │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐      ┌─────────────────┐      ┌──────────────────┐      │
│  │   Decision      │─────▶│   Graph Store   │─────▶│    LLM/Mock      │      │
│  │    Model        │      │   (Neo4j)       │      │    Integration   │      │
│  └─────────────────┘      └─────────────────┘      └──────────────────┘      │
│         │                        │                        │                 │
│         │                        ▼                        │                 │
│         │              ┌─────────────────┐                │                 │
│         │              │  Classification │                │                 │
│         │              │   Hierarchies   │                │                 │
│         │              │ (genre, era,    │                │                 │
│         │              │  director,      │                │                 │
│         │              │  actor, theme)  │                │                 │
│         │              └─────────────────┘                │                 │
│         │                        │                        │                 │
│         ▼                        ▼                        ▼                 │
│  ┌─────────────────┐      ┌─────────────────┐      ┌──────────────────┐      │
│  │  Task-driven    │      │  Poly-hierarchical │   │   API-compatible │      │
│  │   Retrieval     │      │   Graph Storage │      │  Hot-swap Model  │      │
│  └─────────────────┘      └─────────────────┘      └──────────────────┘      │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Components

| Component | File | Description |
|-----------|------|-------------|
| Decision Model | `src/decision_model.py` | Determines when and what to retrieve |
| Poly-Hierarchical Classifier | `src/classifier.py` | Orchestrates decision + storage + retrieval |
| Graph Store | `src/graph_store.py` | Neo4j-backed storage for classification trees |
| Mock LLM | `src/mock_llm.py` | Simulates LLM interactions for testing |
| Movie Classifier | `src/examples/movie_classifier.py` | End-to-end demo with movie data |

## Current Status

✅ **Prototype complete (2025-11-28)**

The end-to-end poly-hierarchical classifier is fully functional:

- **Decision Model**: Simple keyword-based model with extensibility for real LLM-based decisions
- **Graph Storage**: Neo4j 5.24 with poly-hierarchical classification trees
- **Classification**: Movies classified across 5 hierarchies (genre, era, director, actor, theme)
- **Retrieval**: Works with mock LLM; designed for easy hot-swap to production model
- **Hot-swap Ready**: `MockLLMClient` interface matches production LLM API patterns

### Running the Demo

```bash
# Start Neo4j (or use existing instance)
/tmp/neo4j-community-5.24.0/bin/neo4j start

# Run the demo
cd ~/polyhier && source venv/bin/activate
python main.py
```

### Next Steps (Starting 2025-11-29)

- Replace `SimpleKeywordDecisionModel` with real decision model (prompt-based or fine-tuned)
- Add vector embeddings for semantic search (via Neo4j vector index or external)
- Implement actual LLM integration (OpenAI, Anthropic, etc.)
- Add context window management for agent sessions

---

## License

MIT

---

## Project Structure

```
polyhier/
├── src/
│   ├── __init__.py
│   ├── decision_model.py        # Interface and base class for decision models
│   ├── classifier.py            # Poly-hierarchical classifier core
│   ├── graph_store.py           # Neo4j/Relate storage adapter
│   ├── mock_llm.py              # Mock LLM for testing
│   └── examples/
│         └── movie_classifier.py
├── tests/
│   └── test_classifier.py
├── data/
│   └── movie_dataset.json
├── config/
│   └── config.yaml
├── main.py                      # Entry point
├── requirements.txt
└── README.md
```
