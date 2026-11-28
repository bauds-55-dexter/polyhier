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

## Status

> **Development begins 2025-11-29.**

This repository is currently empty. Architecture, schema design, and initial implementation are forthcoming. Watch this repository for updates.

---

## License

TBD
