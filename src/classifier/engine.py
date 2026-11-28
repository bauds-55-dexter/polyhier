"""
Poly-hierarchical classifier engine.

Responsibilities
----------------
1. Accept a new context entry (message text + role + session)
2. Classify it via the LLM/mock and store it in the graph
3. On retrieval trigger: query the graph and return compressed context blocks
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any

from ..store.graph import GraphStore, ContextEntry
from .decision import DecisionModel, RetrievalDecision


@dataclass
class ClassifyResult:
    tags: dict[str, str]           # hierarchy → node_id
    retrieved: list[dict]          # entries retrieved from graph
    decision: RetrievalDecision
    entry_id: str


class PolyHierClassifier:
    """
    Core engine: classify → store → retrieve.

    Parameters
    ----------
    store       : relate-db backed GraphStore
    decision    : model that decides whether to retrieve and which hierarchies
    llm         : callable(messages) → dict  – the classification LLM (or mock)
    hierarchies : list of hierarchy names to initialise on first use
    """

    def __init__(
        self,
        store: GraphStore,
        decision: DecisionModel,
        llm: "Any",                    # MockLLM or real client
        hierarchies: list[str] | None = None,
    ):
        self.store = store
        self.decision = decision
        self.llm = llm
        self._hierarchies = hierarchies or ["genre", "era", "director", "theme"]
        self._seq: dict[str, int] = {}   # session_id → current seq

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest(
        self,
        text: str,
        session_id: str,
        role: str = "user",
        extra_state: dict | None = None,
    ) -> ClassifyResult:
        """
        Ingest a new message:
        1. Ask LLM to classify it into hierarchies
        2. Persist to graph
        3. Run decision model; retrieve if triggered
        """
        seq = self._next_seq(session_id)
        entry_id = self._make_id(session_id, seq)

        # 1. Classify
        tags = self.llm.classify(text, self._hierarchies)

        # 2. Persist
        entry = ContextEntry(
            id=entry_id,
            text=text,
            session_id=session_id,
            seq=seq,
            role=role,
            tags=tags,
        )
        self.store.store_entry(entry)

        # 3. Retrieve
        state = {"message": text, "session_id": session_id, **(extra_state or {})}
        decision = self.decision.decide(state)
        retrieved: list[dict] = []
        if decision.should_retrieve:
            retrieved = self.store.search(
                hierarchies=decision.hierarchies,
                node_ids=decision.node_ids,
                session_id=None,     # cross-session retrieval
                limit=10,
            )

        return ClassifyResult(
            tags=tags,
            retrieved=retrieved,
            decision=decision,
            entry_id=entry_id,
        )

    def get_context_window(self, session_id: str, limit: int = 20) -> list[dict]:
        """Return the most recent in-session entries (oldest first)."""
        return self.store.get_session_entries(session_id, limit=limit)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _next_seq(self, session_id: str) -> int:
        self._seq[session_id] = self._seq.get(session_id, 0) + 1
        return self._seq[session_id]

    @staticmethod
    def _make_id(session_id: str, seq: int) -> str:
        raw = f"{session_id}:{seq}:{time.time()}"
        return hashlib.sha1(raw.encode()).hexdigest()[:16]
