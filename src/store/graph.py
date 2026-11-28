"""
Relate-db backed poly-hierarchical graph store.

Schema
------
(:HierarchyRoot {name})
  -[:HAS_LEVEL]->
(:HierarchyNode {id, label, hierarchy, depth})
  -[:PARENT_OF]->
(:HierarchyNode ...)

(:ContextEntry {id, text, session_id, seq, role, created_at})
  -[:TAGGED]->
(:HierarchyNode ...)

Relate is an embedded, file-backed Cypher graph database.
One writer connection is owned by a dedicated thread to satisfy relate's
thread-affine connection rule.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import relate


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ClassificationNode:
    hierarchy: str
    label: str
    id: str
    depth: int = 0
    parent_id: str | None = None


@dataclass
class ContextEntry:
    id: str
    text: str
    session_id: str
    seq: int
    role: str                          # "user" | "assistant" | "tool"
    tags: dict[str, str] = field(default_factory=dict)   # hierarchy → node_id
    created_at: int = field(default_factory=lambda: int(time.time() * 1000))


# ---------------------------------------------------------------------------
# Schema Cypher (idempotent)
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE CONSTRAINT IF NOT EXISTS FOR (h:HierarchyRoot) REQUIRE h.name IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (n:HierarchyNode) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT IF NOT EXISTS FOR (e:ContextEntry) REQUIRE e.id IS UNIQUE;
CREATE INDEX IF NOT EXISTS FOR (e:ContextEntry) ON (e.session_id, e.seq);
CREATE INDEX IF NOT EXISTS FOR (n:HierarchyNode) ON (n.hierarchy, n.label);
"""

# ---------------------------------------------------------------------------
# GraphStore
# ---------------------------------------------------------------------------

class GraphStore:
    """
    Embedded relate-db graph store.

    Thread safety: relate connections are thread-affine (one thread only).
    All writes go through a single-threaded ThreadPoolExecutor.
    Read-only lookups open a separate read-only connection on the calling thread.
    """

    def __init__(self, path: str = "./polyhier_graph"):
        self._path = path
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="relate-writer")
        self._conn: relate.Connection = self._executor.submit(self._open_writer).result()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _open_writer(self) -> relate.Connection:
        conn = relate.connect(self._path)
        # Apply schema; each statement is separated by ;
        for stmt in _SCHEMA.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                conn.execute(stmt)
        return conn

    def close(self) -> None:
        self._executor.submit(self._conn.close).result()
        self._executor.shutdown(wait=True)

    def __enter__(self) -> "GraphStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Writers (run on the dedicated executor thread)
    # ------------------------------------------------------------------

    def _write(self, stmt: str, params: dict | None = None) -> list[dict]:
        def _run():
            cur = self._conn.execute(stmt, params or {})
            return [dict(row) for row in cur.fetchall()]
        return self._executor.submit(_run).result()

    # ------------------------------------------------------------------
    # Hierarchy management
    # ------------------------------------------------------------------

    def ensure_hierarchy(self, name: str) -> None:
        self._write(
            "MERGE (:HierarchyRoot {name: $name})",
            {"name": name},
        )

    def add_node(self, node: ClassificationNode) -> None:
        self._write(
            """
            MERGE (n:HierarchyNode {id: $id})
            ON CREATE SET n.label = $label,
                          n.hierarchy = $hierarchy,
                          n.depth = $depth
            """,
            {"id": node.id, "label": node.label,
             "hierarchy": node.hierarchy, "depth": node.depth},
        )
        if node.parent_id:
            self._write(
                """
                MATCH (parent:HierarchyNode {id: $pid})
                MATCH (child:HierarchyNode  {id: $cid})
                MERGE (parent)-[:PARENT_OF]->(child)
                """,
                {"pid": node.parent_id, "cid": node.id},
            )
        else:
            # Link to root
            self._write(
                """
                MATCH (root:HierarchyRoot {name: $hierarchy})
                MATCH (node:HierarchyNode {id: $id})
                MERGE (root)-[:HAS_LEVEL]->(node)
                """,
                {"hierarchy": node.hierarchy, "id": node.id},
            )

    def add_nodes_bulk(self, nodes: list[ClassificationNode]) -> None:
        for node in nodes:
            self.add_node(node)

    # ------------------------------------------------------------------
    # Context storage
    # ------------------------------------------------------------------

    def store_entry(self, entry: ContextEntry) -> None:
        """Write one context entry and tag it under its classification nodes."""
        self._write(
            """
            MERGE (e:ContextEntry {id: $id})
            ON CREATE SET e.text       = $text,
                          e.session_id = $session_id,
                          e.seq        = $seq,
                          e.role       = $role,
                          e.created_at = $created_at
            """,
            {
                "id": entry.id,
                "text": entry.text,
                "session_id": entry.session_id,
                "seq": entry.seq,
                "role": entry.role,
                "created_at": entry.created_at,
            },
        )
        for _hierarchy, node_id in entry.tags.items():
            self._write(
                """
                MATCH (e:ContextEntry {id: $eid})
                MATCH (n:HierarchyNode {id: $nid})
                MERGE (e)-[:TAGGED]->(n)
                """,
                {"eid": entry.id, "nid": node_id},
            )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def _read(self, stmt: str, params: dict | None = None) -> list[dict]:
        """Open a fresh read-only connection on the calling thread for each read."""
        with relate.connect(self._path, read_only=True) as conn:
            cur = conn.execute(stmt, params or {})
            return [dict(row) for row in cur.fetchall()]

    def search(
        self,
        hierarchies: list[str],
        node_ids: list[str],
        session_id: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        """
        Return context entries that are TAGGED to any of the given node_ids,
        filtered by optional session_id, ordered by recency (seq desc).
        """
        session_filter = "AND e.session_id = $session_id" if session_id else ""
        rows = self._read(
            f"""
            MATCH (e:ContextEntry)-[:TAGGED]->(n:HierarchyNode)
            WHERE n.id IN $node_ids
              AND n.hierarchy IN $hierarchies
              {session_filter}
            WITH DISTINCT e
            ORDER BY e.seq DESC
            LIMIT $limit
            RETURN e.id        AS id,
                   e.text      AS text,
                   e.session_id AS session_id,
                   e.seq        AS seq,
                   e.role       AS role,
                   e.created_at AS created_at
            """,
            {
                "node_ids": node_ids,
                "hierarchies": hierarchies,
                "session_id": session_id or "",
                "limit": limit,
            },
        )
        return rows

    def get_session_entries(self, session_id: str, limit: int = 50) -> list[dict]:
        """Return the most recent entries for a session, ordered oldest-first."""
        rows = self._read(
            """
            MATCH (e:ContextEntry {session_id: $session_id})
            WITH e ORDER BY e.seq DESC LIMIT $limit
            RETURN e.id AS id, e.text AS text, e.role AS role,
                   e.seq AS seq, e.created_at AS created_at
            ORDER BY e.seq ASC
            """,
            {"session_id": session_id, "limit": limit},
        )
        return rows

    def count_entries(self, session_id: str | None = None) -> int:
        if session_id:
            rows = self._read(
                "MATCH (e:ContextEntry {session_id: $sid}) RETURN count(e) AS n",
                {"sid": session_id},
            )
        else:
            rows = self._read("MATCH (e:ContextEntry) RETURN count(e) AS n")
        return rows[0]["n"] if rows else 0
