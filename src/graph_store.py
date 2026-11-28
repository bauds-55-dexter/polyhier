"""
Neo4j/Relate storage adapter for poly-hierarchical classification.
Uses a graph database to store classification hierarchies as nodes and edges.
"""
from typing import Any
from neo4j import GraphDatabase, Driver
import os


class GraphStore:
    """
    Neo4j-backed graph storage for poly-hierarchical classification.
    Each classification hierarchy is a tree rooted at a root node.
    """

    def __init__(self, uri: str | None = None, user: str | None = None, password: str | None = None):
        """Initialize connection to Neo4j database."""
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "password")
        self.driver: Driver | None = None

    def connect(self) -> None:
        """Establish connection to Neo4j."""
        if self.driver is None:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            # Test connection
            try:
                with self.driver.session() as session:
                    session.run("RETURN 1")
            except Exception as e:
                raise ConnectionError(f"Failed to connect to Neo4j at {self.uri}: {e}")

    def close(self) -> None:
        """Close connection to Neo4j."""
        if self.driver:
            self.driver.close()
            self.driver = None

    def create_hierarchy(self, hierarchy_name: str, root_label: str = "ROOT") -> None:
        """Create a new classification hierarchy with a root node."""
        self.connect()
        with self.driver.session() as session:
            session.run(
                """
                MERGE (r:`ROOT` {name: $root_label})
                ON CREATE SET r:`Hierarchy`, r.hierarchy_name = $hierarchy_name
                """,
                hierarchy_name=hierarchy_name,
                root_label=root_label,
            )

    def add_node(self, hierarchy_name: str, node_label: str, node_id: str, parent_label: str | None = None) -> None:
        """Add a node to a hierarchy. Optionally link to parent."""
        self.connect()
        with self.driver.session() as session:
            # Create or merge the node
            session.run(
                """
                MERGE (n:`Classification` {id: $node_id})
                ON CREATE SET n.label = $node_label, n.hierarchy = $hierarchy_name
                """,
                node_id=node_id,
                node_label=node_label,
                hierarchy_name=hierarchy_name,
            )

            # Link to parent if provided
            if parent_label:
                session.run(
                    """
                    MATCH (parent:`Classification` {label: $parent_label, hierarchy: $hierarchy_name})
                    MATCH (child:`Classification` {id: $node_id})
                    MERGE (parent)-[:PARENT_OF]->(child)
                    """,
                    parent_label=parent_label,
                    node_id=node_id,
                    hierarchy_name=hierarchy_name,
                )

    def add_entry(self, entry_id: str, hierarchies: list[str], labels: list[str]) -> None:
        """
        Link an entry (document, context item) to classification nodes.
        
        Args:
            entry_id: Unique ID for the entry
            hierarchies: List of hierarchy names to classify under
            labels: Labels for each hierarchy (same order as hierarchies)
        """
        self.connect()
        with self.driver.session() as session:
            # Create entry node
            session.run(
                """
                MERGE (e:`Entry` {id: $entry_id})
                ON CREATE SET e.created_at = timestamp()
                """,
                entry_id=entry_id,
            )

            # Link to each classification node
            for hierarchy, label in zip(hierarchies, labels):
                session.run(
                    """
                    MATCH (e:`Entry` {id: $entry_id})
                    MATCH (c:`Classification` {id: $label})
                    MERGE (e)-[:HAS_CLASSIFICATION]->(c)
                    """,
                    entry_id=entry_id,
                    label=label,
                    hierarchy=hierarchy,
                )

    def search(self, hierarchies: list[str], query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Search for entries matching the query within specified hierarchies.
        
        This is a mock implementation that would be replaced with a real
        embedding-based search in production. For now, it returns entries
        classified under the matching labels.
        """
        self.connect()
        with self.driver.session() as session:
            # For demo: return entries classified under the requested hierarchies
            result = session.run(
                """
                MATCH (e:`Entry`)-[:HAS_CLASSIFICATION]->(c:`Classification`)
                WHERE c.hierarchy IN $hierarchies
                WITH DISTINCT e
                RETURN e.id AS entry_id, e.created_at AS created_at
                LIMIT $top_k
                """,
                hierarchies=hierarchies,
                top_k=top_k,
            )
            return [dict(record) for record in result]

    def get_hierarchy_tree(self, hierarchy_name: str) -> dict[str, Any]:
        """Get the full tree structure of a hierarchy."""
        self.connect()
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (r:`Classification` {hierarchy: $hierarchy_name})
                WITH r
                OPTIONAL MATCH path = (r)-[:PARENT_OF*0..]->(c:`Classification`)
                WHERE length(path) <= 3
                WITH r, collect(path) as paths
                RETURN r.label as root, paths
                """,
                hierarchy_name=hierarchy_name,
            )
            record = result.single()
            return {"root": record["root"], "paths": [self._path_to_dict(p) for p in record["paths"]]} if record else {}

    def _path_to_dict(self, path: Any) -> dict[str, Any]:
        """Convert Neo4j Path to dict for serialization."""
        nodes = [dict(node) for node in path.nodes]
        relationships = [dict(rel) for rel in path.relationships]
        return {"nodes": nodes, "relationships": relationships}