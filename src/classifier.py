"""
Poly-hierarchical classifier core.
Manages the interaction between decision model, graph store, and LLM.
"""
from typing import Any
from .decision_model import DecisionModel
from .graph_store import GraphStore


class PolyHierarchicalClassifier:
    """
    Core classifier that orchestrates:
    1. Decision model triggers retrieval
    2. Graph store searches across hierarchies
    3. Results returned for context augmentation
    """

    def __init__(self, decision_model: DecisionModel, graph_store: GraphStore):
        """
        Args:
            decision_model: Model that decides when and what to retrieve
            graph_store: Graph database backend for classification storage
        """
        self.decision_model = decision_model
        self.graph_store = graph_store

    def process(self, current_state: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Process a state and return retrieved context if trigger conditions met.

        Args:
            current_state: Dict containing 'task_description' and other context

        Returns:
            List of retrieved entries matching the decision model's query
        """
        # 1. Check if retrieval should be triggered
        if not self.decision_model.should_retrieve(current_state):
            return []

        # 2. Get query and target hierarchies from decision model
        query = self.decision_model.get_query(current_state)
        hierarchies = self.decision_model.select_hierarchies(current_state)

        # 3. Search graph store
        results = self.graph_store.search(hierarchies, query)

        # 4. Enhance results with additional metadata if needed
        return self._enhance_results(results, query, hierarchies)

    def _enhance_results(
        self, results: list[dict[str, Any]], query: str, hierarchies: list[str]
    ) -> list[dict[str, Any]]:
        """Add metadata to results for context augmentation."""
        return [
            {
                "entry_id": r.get("entry_id"),
                "relevance_reason": f"Matched hierarchies: {', '.join(hierarchies)}",
                "query_used": query,
                "searched_hierarchies": hierarchies,
                "raw_data": r,
            }
            for r in results
        ]

    def classify_entry(self, entry_id: str, hierarchies: list[str], labels: list[str]) -> None:
        """
        Manually classify an entry into the graph.
        
        Args:
            entry_id: Unique ID for the entry
            hierarchies: List of hierarchy names
            labels: Classification labels for each hierarchy
        """
        self.graph_store.add_entry(entry_id, hierarchies, labels)

    def get_hierarchy_structure(self, hierarchy_name: str) -> dict[str, Any]:
        """Get the tree structure of a hierarchy for inspection."""
        return self.graph_store.get_hierarchy_tree(hierarchy_name)