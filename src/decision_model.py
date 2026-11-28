"""
Decision model interface for poly-hierarchical classification.
Determines when and what to retrieve based on current state.
"""
from abc import ABC, abstractmethod
from typing import Any


class DecisionModel(ABC):
    """Abstract decision model that decides what context to retrieve."""

    @abstractmethod
    def should_retrieve(self, current_state: dict[str, Any]) -> bool:
        """Determine if retrieval should be triggered based on current state."""
        pass

    @abstractmethod
    def get_query(self, current_state: dict[str, Any]) -> str:
        """Generate a retrieval query from current state."""
        pass

    @abstractmethod
    def select_hierarchies(self, current_state: dict[str, Any]) -> list[str]:
        """Select which hierarchies to search."""
        pass


class SimpleKeywordDecisionModel(DecisionModel):
    """
    Simple keyword-based decision model for testing.
    Queries based on detected keywords in the current task description.
    """

    def __init__(self):
        # Define keyword mappings to hierarchies
        self.hierarchy_keywords = {
            "genre": ["drama", "comedy", "action", "scifi", "horror", "thriller", "romance", "animation"],
            "era": ["1990s", "2000s", "2010s", "2020s", "classic", "modern"],
            "director": ["nolan", "spielberg", "tarantino", "kubrick", "spielberg", " Scorsese"],
            "actor": ["cage", "depp", "pn", "lawrence", "cruise"],
            "theme": ["love", "revenge", "redemption", "dystopia", "comedy", "tragedy"],
        }

    def should_retrieve(self, current_state: dict[str, Any]) -> bool:
        """Trigger retrieval if there's a task description with potential keywords."""
        desc = current_state.get("task_description", "")
        if not desc:
            return False
        # Check if any hierarchy keywords appear in the description
        for keywords in self.hierarchy_keywords.values():
            if any(kw in desc.lower() for kw in keywords):
                return True
        return False

    def get_query(self, current_state: dict[str, Any]) -> str:
        """Extract relevant query from current state."""
        desc = current_state.get("task_description", "")
        return desc

    def select_hierarchies(self, current_state: dict[str, Any]) -> list[str]:
        """Select hierarchies based on keywords in task description."""
        desc = current_state.get("task_description", "").lower()
        selected = []
        for hierarchy, keywords in self.hierarchy_keywords.items():
            if any(kw in desc for kw in keywords):
                selected.append(hierarchy)
        return selected if selected else ["genre"]  # Default fallback


class MockDecisionModel(DecisionModel):
    """
    Deterministic mock decision model for testing.
    Returns predictable responses for controlled testing.
    """

    def __init__(self, retrieve_pattern: list[dict[str, Any]] | None = None):
        """
        Args:
            retrieve_pattern: List of decisions to return in sequence.
                              Each dict has: 'should_retrieve', 'query', 'hierarchies'
        """
        self.retrieve_pattern = retrieve_pattern or []
        self.call_count = 0

    def should_retrieve(self, current_state: dict[str, Any]) -> bool:
        if self.call_count < len(self.retrieve_pattern):
            result = self.retrieve_pattern[self.call_count].get("should_retrieve", False)
        else:
            result = False
        self.call_count += 1
        return result

    def get_query(self, current_state: dict[str, Any]) -> str:
        if self.call_count <= len(self.retrieve_pattern):
            return self.retrieve_pattern[self.call_count - 1].get("query", "")
        return ""

    def select_hierarchies(self, current_state: dict[str, Any]) -> list[str]:
        if self.call_count <= len(self.retrieve_pattern):
            return self.retrieve_pattern[self.call_count - 1].get("hierarchies", [])
        return ["genre"]