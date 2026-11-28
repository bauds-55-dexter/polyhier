"""
Decision model: determines whether retrieval should fire and which
hierarchies to search, given the current conversation state.

Plug in any implementation — keyword match, an LLM call, an embedding
cosine threshold, or a fine-tuned classifier — by subclassing DecisionModel.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class RetrievalDecision:
    should_retrieve: bool
    hierarchies: list[str]        # e.g. ["genre", "theme"]
    node_ids: list[str]           # matching HierarchyNode.id values to pass to search
    reason: str = ""


class DecisionModel(ABC):
    @abstractmethod
    def decide(self, state: dict[str, Any]) -> RetrievalDecision:
        """
        Given the current agent state, return a RetrievalDecision.

        state keys (all optional):
          - "message"       : str   – latest user/assistant message
          - "session_id"    : str
          - "history_len"   : int   – number of messages already in-window
          - "token_budget"  : int   – remaining tokens before compaction
        """


# ---------------------------------------------------------------------------
# Keyword-based decision model — no LLM required, fully deterministic
# ---------------------------------------------------------------------------

# Maps hierarchy name → keyword list.  Any keyword hit selects the hierarchy
# and resolves to the corresponding HierarchyNode id prefix.
_MOVIE_KEYWORDS: dict[str, dict[str, str]] = {
    # hierarchy → { keyword_in_text: node_id }
    "genre": {
        "sci-fi": "genre_scifi", "scifi": "genre_scifi",
        "drama": "genre_drama",
        "action": "genre_action",
        "thriller": "genre_thriller",
        "crime": "genre_crime",
        "comedy": "genre_comedy",
        "horror": "genre_horror",
        "animation": "genre_animation",
    },
    "era": {
        "1990s": "era_1990s", "90s": "era_1990s",
        "2000s": "era_2000s", "00s": "era_2000s",
        "2010s": "era_2010s", "10s": "era_2010s",
        "2020s": "era_2020s", "20s": "era_2020s",
        "classic": "era_1990s",
        "modern": "era_2010s",
    },
    "director": {
        "nolan": "dir_nolan",
        "tarantino": "dir_tarantino",
        "wachowski": "dir_wachowski",
        "villeneuve": "dir_villeneuve",
        "darabont": "dir_darabont",
    },
    "theme": {
        "redemption": "theme_redemption",
        "dystopia": "theme_dystopia",
        "hope": "theme_hope",
        "love": "theme_love",
        "survival": "theme_survival",
        "identity": "theme_identity",
        "reality": "theme_reality",
        "time": "theme_time",
        "rebellion": "theme_rebellion",
    },
}


class KeywordDecisionModel(DecisionModel):
    """
    Stateless keyword-based decision model.
    Checks the latest message for known keywords and builds a RetrievalDecision.
    """

    def __init__(self, keyword_map: dict[str, dict[str, str]] | None = None):
        self._map = keyword_map or _MOVIE_KEYWORDS

    def decide(self, state: dict[str, Any]) -> RetrievalDecision:
        message = (state.get("message") or "").lower()
        matched_hierarchies: list[str] = []
        matched_nodes: list[str] = []

        for hierarchy, kw_map in self._map.items():
            for keyword, node_id in kw_map.items():
                if keyword in message:
                    if hierarchy not in matched_hierarchies:
                        matched_hierarchies.append(hierarchy)
                    if node_id not in matched_nodes:
                        matched_nodes.append(node_id)

        should = bool(matched_hierarchies)
        return RetrievalDecision(
            should_retrieve=should,
            hierarchies=matched_hierarchies,
            node_ids=matched_nodes,
            reason=f"Keyword hits → hierarchies: {matched_hierarchies}",
        )
