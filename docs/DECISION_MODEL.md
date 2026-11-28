# DECISION_MODEL.md — replacing or extending the decision model

## What the decision model does

The decision model sits between classification and retrieval. Given a state dict describing the current message and session, it returns a `RetrievalDecision` that tells `PolyHierClassifier` three things:

1. **Whether** to query the graph at all (`should_retrieve`).
2. **Which hierarchies** to search within (`hierarchies`).
3. **Which specific nodes** to match against (`node_ids`).

This is the main extension point for tuning when and what polyhier retrieves.

---

## `DecisionModel` ABC

```python
from abc import ABC, abstractmethod
from src.classifier.decision import RetrievalDecision

class DecisionModel(ABC):
    @abstractmethod
    def decide(self, state: dict) -> RetrievalDecision:
        ...
```

`decide()` is called once per ingested message. It must be synchronous and return a `RetrievalDecision`.

---

## State dict keys

| Key | Type | Description |
|---|---|---|
| `message` | `str` | The raw user message text |
| `session_id` | `str` | Current session identifier |
| `history_len` | `int` | Number of messages stored in this session so far |
| `token_budget` | `int` | Estimated remaining tokens before the context window is full |

---

## `RetrievalDecision` dataclass

```python
@dataclass
class RetrievalDecision:
    should_retrieve: bool
    hierarchies: list[str]   # e.g. ["genre", "theme"]
    node_ids: list[str]      # e.g. ["genre_scifi", "theme_identity"]
    reason: str = ""         # optional, logged but not sent to the LLM
```

When `should_retrieve=False` the `hierarchies` and `node_ids` fields are ignored; return empty lists.

---

## Built-in `KeywordDecisionModel`

`KeywordDecisionModel` maintains a lookup table mapping keywords to `(hierarchy, node_id)` pairs. When a keyword appears in the message it adds the corresponding hierarchy and node to the retrieval set. If no keyword matches, it returns `should_retrieve=False`.

**Extending it with custom keywords**

```python
from src.classifier.decision import KeywordDecisionModel

model = KeywordDecisionModel()

# Add a keyword → (hierarchy, node_id) mapping
model.add_keyword("starship",  hierarchy="genre",  node_id="genre_scifi")
model.add_keyword("memory",    hierarchy="theme",  node_id="theme_memory")
model.add_keyword("rebellion", hierarchy="theme",  node_id="theme_conflict")
```

Call `add_keyword()` for each term before passing the model to `PolyHierClassifier`. Matching is case-insensitive substring search.

---

## Writing a custom LLM-based decision model

Call your LLM with the message, parse its response into hierarchies and node_ids, and return a `RetrievalDecision`.

```python
from src.classifier.decision import DecisionModel, RetrievalDecision
import json

class LLMDecisionModel(DecisionModel):
    def __init__(self, llm_client):
        self.llm = llm_client

    def decide(self, state: dict) -> RetrievalDecision:
        prompt = (
            f"Given this message: {state['message']!r}\n"
            "Return JSON: {\"retrieve\": bool, \"hierarchies\": [...], \"node_ids\": [...]}"
        )
        raw = self.llm.complete(prompt)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return RetrievalDecision(should_retrieve=False, hierarchies=[], node_ids=[])

        return RetrievalDecision(
            should_retrieve=parsed.get("retrieve", False),
            hierarchies=parsed.get("hierarchies", []),
            node_ids=parsed.get("node_ids", []),
            reason="LLM-based decision",
        )
```

---

## Example: retrieve when the token budget is low

```python
from src.classifier.decision import DecisionModel, RetrievalDecision

class LowBudgetDecisionModel(DecisionModel):
    def decide(self, state):
        budget = state.get("token_budget", 9999)
        if budget < 2000:
            return RetrievalDecision(
                should_retrieve=True,
                hierarchies=["genre", "theme"],
                node_ids=["genre_scifi", "theme_identity"],
                reason=f"Token budget low ({budget}), retrieving broad context",
            )
        return RetrievalDecision(should_retrieve=False, hierarchies=[], node_ids=[])
```

---

## Passing a custom model to `PolyHierClassifier`

```python
from src.store.graph import GraphStore
from src.classifier.engine import PolyHierClassifier
from src.mock_llm.client import MockLLM

store      = GraphStore("./my_graph")
classifier = PolyHierClassifier(store, LowBudgetDecisionModel(), MockLLM())
```

The second argument to `PolyHierClassifier` is any object that satisfies the `DecisionModel` interface.

---

## Important: node_ids must exist in the graph

`node_ids` values in a `RetrievalDecision` are matched against `HierarchyNode.id` properties stored in the [relate](https://relatedb.ai) graph. If a node_id does not exist the search returns no results for that node — it is not an error, but it silently retrieves nothing. Seed the hierarchy nodes you need via `GraphStore` before they appear in decisions. The demo in `main.py` seeds a default set on startup.
