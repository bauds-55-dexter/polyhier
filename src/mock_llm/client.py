"""
Mock LLM client.

Simulates the request/response shape of a real chat completion API so the
real model can be hot-swapped by replacing MockLLM with an OpenAI/Anthropic
client that exposes the same .classify() interface.

Request format (what would be sent to the real API)
----------------------------------------------------
{
  "model": "hermes-3-70b",          # or "pi-3" etc.
  "messages": [
    {"role": "system", "content": "<classification prompt>"},
    {"role": "user",   "content": "<text to classify>"}
  ],
  "response_format": {"type": "json_object"}
}

Response format (what the real API would return)
-------------------------------------------------
{
  "id": "chatcmpl-mock-001",
  "object": "chat.completion",
  "model": "hermes-3-70b",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "{\"genre\": \"genre_scifi\", \"era\": \"era_2010s\", ...}"
    },
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
}
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Wire types — same shape as OpenAI Chat Completions
# ---------------------------------------------------------------------------

@dataclass
class MockRequest:
    model: str
    messages: list[dict[str, str]]
    response_format: dict = field(default_factory=lambda: {"type": "json_object"})

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "messages": self.messages,
            "response_format": self.response_format,
        }


@dataclass
class MockResponse:
    id: str
    model: str
    content: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": self.content},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
        }


# ---------------------------------------------------------------------------
# Movie dataset — the demo corpus
# ---------------------------------------------------------------------------

MOVIE_DATASET: list[dict[str, Any]] = [
    {
        "id": "mov_001", "title": "Inception",
        "text": "A thief steals corporate secrets through dream-sharing technology and is given the task of planting an idea.",
        "tags": {"genre": "genre_scifi", "era": "era_2010s", "director": "dir_nolan", "theme": "theme_reality"},
    },
    {
        "id": "mov_002", "title": "The Dark Knight",
        "text": "Batman faces the Joker as Gotham descends into chaos and moral collapse.",
        "tags": {"genre": "genre_action", "era": "era_2000s", "director": "dir_nolan", "theme": "theme_identity"},
    },
    {
        "id": "mov_003", "title": "Interstellar",
        "text": "Explorers travel through a wormhole to find a new home for humanity as Earth dies.",
        "tags": {"genre": "genre_scifi", "era": "era_2010s", "director": "dir_nolan", "theme": "theme_love"},
    },
    {
        "id": "mov_004", "title": "The Matrix",
        "text": "A hacker discovers reality is a simulation and joins a rebellion against machine overlords.",
        "tags": {"genre": "genre_scifi", "era": "era_1990s", "director": "dir_wachowski", "theme": "theme_rebellion"},
    },
    {
        "id": "mov_005", "title": "Blade Runner 2049",
        "text": "A blade runner uncovers a secret that could destabilise what remains of society.",
        "tags": {"genre": "genre_scifi", "era": "era_2020s", "director": "dir_villeneuve", "theme": "theme_identity"},
    },
    {
        "id": "mov_006", "title": "Pulp Fiction",
        "text": "Interweaving lives of hitmen, a boxer, and diner bandits in tales of violence and redemption.",
        "tags": {"genre": "genre_crime", "era": "era_1990s", "director": "dir_tarantino", "theme": "theme_redemption"},
    },
    {
        "id": "mov_007", "title": "The Shawshank Redemption",
        "text": "Two imprisoned men bond over years, finding solace and redemption through common decency.",
        "tags": {"genre": "genre_drama", "era": "era_1990s", "director": "dir_darabont", "theme": "theme_hope"},
    },
    {
        "id": "mov_008", "title": "Tenet",
        "text": "An agent manipulates the flow of time to prevent World War III.",
        "tags": {"genre": "genre_action", "era": "era_2020s", "director": "dir_nolan", "theme": "theme_time"},
    },
    {
        "id": "mov_009", "title": "Dune",
        "text": "A noble heir is thrust into a desert world of political intrigue and prophesied destiny.",
        "tags": {"genre": "genre_scifi", "era": "era_2020s", "director": "dir_villeneuve", "theme": "theme_survival"},
    },
    {
        "id": "mov_010", "title": "Mad Max: Fury Road",
        "text": "A road warrior and a rebel imperator attempt to flee a warlord through a post-apocalyptic wasteland.",
        "tags": {"genre": "genre_action", "era": "era_2010s", "director": "dir_miller", "theme": "theme_survival"},
    },
]


# Classification table — keyed by text fragment → tags
# This is the "knowledge base" the mock pretends to query the model against
_CLASSIFICATION_TABLE: dict[str, dict[str, str]] = {
    movie["title"].lower(): movie["tags"]
    for movie in MOVIE_DATASET
}

# Default fallback
_DEFAULT_TAGS: dict[str, str] = {
    "genre": "genre_drama",
    "era": "era_2010s",
    "theme": "theme_identity",
}

# System prompt sent with every classification request
_CLASSIFICATION_SYSTEM_PROMPT = """You are a poly-hierarchical content classifier.

Given a text, classify it under EVERY applicable hierarchy. Return JSON only.

Hierarchies and valid node IDs:
  genre:    genre_scifi, genre_drama, genre_action, genre_thriller,
            genre_crime, genre_comedy, genre_horror, genre_animation
  era:      era_1990s, era_2000s, era_2010s, era_2020s
  director: dir_nolan, dir_tarantino, dir_wachowski, dir_villeneuve,
            dir_darabont, dir_miller
  theme:    theme_redemption, theme_dystopia, theme_hope, theme_love,
            theme_survival, theme_identity, theme_reality, theme_time,
            theme_rebellion

Return exactly: {"genre": "<id>", "era": "<id>", "director": "<id>", "theme": "<id>"}
Omit any hierarchy you cannot determine."""


# ---------------------------------------------------------------------------
# MockLLM
# ---------------------------------------------------------------------------

class MockLLM:
    """
    Mock LLM that generates realistic request/response pairs.

    In production, replace .classify() with a real API call that follows
    the same wire format documented at the top of this file.
    """

    def __init__(self, model_name: str = "hermes-3-70b"):
        self.model_name = model_name
        self.call_log: list[tuple[MockRequest, MockResponse]] = []

    def _make_request(self, text: str, hierarchies: list[str]) -> MockRequest:
        return MockRequest(
            model=self.model_name,
            messages=[
                {"role": "system", "content": _CLASSIFICATION_SYSTEM_PROMPT},
                {"role": "user", "content": f"Classify this text:\n\n{text}"},
            ],
        )

    def _make_response(self, tags: dict[str, str], req: MockRequest) -> MockResponse:
        content = json.dumps(tags)
        return MockResponse(
            id=f"chatcmpl-mock-{len(self.call_log):04d}",
            model=self.model_name,
            content=content,
            prompt_tokens=len(req.messages[0]["content"].split()) + len(req.messages[1]["content"].split()),
            completion_tokens=len(content.split()),
        )

    def classify(self, text: str, hierarchies: list[str]) -> dict[str, str]:
        """
        Classify text into poly-hierarchical tags.
        Returns dict of hierarchy → node_id.

        Real implementation: send MockRequest to LLM API, parse MockResponse.
        """
        req = self._make_request(text, hierarchies)

        # --- deterministic lookup (mock only) ---
        text_lower = text.lower()
        tags: dict[str, str] = {}
        for title, movie_tags in _CLASSIFICATION_TABLE.items():
            if any(word in text_lower for word in title.split() if len(word) > 4):
                tags = {h: nid for h, nid in movie_tags.items() if h in hierarchies}
                break
        if not tags:
            tags = {h: nid for h, nid in _DEFAULT_TAGS.items() if h in hierarchies}

        resp = self._make_response(tags, req)
        self.call_log.append((req, resp))
        return tags

    def dump_last_exchange(self) -> dict:
        """Return the most recent request/response pair as plain dicts."""
        if not self.call_log:
            return {}
        req, resp = self.call_log[-1]
        return {"request": req.to_dict(), "response": resp.to_dict()}
