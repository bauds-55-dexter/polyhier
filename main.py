#!/usr/bin/env python3
"""
polyhier end-to-end demo.

Runs four scenarios in order:
  1. Seed the graph with the movie dataset
  2. Hermes integration (fork mode — HermesAgent)
  3. Hermes integration (jack-in mode — patch_hermes_client)
  4. Pi integration (fork mode — PiAgent)
  5. Pi integration (jack-in mode — patch_pi_client)
  6. Inspect wire format (last request/response from each)
  7. Proxy smoke-test (HermesProxy + PiProxy, in-process)
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.config import cfg
from src.store.graph import GraphStore, ClassificationNode, ContextEntry
from src.classifier.decision import KeywordDecisionModel
from src.classifier.engine import PolyHierClassifier
from src.mock_llm.client import MockLLM, MOVIE_DATASET
from src.llm.factory import make_llm

from src.agents.hermes.integration.agent import HermesAgent, patch_hermes_client
from src.agents.pi.integration.agent import PiAgent, patch_pi_client


# ---------------------------------------------------------------------------
# Hierarchy setup
# ---------------------------------------------------------------------------

def setup_hierarchies(store: GraphStore) -> None:
    nodes = [
        # genre
        ClassificationNode("genre", "Sci-Fi",   "genre_scifi"),
        ClassificationNode("genre", "Drama",    "genre_drama"),
        ClassificationNode("genre", "Action",   "genre_action"),
        ClassificationNode("genre", "Thriller", "genre_thriller"),
        ClassificationNode("genre", "Crime",    "genre_crime"),
        ClassificationNode("genre", "Comedy",   "genre_comedy"),
        ClassificationNode("genre", "Horror",   "genre_horror"),
        ClassificationNode("genre", "Animation","genre_animation"),
        # era
        ClassificationNode("era", "1990s", "era_1990s"),
        ClassificationNode("era", "2000s", "era_2000s"),
        ClassificationNode("era", "2010s", "era_2010s"),
        ClassificationNode("era", "2020s", "era_2020s"),
        # director
        ClassificationNode("director", "Nolan",     "dir_nolan"),
        ClassificationNode("director", "Tarantino", "dir_tarantino"),
        ClassificationNode("director", "Wachowski", "dir_wachowski"),
        ClassificationNode("director", "Villeneuve","dir_villeneuve"),
        ClassificationNode("director", "Darabont",  "dir_darabont"),
        ClassificationNode("director", "Miller",    "dir_miller"),
        # theme
        ClassificationNode("theme", "Redemption", "theme_redemption"),
        ClassificationNode("theme", "Dystopia",   "theme_dystopia"),
        ClassificationNode("theme", "Hope",       "theme_hope"),
        ClassificationNode("theme", "Love",       "theme_love"),
        ClassificationNode("theme", "Survival",   "theme_survival"),
        ClassificationNode("theme", "Identity",   "theme_identity"),
        ClassificationNode("theme", "Reality",    "theme_reality"),
        ClassificationNode("theme", "Time",       "theme_time"),
        ClassificationNode("theme", "Rebellion",  "theme_rebellion"),
    ]
    for hierarchy in ["genre", "era", "director", "theme"]:
        store.ensure_hierarchy(hierarchy)
    store.add_nodes_bulk(nodes)


def seed_movies(store: GraphStore, mock_llm: MockLLM) -> None:
    for movie in MOVIE_DATASET:
        entry = ContextEntry(
            id=movie["id"],
            text=movie["text"],
            session_id="__seed__",
            seq=int(movie["id"].split("_")[1]),
            role="document",
            tags=movie["tags"],
        )
        store.store_entry(entry)


# ---------------------------------------------------------------------------
# Section printer
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print('─' * 60)


# ---------------------------------------------------------------------------
# Proxy smoke test (in-process, no network)
# ---------------------------------------------------------------------------

def run_proxy_smoke_test(classifier: PolyHierClassifier) -> None:
    from fastapi.testclient import TestClient
    from src.agents.hermes.proxy.server import build_app as hermes_proxy
    from src.agents.pi.proxy.server    import build_app as pi_proxy

    section("7. Proxy smoke-test — Hermes proxy")
    hermes_app = hermes_proxy(classifier)
    with TestClient(hermes_app) as client:
        payload = {
            "model": "hermes-3-70b",
            "messages": [
                {"role": "system", "content": "You know film."},
                {"role": "user",   "content": "Which Nolan films explore the theme of time?"},
            ],
        }
        r = client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"X-Session-Id": "proxy-hermes-test"},
        )
        print(f"  Status : {r.status_code}")
        body = r.json()
        print(f"  Reply  : {body['choices'][0]['message']['content'][:120]}")
        health = client.get("/health").json()
        print(f"  Health : {health}")

    section("7b. Proxy smoke-test — Pi proxy")
    pi_app = pi_proxy(classifier)
    with TestClient(pi_app) as client:
        payload = {
            "model": "pi-3",
            "messages": [{"role": "user", "content": "Tell me about rebellion in sci-fi."}],
            "session": "proxy-pi-test",
        }
        r = client.post("/v1/chat", json=payload)
        print(f"  Status : {r.status_code}")
        body = r.json()
        print(f"  Reply  : {body['message']['content'][:120]}")
        health = client.get("/health").json()
        print(f"  Health : {health}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  polyhier — end-to-end demo")
    print("  relate-db  |  Hermes  |  Pi")
    print("=" * 60)

    # ── Setup ──────────────────────────────────────────────────────────────
    section("1. Initialising relate graph store")
    print(cfg.summary())
    store = GraphStore(cfg.store_path)
    print(f"  ✓ Store open: {cfg.store_path}")

    llm       = make_llm()       # OpenRouterLLM if key set, MockLLM otherwise
    decision  = KeywordDecisionModel()
    classifier = PolyHierClassifier(store, decision, llm)

    section("2. Seeding hierarchies + movie dataset")
    setup_hierarchies(store)
    print(f"  ✓ Hierarchies: genre, era, director, theme")
    seed_movies(store, llm)
    print(f"  ✓ Seeded {len(MOVIE_DATASET)} movies → {store.count_entries()} graph entries")

    # ── Hermes integration — fork (HermesAgent) ───────────────────────────
    section("3. Hermes integration — fork (HermesAgent)")
    hermes_agent = HermesAgent(classifier, model="hermes-3-70b")

    queries = [
        ("What films explore redemption?",           "hermes-s1"),
        ("Which Nolan films are set in the 2010s?",  "hermes-s1"),
        ("Recommend a sci-fi film about identity.",  "hermes-s1"),
    ]
    for q, sid in queries:
        reply = hermes_agent.chat(q, session_id=sid)
        print(f"\n  Q: {q}")
        print(f"  A: {reply[:120]}")

    section("4. Hermes — last wire exchange (fork)")
    ex = hermes_agent.dump_last_exchange()
    print(json.dumps(ex, indent=2)[:800])

    # ── Hermes integration — jack-in (patch_hermes_client) ────────────────
    section("5. Hermes integration — jack-in (patch_hermes_client)")

    # Simulate a pre-existing Hermes client
    class _ExistingHermesClient:
        """Stands in for a user's existing hermes-client library object."""
        _n = 0
        def chat(self, messages, session_id="x", **kwargs):
            self._n += 1
            user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
            has_ctx = any("Retrieved context" in m.get("content","") for m in messages if m.get("role")=="system")
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": f"[patched-hermes call #{self._n}, ctx={has_ctx}] Answering: {user[:60]}",
                    }
                }]
            }

    existing_hermes = _ExistingHermesClient()
    print(f"  Before patch: _polyhier_patched = {getattr(existing_hermes, '_polyhier_patched', False)}")
    patch_hermes_client(existing_hermes, classifier)
    print(f"  After patch : _polyhier_patched = {existing_hermes._polyhier_patched}")

    jacked_reply = existing_hermes.chat(
        [{"role": "user", "content": "Tell me about hope-themed drama films."}],
        session_id="hermes-jacked",
    )
    print(f"  Reply: {jacked_reply['choices'][0]['message']['content']}")

    # ── Pi integration — fork (PiAgent) ───────────────────────────────────
    section("6. Pi integration — fork (PiAgent)")
    pi_agent = PiAgent(classifier, model="pi-3")

    pi_queries = [
        ("What can you tell me about Dune and survival?",      "pi-s1"),
        ("Is The Matrix really about rebellion?",              "pi-s1"),
        ("Which films deal with identity crises?",             "pi-s1"),
    ]
    for q, sid in pi_queries:
        reply = pi_agent.chat(q, session_id=sid)
        print(f"\n  Q: {q}")
        print(f"  A: {reply[:120]}")

    section("6b. Pi — last wire exchange (fork)")
    ex = pi_agent.dump_last_exchange()
    print(json.dumps(ex, indent=2)[:800])

    # ── Pi integration — jack-in (patch_pi_client) ────────────────────────
    section("6c. Pi integration — jack-in (patch_pi_client)")

    class _ExistingPiClient:
        """Stands in for a user's existing pi-client library object."""
        _n = 0
        def send_message(self, text, session_id="x", **kwargs):
            self._n += 1
            has_ctx = text.startswith("[CONTEXT]")
            return f"[patched-pi call #{self._n}, ctx={has_ctx}] Got: {text[:60]}"

    existing_pi = _ExistingPiClient()
    print(f"  Before patch: _polyhier_patched = {getattr(existing_pi, '_polyhier_patched', False)}")
    patch_pi_client(existing_pi, classifier)
    print(f"  After patch : _polyhier_patched = {existing_pi._polyhier_patched}")

    jacked_pi = existing_pi.send_message(
        "Tell me about rebellion in the Matrix.",
        session_id="pi-jacked",
    )
    print(f"  Reply: {jacked_pi[:120]}")

    # ── Proxy smoke tests ─────────────────────────────────────────────────
    try:
        from fastapi.testclient import TestClient
        run_proxy_smoke_test(classifier)
    except ImportError:
        print("\n  ⚠ httpx not installed — skipping proxy smoke test")
        print("    pip install httpx to enable it")

    # ── Summary ───────────────────────────────────────────────────────────
    section("Summary")
    total = store.count_entries()
    print(f"  Graph entries total : {total}")
    print(f"  LLM provider        : {'openrouter' if cfg.has_openrouter else 'mock'}")
    print(f"  Store path          : {cfg.store_path}")
    print()

    store.close()
    print("  ✓ Done")


if __name__ == "__main__":
    import os
    import shutil
    # Clean up previous demo store so the demo is repeatable
    store_path = cfg.store_path
    if os.path.exists(store_path):
        shutil.rmtree(store_path)
    main()
