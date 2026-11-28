"""
Example: Movie poly-hierarchical classifier using mock LLM and graph store.
Demonstrates the full workflow with a dataset of movies.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


from src.classifier import PolyHierarchicalClassifier
from src.decision_model import SimpleKeywordDecisionModel
from src.graph_store import GraphStore
from src.mock_llm import MockLLMClient, generate_movie_dataset


def setup_hierarchies(graph_store: GraphStore) -> None:
    """Set up classification hierarchies for movies."""
    # Genre hierarchy
    graph_store.create_hierarchy("genre", root_label="genre_root")
    graph_store.add_node("genre", "Drama", "genre_drama", parent_label=None)
    graph_store.add_node("genre", "Action", "genre_action", parent_label="genre_drama")
    graph_store.add_node("genre", "Sci-Fi", "genre_scifi", parent_label="genre_action")
    graph_store.add_node("genre", "Thriller", "genre_thriller", parent_label="genre_drama")
    graph_store.add_node("genre", "Crime", "genre_crime", parent_label="genre_drama")

    # Era hierarchy
    graph_store.create_hierarchy("era", root_label="era_root")
    graph_store.add_node("era", "1990s", "era_1990s", parent_label=None)
    graph_store.add_node("era", "2000s", "era_2000s", parent_label="era_1990s")
    graph_store.add_node("era", "2010s", "era_2010s", parent_label="era_2000s")
    graph_store.add_node("era", "2020s", "era_2020s", parent_label="era_2010s")

    # Director hierarchy
    graph_store.create_hierarchy("director", root_label="director_root")
    graph_store.add_node("director", "Nolan", "dir_nolan", parent_label=None)
    graph_store.add_node("director", "Tarantino", "dir_tarantino", parent_label="dir_nolan")
    graph_store.add_node("director", "Wachowski", "dir_wachowski", parent_label="dir_tarantino")

    # Actor hierarchy
    graph_store.create_hierarchy("actor", root_label="actor_root")
    graph_store.add_node("actor", "PN", "actor_pn", parent_label=None)
    graph_store.add_node("actor", "PG", "actor_pg", parent_label="actor_pn")
    graph_store.add_node("actor", "CG", "actor_cg", parent_label="actor_pg")

    # Theme hierarchy
    graph_store.create_hierarchy("theme", root_label="theme_root")
    graph_store.add_node("theme", "Redemption", "theme_redemption", parent_label=None)
    graph_store.add_node("theme", "Dystopia", "theme_dystopia", parent_label="theme_redemption")
    graph_store.add_node("theme", "Hope", "theme_hope", parent_label="theme_redemption")


def classify_movies(classifier: PolyHierarchicalClassifier, movies: list[dict]) -> None:
    """Classify each movie in the dataset across multiple hierarchies."""
    for movie in movies:
        # Build classification labels for each hierarchy
        hierarchies = ["genre", "era", "director", "actor", "theme"]
        labels = []

        # Genre labels - use the full node ID as label (genre_drama, genre_scifi, etc.)
        genre_labels = [f"genre_{g.lower()}" for g in movie["genre"]]
        labels.extend(genre_labels)

        # Era label - use the full node ID (era_2010s, etc.)
        era_label = f"era_{movie['era']}"
        labels.append(era_label)

        # Director label - use the full node ID (dir_nolan, etc.)
        dir_label = f"dir_{movie['director'].lower()}"
        labels.append(dir_label)

        # Actor label - use the full node ID (actor_pn, etc.)
        actor_label = f"actor_{movie['actors'][0].lower()}"
        labels.append(actor_label)

        # Theme labels - use the full node ID (theme_redemption, etc.)
        theme_labels = [f"theme_{t.lower()}" for t in movie["theme"]]
        labels.extend(theme_labels)

        # Classify entry
        classifier.classify_entry(movie["id"], hierarchies, labels)
        print(f"Classified: {movie['title']} → {len(labels)} labels")


def demo_retrieval(classifier: PolyHierarchicalClassifier) -> None:
    """Demonstrate retrieval with different queries."""
    test_cases = [
        {
            "task_description": "I'm looking for movies about redemption, especially sci-fi ones",
            "expected_hierarchies": ["genre", "theme"],
        },
        {
            "task_description": "What movies did Nolan direct in the 2010s?",
            "expected_hierarchies": ["director", "era"],
        },
        {
            "task_description": "Show me action movies withPN",
            "expected_hierarchies": ["genre", "actor"],
        },
        {
            "task_description": "I need a thriller from the 2020s",
            "expected_hierarchies": ["genre", "era"],
        },
    ]

    for i, test_case in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i} ---")
        print(f"Query: {test_case['task_description']}")

        # Simulate decision model processing
        should_retrieve = classifier.decision_model.should_retrieve(test_case)
        print(f"Should retrieve: {should_retrieve}")

        if should_retrieve:
            hierarchies = classifier.decision_model.select_hierarchies(test_case)
            query = classifier.decision_model.get_query(test_case)
            print(f"Selected hierarchies: {hierarchies}")
            print(f"Query: {query}")

            # Perform retrieval
            results = classifier.process(test_case)
            print(f"Retrieved {len(results)} entries:")
            for result in results:
                print(f"  - {result['entry_id']}: {result['relevance_reason']}")


def main():
    """Run the movie classifier demo."""
    print("=" * 60)
    print("Poly-Hierarchical Movie Classifier Demo")
    print("=" * 60)

    # Initialize components
    print("\n1. Initializing components...")
    decision_model = SimpleKeywordDecisionModel()
    graph_store = GraphStore(uri="bolt://localhost:7687", user="neo4j", password="password")

    # Try to connect; if it fails, use mock mode
    try:
        graph_store.connect()
        print("   ✓ Connected to Neo4j graph store")
    except Exception as e:
        print(f"   ⚠ Graph store connection failed: {e}")
        print("   → Continuing in demo mode (no actual storage)")

    classifier = PolyHierarchicalClassifier(decision_model, graph_store)
    mock_llm = MockLLMClient()

    # Generate movie dataset
    print("\n2. Loading movie dataset...")
    movies = generate_movie_dataset()
    print(f"   Loaded {len(movies)} movies")

    # Set up hierarchies
    print("\n3. Setting up poly-hierarchical structure...")
    try:
        setup_hierarchies(graph_store)
        print("   ✓ Created hierarchies: genre, era, director, actor, theme")
    except Exception as e:
        print(f"   ⚠ Hierarchy setup failed: {e}")

    # Classify movies
    print("\n4. Classifying movies across hierarchies...")
    try:
        classify_movies(classifier, movies)
        print("   ✓ Classification complete")
    except Exception as e:
        print(f"   ⚠ Classification failed: {e}")

    # Demo retrieval
    print("\n5. Demonstrating decision-driven retrieval...")
    try:
        demo_retrieval(classifier)
    except Exception as e:
        print(f"   ⚠ Retrieval demo failed: {e}")

    # Test mock LLM interaction
    print("\n6. Testing mock LLM responses...")
    test_prompt = "Classify this movie: Inception"
    response = mock_llm.chat_completion([{"role": "user", "content": test_prompt}])
    print(f"   Prompt: {test_prompt}")
    print(f"   Response: {response['choices'][0]['message']['content'][:100]}...")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)

    # Cleanup
    try:
        graph_store.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()