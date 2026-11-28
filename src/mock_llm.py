"""
Mock LLM for testing poly-hierarchical classification.
Generates realistic request/response patterns that would be sent to a real LLM.
"""
from typing import Any
import json


class MockLLMClient:
    """
    Mock LLM client that simulates API calls.
    In production, this would be replaced with an OpenAI/Anthropic client.
    """

    def __init__(self, model_name: str = "gpt-4"):
        self.model_name = model_name
        self.conversation_history: list[dict[str, str]] = []

    def chat_completion(self, messages: list[dict[str, str]], **kwargs) -> dict[str, Any]:
        """
        Simulate a chat completion API call.

        Args:
            messages: List of message dicts with 'role' and 'content'
            **kwargs: Additional parameters (temperature, max_tokens, etc.)

        Returns:
            Mock response structure matching real LLM API
        """
        # Store in conversation history
        self.conversation_history.extend(messages)

        # Generate deterministic mock response based on prompt
        response_content = self._generate_mock_response(messages[-1]["content"])

        response = {
            "id": f"chatcmpl-mock-{len(self.conversation_history)}",
            "object": "chat.completion",
            "created": 1234567890,
            "model": self.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": response_content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

        self.conversation_history.append({"role": "assistant", "content": response_content})
        return response

    def _generate_mock_response(self, prompt: str) -> str:
        """Generate a deterministic mock response based on the prompt."""
        prompt_lower = prompt.lower()

        if "movie" in prompt_lower and ("genre" in prompt_lower or "classification" in prompt_lower):
            return self._mock_movie_classification()
        elif "summar" in prompt_lower:
            return "Here's a summary of the key points from the conversation history..."
        elif "recommend" in prompt_lower:
            return "Based on the context, I'd recommend exploring these entries:\n1. Entry_001\n2. Entry_042\n3. Entry_087"
        else:
            return f"Mock response generated for: {prompt[:50]}..."

    def _mock_movie_classification(self) -> str:
        """Generate mock movie classification data."""
        return json.dumps(
            {
                "classification": {
                    "genre": ["Drama", "Sci-Fi"],
                    "era": "2020s",
                    "director": "Nolan",
                    "actor": "PN",
                    "theme": ["Redemption", "Dystopia"],
                },
                "confidence": 0.92,
            },
            indent=2,
        )


def generate_movie_dataset() -> list[dict[str, Any]]:
    """
    Generate a dataset of mock movies for poly-hierarchical classification.
    Returns entries that would be classified under multiple hierarchies.
    """
    return [
        {
            "id": "mov_001",
            "title": "Inception",
            "description": "A thief who steals corporate secrets through use of dream-sharing technology is given the inverse task of planting an idea.",
            "genre": ["Sci-Fi", "Thriller"],
            "era": "2010s",
            "director": "Nolan",
            "actors": ["PN", "PG"],
            "theme": ["Redemption", "Reality"],
        },
        {
            "id": "mov_002",
            "title": "The Dark Knight",
            "description": "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests.",
            "genre": ["Action", "Thriller"],
            "era": "2000s",
            "director": "Nolan",
            "actors": ["CG"],
            "theme": ["Justice", "Chaos"],
        },
        {
            "id": "mov_003",
            "title": "Interstellar",
            "description": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
            "genre": ["Sci-Fi", "Drama"],
            "era": "2010s",
            "director": "Nolan",
            "actors": ["PN", "AM"],
            "theme": ["Love", "Survival"],
        },
        {
            "id": "mov_004",
            "title": "The Matrix",
            "description": "A computer hacker learns from mysterious rebels about the true nature of his reality and his role in the war against its controllers.",
            "genre": ["Sci-Fi", "Action"],
            "era": "1990s",
            "director": "Wachowski",
            "actors": ["KG"],
            "theme": ["Reality", "Rebellion"],
        },
        {
            "id": "mov_005",
            "title": "Blade Runner 2049",
            "description": "Young Blade Runner K's discovery of a long-buried secret leads him to track down former Blade Runner Rick Deckard.",
            "genre": ["Sci-Fi", "Drama"],
            "era": "2020s",
            "director": "Villeneuve",
            "actors": ["RG"],
            "theme": ["Identity", "Dystopia"],
        },
        {
            "id": "mov_006",
            "title": "Pulp Fiction",
            "description": "The lives of two mob hitmen, a boxer, and a pair of diner bandits intertwine in four tales of violence and redemption.",
            "genre": ["Crime", "Drama"],
            "era": "1990s",
            "director": "Tarantino",
            "actors": ["JT", "UM"],
            "theme": ["Redemption", "Chance"],
        },
        {
            "id": "mov_007",
            "title": "The Shawshank Redemption",
            "description": "Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency.",
            "genre": ["Drama"],
            "era": "1990s",
            "director": "Darabont",
            "actors": ["TM", "FM"],
            "theme": ["Hope", "Redemption"],
        },
        {
            "id": "mov_008",
            "title": "Tenet",
            "description": "An arms dealer confronts the future while trying to prevent World War III.",
            "genre": ["Sci-Fi", "Action", "Thriller"],
            "era": "2020s",
            "director": "Nolan",
            "actors": ["PN", "CN"],
            "theme": ["Time", "Sacrifice"],
        },
    ]