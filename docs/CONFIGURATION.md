# Configuration

polyhier is configured entirely through environment variables. No config file format is required or parsed.

**Loading order** (later steps override earlier):
1. Defaults hardcoded in `src/config.py`
2. `.env` file in the working directory (if present — never required)
3. Real environment variables

A `.env` file is the recommended approach for local development. In CI and production, set variables directly in the environment. The `.env` file is in `.gitignore` and is never committed.

Copy `.env.example` to `.env` and fill in values:

```bash
cp .env.example .env
```

---

## Variables

### OpenRouter (API provider for live classification)

| Variable | Required | Default | Description |
|---|---|---|---|
| `POLYHIER_OPENROUTER_API_KEY` | Yes (for live mode) | — | Your OpenRouter API key. Get one at [openrouter.ai/keys](https://openrouter.ai/keys). |
| `POLYHIER_CLASSIFY_MODEL` | No | `nousresearch/hermes-3-llama-3.1-70b` | Model used for classification calls. Any model on [openrouter.ai/models](https://openrouter.ai/models) works. |
| `POLYHIER_OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api/v1` | Override only if running a self-hosted OpenAI-compatible proxy. |
| `POLYHIER_SITE_URL` | No | — | Shown in your OpenRouter dashboard under key usage. |
| `POLYHIER_SITE_NAME` | No | `polyhier` | Shown in your OpenRouter dashboard. |

### Graph store

| Variable | Required | Default | Description |
|---|---|---|---|
| `POLYHIER_STORE_PATH` | No | `./polyhier_graph` | Path to the relate directory store. Must be a directory (not a `.rl` file) so read-only connections can run beside the writer. |

### Retrieval

| Variable | Required | Default | Description |
|---|---|---|---|
| `POLYHIER_RETRIEVAL_LIMIT` | No | `10` | Maximum context entries returned per retrieval call. |

### Proxy

| Variable | Required | Default | Description |
|---|---|---|---|
| `POLYHIER_HERMES_UPSTREAM_URL` | No | — | Real Hermes API base URL. If unset, the proxy uses a mock upstream. |
| `POLYHIER_PI_UPSTREAM_URL` | No | — | Real Pi API base URL. If unset, the proxy uses a mock upstream. |
| `POLYHIER_PROXY_HOST` | No | `0.0.0.0` | Host the proxy server binds to. |
| `POLYHIER_PROXY_PORT` | No | `9000` | Port the proxy server listens on. |

### Misc

| Variable | Required | Default | Description |
|---|---|---|---|
| `POLYHIER_LOG_LEVEL` | No | `INFO` | Python logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR`. |

---

## LLM provider selection

polyhier auto-detects which LLM to use:

- `POLYHIER_OPENROUTER_API_KEY` **is set** → `OpenRouterLLM` (live classification)
- `POLYHIER_OPENROUTER_API_KEY` **is not set** → `MockLLM` (deterministic, no API calls)

You can force a specific provider in code:

```python
from src.llm.factory import make_llm

llm = make_llm()             # auto-detect
llm = make_llm("openrouter") # always OpenRouter — raises if key missing
llm = make_llm("mock")       # always MockLLM
```

---

## Accessing config in code

```python
from src.config import cfg

print(cfg.openrouter_classify_model)   # nousresearch/hermes-3-llama-3.1-70b
print(cfg.has_openrouter)              # True / False
print(cfg.summary())                   # safe to log — API key is masked

cfg.assert_openrouter()   # raises EnvironmentError with setup instructions if key missing
```

---

## Wire format for OpenRouter classification calls

Every classification request follows this shape:

```
POST https://openrouter.ai/api/v1/chat/completions
Authorization: Bearer sk-or-v1-...
HTTP-Referer: <POLYHIER_SITE_URL>   (if set)
X-Title: polyhier

{
  "model": "nousresearch/hermes-3-llama-3.1-70b",
  "messages": [
    {"role": "system", "content": "<classification prompt listing valid hierarchy node IDs>"},
    {"role": "user",   "content": "Classify this text:\n\n<message text>"}
  ],
  "response_format": {"type": "json_object"},
  "temperature": 0
}
```

The response content is a JSON object mapping hierarchy names to node IDs:

```json
{"genre": "genre_scifi", "era": "era_2010s", "theme": "theme_identity"}
```

To swap to a different OpenRouter model, set `POLYHIER_CLASSIFY_MODEL` to any model slug from [openrouter.ai/models](https://openrouter.ai/models). The request format is identical across models.

---

## Adding a new provider

Implement the same two-method interface as `MockLLM`:

```python
class MyProviderLLM:
    def classify(self, text: str, hierarchies: list[str]) -> dict[str, str]:
        # call your API, return {"genre": "genre_scifi", ...}
        ...
```

Then extend `make_llm()` in `src/llm/factory.py` to recognise a new provider name, and add the relevant env var to `src/config.py`.
