# Configuration

polyhier is configured entirely through environment variables. No config file format is required or parsed.

**Loading order** (later steps override earlier):
1. Defaults hardcoded in `src/config.py`
2. `.env` file in the working directory (if present — never required)
3. Real environment variables

Copy `.env.example` to `.env` and fill in values:

```bash
cp .env.example .env
```

`.env` is in `.gitignore` and is never committed.

---

## Provider selection

Set `POLYHIER_LLM_PROVIDER` to choose explicitly, or let polyhier auto-detect:

| `POLYHIER_LLM_PROVIDER` | Behaviour |
|---|---|
| `openrouter` | Use OpenRouter — raises if `POLYHIER_OPENROUTER_API_KEY` is missing |
| `ollama` | Use Ollama (cloud or local) — raises if `POLYHIER_OLLAMA_MODEL` is missing |
| `mock` | Use MockLLM — no API calls, deterministic output, for testing |
| *(unset)* | Auto-detect: OpenRouter if key present, Ollama if model set, else Mock |

Auto-detection priority:
```
POLYHIER_OPENROUTER_API_KEY set  →  openrouter
POLYHIER_OLLAMA_MODEL set        →  ollama
neither                          →  mock
```

In code:
```python
from src.llm.factory import make_llm

llm = make_llm()               # auto-detect
llm = make_llm("openrouter")   # force OpenRouter
llm = make_llm("ollama")       # force Ollama
llm = make_llm("mock")         # always MockLLM
```

---

## Variables

### Provider selection

| Variable | Required | Default | Description |
|---|---|---|---|
| `POLYHIER_LLM_PROVIDER` | No | *(auto)* | Explicit provider: `openrouter`, `ollama`, or `mock`. |

### OpenRouter

| Variable | Required | Default | Description |
|---|---|---|---|
| `POLYHIER_OPENROUTER_API_KEY` | Yes (for OpenRouter) | — | API key from [openrouter.ai/keys](https://openrouter.ai/keys). |
| `POLYHIER_OPENROUTER_MODEL` | No | `nousresearch/hermes-3-llama-3.1-70b` | Classification model. Any model at [openrouter.ai/models](https://openrouter.ai/models). |
| `POLYHIER_OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api/v1` | Override for self-hosted OpenAI-compatible proxies. |
| `POLYHIER_SITE_URL` | No | — | Shown in OpenRouter dashboard. |
| `POLYHIER_SITE_NAME` | No | `polyhier` | Shown in OpenRouter dashboard. |

### Ollama

| Variable | Required | Default | Description |
|---|---|---|---|
| `OLLAMA_API_KEY` | Cloud only | — | API key from [ollama.com/settings/keys](https://ollama.com/settings/keys). Uses Ollama's own env var name — no `POLYHIER_` prefix — so existing exports work as-is. Omit for local Ollama. |
| `POLYHIER_OLLAMA_MODEL` | **Yes (for Ollama)** | — | Model name, e.g. `llama3.2`, `gemma4:31b`, `mistral`. **No default** — must be set explicitly. Browse cloud models at [ollama.com/search?c=cloud](https://ollama.com/search?c=cloud). |
| `POLYHIER_OLLAMA_BASE_URL` | No | `https://ollama.com/v1` | Set to `http://localhost:11434/v1` for local Ollama. |

Ollama requires an explicit model because there is no sensible universal default — available models depend entirely on what you've pulled locally or have access to on Ollama cloud.

### Graph store

| Variable | Required | Default | Description |
|---|---|---|---|
| `POLYHIER_STORE_PATH` | No | `./polyhier_graph` | Path to the [relate](https://relatedb.ai) directory store. Must be a directory (not `.rl`) for concurrent reads. |
| `POLYHIER_RETRIEVAL_LIMIT` | No | `10` | Maximum context entries returned per retrieval call. |

### Proxy

| Variable | Required | Default | Description |
|---|---|---|---|
| `POLYHIER_HERMES_UPSTREAM_URL` | No | — | Real Hermes API base URL. Unset → mock upstream. |
| `POLYHIER_PI_UPSTREAM_URL` | No | — | Real Pi API base URL. Unset → mock upstream. |
| `POLYHIER_PROXY_HOST` | No | `0.0.0.0` | Proxy server bind host. |
| `POLYHIER_PROXY_PORT` | No | `9000` | Proxy server port. |

### Misc

| Variable | Required | Default | Description |
|---|---|---|---|
| `POLYHIER_LOG_LEVEL` | No | `INFO` | Python log level: `DEBUG`, `INFO`, `WARNING`, `ERROR`. |

---

## Quick-start examples

### OpenRouter
```bash
export POLYHIER_OPENROUTER_API_KEY=sk-or-v1-...
# Optional: pick a different model
export POLYHIER_OPENROUTER_MODEL=mistralai/mistral-7b-instruct
python main.py
```

### Ollama cloud
```bash
export OLLAMA_API_KEY=<your-key>
export POLYHIER_OLLAMA_MODEL=llama3.2
python main.py
```

### Ollama local
```bash
export POLYHIER_OLLAMA_MODEL=llama3.2
export POLYHIER_OLLAMA_BASE_URL=http://localhost:11434/v1
# OLLAMA_API_KEY not needed for local
python main.py
```

### Mock (testing, no API calls)
```bash
python main.py   # mock is the default when no keys are set
# or explicitly:
export POLYHIER_LLM_PROVIDER=mock
python main.py
```

### Force a provider regardless of keys
```bash
export POLYHIER_LLM_PROVIDER=ollama   # will raise if POLYHIER_OLLAMA_MODEL is missing
```

---

## Wire formats

### OpenRouter — `POST /v1/chat/completions`
```json
{
  "model": "nousresearch/hermes-3-llama-3.1-70b",
  "messages": [
    {"role": "system", "content": "<classification prompt>"},
    {"role": "user",   "content": "Classify this text:\n\n<text>"}
  ],
  "response_format": {"type": "json_object"},
  "temperature": 0
}
```
Headers: `Authorization: Bearer sk-or-v1-...`, optionally `HTTP-Referer` and `X-Title`.

### Ollama — `POST /v1/chat/completions`
```json
{
  "model": "llama3.2",
  "messages": [
    {"role": "system", "content": "<classification prompt>"},
    {"role": "user",   "content": "Classify this text:\n\n<text>"}
  ],
  "response_format": {"type": "json_object"},
  "temperature": 0
}
```
Headers: `Authorization: Bearer <OLLAMA_API_KEY>` for cloud; omitted for local.
Endpoint: `https://ollama.com/v1/chat/completions` (cloud) or `http://localhost:11434/v1/chat/completions` (local).

Both return the same response shape:
```json
{
  "choices": [{"message": {"content": "{\"genre\": \"genre_scifi\", \"era\": \"era_2010s\"}"}}]
}
```

---

## Adding a new provider

1. Implement `.classify(text, hierarchies) -> dict[str, str]` in a new file under `src/llm/`.
2. Add its config vars to `src/config.py`.
3. Add a branch to `make_llm()` in `src/llm/factory.py`.
4. Add it to the auto-detect priority in `_auto_detect()`.
5. Document it here and in `.env.example`.
