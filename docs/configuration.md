# Configuration Guide

The EEG-ADK Multi-Agent System loads settings from `config.json` at the root of the project. If a setting is omitted or the file is missing, the system falls back to default values defined in `src/config.py`.

## Core Settings

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `llm_provider` | `string` | `"vllm"` *(root `config.json`: `"gemini"`)* | Choices: `"gemini"`, `"openrouter"`, `"dashscope"` (`"qwen"`), `"minimax"`, `"openai_compatible"`, or `"vllm"`. Sets the default backend for planning, coding, and review agents. |
| `gemini_model` | `string` | `"gemini-1.5-pro"` *(root `config.json`: `"gemini-3.5-flash"`)* | Default fallback Gemini model (used by `summarizer` and any role not overridden under `agents`). |
| `openrouter_api_base` | `string` | `"https://openrouter.ai/api/v1"` | API base URL for OpenRouter. |
| `openrouter_model` | `string` | `"qwen/qwen4-max"` | Default OpenRouter model (e.g. `"qwen/qwen4-max"` or `"minimax/minimax-m4"`). |
| `dashscope_api_base` | `string` | `"https://dashscope-intl.aliyuncs.com/compatible-mode/v1"` | API base URL for Alibaba Cloud DashScope compatible-mode endpoint. |
| `dashscope_model` | `string` | `"qwen4-max"` | Default DashScope model. |
| `minimax_api_base` | `string` | `"https://api.minimax.io/v1"` | API base URL for MiniMax OpenAI-compatible endpoint. |
| `minimax_model` | `string` | `"MiniMax-M4"` | Default MiniMax model. |
| `openai_compatible_api_base` | `string` | `"http://localhost:8000/v1"` | Generic OpenAI-compatible API base URL. |
| `openai_compatible_model` | `string` | `""` | Model ID for the generic `"openai_compatible"` provider. |
| `vllm_api_base` | `string` | `"http://localhost:8000/v1"` | The API base URL for local open-source LLM inferences (vLLM instance). |
| `vllm_api_key` | `string` | `"EMPTY"` | API authorization token for the vLLM instance. |
| `vllm_model` | `string` | `"mistralai/Mixtral-8x7B-Instruct-v0.1"` | Model name targeted on the vLLM API server. |
| `vlm_model` | `string` | `"llava-hf/llava-1.5-7b-hf"` | Vision-Language Model name (VLM) for the Critic agent under `vllm`. |
| `embedding_provider` | `string` | `"vllm"` *(root `config.json`: `"gemini"`)* | Choices: `"gemini"`, `"local"` (HuggingFace), or `"vllm"`. Kept strictly decoupled from `llm_provider`. |
| `embedding_model` | `string` | `"BAAI/bge-small-en-v1.5"` *(root `config.json`: `"models/gemini-embedding-001"`)* | Embedding model identifier used for RAG database indexing and searches. |

> **Hard Requirement — Knowledge Base Compatibility:** The pre-built vector knowledge base in `./chroma_data` is indexed with `embedding_provider: "gemini"` and `embedding_model: "models/gemini-embedding-001"` (see root `config.json`). Keep these embedding settings and `GOOGLE_API_KEY` configured even if you switch `llm_provider` for chat/planning/coding; changing the embedding model requires a full RAG re-ingestion (`python scripts/ingest_rag_data.py --force`) to avoid incompatible vector dimensions/spaces.

> **Multi-Provider Considerations:**
> * **Multimodal Critic Requirement:** The Critic agent (`src/agents/critic.py`) sends base64 PNG plots via `image_url` blocks. Any configured `critic` model/provider must support multimodal vision inputs (unlike text-only chat/reasoning models).
> * **Reasoning Models & Tool Calling:** When using OpenAI-compatible reasoning/thinking models, verify `temperature` parameter compatibility and confirm multi-turn ReAct tool calling preserves tool/reasoning state across turns.
> * **Decoupled Embeddings:** Always keep `embedding_provider` / `embedding_model` independent of `llm_provider`.

---

## RAG Ingestion Settings (`ingestion`)

Controls the chunking parameters for populating the ChromaDB vector collections under `rag_docs/`.

* **`articles`** (Scientific Papers)
  * `docling_max_tokens` (default: `512`): Tokenizer token budget for Docling's `HybridChunker`.
  * `chunk_size` (fallback default: `1500`; root `config.json`: `2000`): Character chunk size for the `pypdf` fallback splitter.
  * `chunk_overlap` (fallback default: `300`; root `config.json`: `400`): Character chunk overlap size for the `pypdf` fallback splitter.
  * `summary_max_chars` (default: `10000`): Size limit for generated paper summaries.
* **`books`** (Reference Textbooks)
  * `docling_max_tokens` (default: `512`): Tokenizer token budget for Docling's `HybridChunker`.
  * `chunk_size` (fallback default: `2000`; root `config.json`: `3000`): Character chunk size for the `pypdf` fallback splitter.
  * `chunk_overlap` (fallback default: `300`; root `config.json`: `500`): Character chunk overlap size for the `pypdf` fallback splitter.
* **`api_docs`** (MNE-Python API Documentation)
  * `parent_chunk_size` (default: `2000`): Large parent document chunk size.
  * `parent_chunk_overlap` (default: `200`): Parent document overlap.
  * `child_chunk_size` (default: `400`): Small child search chunk size.
  * `child_chunk_overlap` (default: `50`): Child chunk overlap.

---

## Retrieval Settings (`retrieval`)

* `methods_k` (fallback default: `2`; root `config.json`: `5`): Number of scientific paper chunks to retrieve for context in the Planner.
* `api_k` (fallback default: `2`; root `config.json`: `3`): Number of API reference documentation chunks to retrieve for debugging in the Executor.

---

## Sandbox Settings (`sandbox`)

* `gateway_url` (default: `"http://localhost:8888"`): Address of the Jupyter Gateway service.
* `ws_gateway_url` (default: `"ws://localhost:8888"`): WebSocket address of the Jupyter Gateway.
* `jupyter_token` (default: `"eeg_adk_sandbox_token"`): Token to authorize commands to the Jupyter Gateway.
* `timeout` (default: `300`): Execution timeout in seconds per sandbox code block (overridden by `SANDBOX_TIMEOUT`).
* `http_timeout` (default: `30.0`): HTTP request timeout in seconds for Jupyter Kernel Gateway REST calls (overridden by `SANDBOX_HTTP_TIMEOUT`).
* `memory_limit` (default: `"24g"`): Configured sandbox container RAM ceiling surfaced to Planner, Executor, and Critic prompts (overridden by `SANDBOX_MEMORY_LIMIT`).
* `backend_memory_limit` (default: `"8g"`): Configured FastAPI backend RAM ceiling surfaced for output/plot size discipline (overridden by `BACKEND_MEMORY_LIMIT`).
* `probe_on_plan` (default: `true`): Whether Phase 1 probes a live Jupyter Kernel Gateway before planning (overridden by `SANDBOX_PROBE_ON_PLAN`; set `false` when running cloud zero-VM planning).

---

## Agent Specific Settings

* **`planner`**
  * `temperature` (default: `0.0`): LLM sampling temperature for plan proposals.
* **`executor`**
  * `max_retries` (default: `5`): Maximum retry count for both execution error recovery (`error_count`) and repeated Critic rejections (`retry_count`).
* **`critic`**
  * `max_images` (default: `8`): Maximum number of generated plots sent to the Critic VLM per review turn.
  * `max_image_bytes` (default: `1500000`): Byte threshold above which oversized PNG plots are downscaled before sending.
  * `max_image_dim` (default: `1600`): Maximum width/height in pixels when downscaling oversized Critic plots.
* **`agents`** (Per-Role Provider & Model Overrides)
  * Supports optional `planner`, `executor`, `critic`, and `summarizer` sub-objects with `provider`, `model`, `temperature`, `omit_temperature`, `extra_body`, `api_base`, and `api_key_env`.
  * Active root `config.json` defaults: `planner` → `gemini` / `gemini-4-neon`, `executor` → `gemini` / `gemini-4-hydrogen`, `critic` → `gemini` / `gemini-4-neon` (while `summarizer` inherits top-level `gemini_model`: `gemini-3.5-flash`).

### Example Provider Presets (`config.json`)

*(Always keep `"embedding_provider": "gemini"` and `"embedding_model": "models/gemini-embedding-001"` for compatibility with the pre-built `./chroma_data` knowledge base.)*

* **Qwen4 Max via DashScope (`DASHSCOPE_API_KEY`):**
  ```json
  {
    "llm_provider": "dashscope",
    "dashscope_model": "qwen4-max",
    "embedding_provider": "gemini",
    "embedding_model": "models/gemini-embedding-001"
  }
  ```
* **MiniMax M4 via OpenRouter (`OPENROUTER_API_KEY`):**
  ```json
  {
    "llm_provider": "openrouter",
    "openrouter_model": "minimax/minimax-m4",
    "embedding_provider": "gemini",
    "embedding_model": "models/gemini-embedding-001"
  }
  ```
* **Mixed Per-Role Providers (e.g., MiniMax M4 Planner/Executor + Qwen4 Max Critic):**
  ```json
  {
    "llm_provider": "openrouter",
    "openrouter_model": "minimax/minimax-m4",
    "embedding_provider": "gemini",
    "embedding_model": "models/gemini-embedding-001",
    "agents": {
      "critic": { "provider": "openrouter", "model": "qwen/qwen4-max" }
    }
  }
  ```

---

## Environment Variables

Environment variables override values in `config.json` and control runtime paths and optional security gates:

| Variable | Description |
| :--- | :--- |
| `GOOGLE_API_KEY` | API key for Gemini LLM and **required** Gemini embedding calls. |
| `OPENROUTER_API_KEY` | API key for `"openrouter"` provider (`qwen/qwen4-max`, `minimax/minimax-m4`, etc.). |
| `DASHSCOPE_API_KEY` | API key for `"dashscope"` / `"qwen"` provider (`qwen4-max`). |
| `MINIMAX_API_KEY` | API key for `"minimax"` provider (`MiniMax-M4`). |
| `OPENAI_COMPAT_API_KEY` | Optional API key for `"openai_compatible"` endpoints. |
| `EEG_DATA_DIR` | Host/container directory containing EEG datasets (default: `./data` on host; use an absolute path or omit for Docker Compose). |
| `ADMIN_API_KEY` | Optional secret; when set, `DELETE /api/runs/{run_id}` requires a matching `X-Admin-Key` header. |
| `CORS_ORIGINS` | Comma-separated allowed origins for the FastAPI bridge (default: `http://localhost:3000,http://127.0.0.1:3000`). |
| `NEXT_PUBLIC_API_URL` | Optional build-time backend URL override for `ui/Dockerfile` (use `/` or `same-origin` behind a reverse proxy); when unset, the UI auto-detects `<browser-protocol>//<browser-host>:8000`. |
| `INSTALL_INGEST` | Optional Docker build arg for `docker/Dockerfile.backend` (`true` installs heavy Docling ingestion deps inside the image; default `false`). |
| `LLM_PROVIDER` | Overrides `llm_provider` (`"gemini"`, `"openrouter"`, `"dashscope"`, `"minimax"`, `"openai_compatible"`, or `"vllm"`). |
| `<ROLE>_LLM_PROVIDER` | Per-role provider override (`PLANNER_LLM_PROVIDER`, `EXECUTOR_LLM_PROVIDER`, `CRITIC_LLM_PROVIDER`, `SUMMARIZER_LLM_PROVIDER`). |
| `<ROLE>_LLM_MODEL` | Per-role model override (`PLANNER_LLM_MODEL`, `EXECUTOR_LLM_MODEL`, `CRITIC_LLM_MODEL`, `SUMMARIZER_LLM_MODEL`). |
| `<ROLE>_TEMPERATURE` | Per-role temperature override (`PLANNER_TEMPERATURE`, `EXECUTOR_TEMPERATURE`, `CRITIC_TEMPERATURE`, `SUMMARIZER_TEMPERATURE`). |
| `EMBEDDING_PROVIDER` | Overrides `embedding_provider` (`"gemini"`, `"local"`, or `"vllm"`). |
| `EMBEDDING_MODEL` | Overrides `embedding_model` (keep `models/gemini-embedding-001` for existing `./chroma_data`). |
| `GATEWAY_URL` | Overrides `sandbox.gateway_url`. |
| `WS_GATEWAY_URL` | Overrides `sandbox.ws_gateway_url`. |
| `JUPYTER_TOKEN` | Overrides `sandbox.jupyter_token` (wired to `KG_AUTH_TOKEN` inside the Docker Compose sandbox). |
| `CHROMA_DATA_DIR` | Overrides the embedded ChromaDB + docstore directory (defaults to `./chroma_data`). |
| `SANDBOX_PROBE_ON_PLAN` | Overrides `sandbox.probe_on_plan` (`false` skips Phase 1 live sandbox probing in cloud/zero-VM mode). |
| `SANDBOX_HTTP_TIMEOUT` | Overrides `sandbox.http_timeout` in seconds (default `30.0`). |
| `SANDBOX_TIMEOUT` | Overrides `sandbox.timeout` in seconds. |
| `SANDBOX_MEMORY_LIMIT` | Overrides `sandbox.memory_limit` (e.g. `"24g"`). |
| `BACKEND_MEMORY_LIMIT` | Overrides `sandbox.backend_memory_limit` (e.g. `"8g"`). |
