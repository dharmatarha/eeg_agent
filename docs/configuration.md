# Configuration Guide

The EEG-ADK Multi-Agent System loads settings from `config.json` at the root of the project. If a setting is omitted or the file is missing, the system falls back to default values defined in `src/config.py`.

## Core Settings

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `llm_provider` | `string` | `"vllm"` | Choices: `"gemini"` or `"vllm"`. Sets the default backend for planning, coding, and review agents. |
| `gemini_model` | `string` | `"gemini-1.5-pro"` | The Gemini model name to use when the provider is `"gemini"`. |
| `vllm_api_base` | `string` | `"http://localhost:8000/v1"` | The API base URL for local open-source LLM inferences (vLLM instance). |
| `vllm_api_key` | `string` | `"EMPTY"` | API authorization token for the vLLM instance. |
| `vllm_model` | `string` | `"mistralai/Mixtral-8x7B-Instruct-v0.1"` | Model name targeted on the vLLM API server. |
| `vlm_model` | `string` | `"llava-hf/llava-1.5-7b-hf"` | Vision-Language Model name (VLM) for the Critic agent. |
| `embedding_provider` | `string` | `"vllm"` | Choices: `"gemini"`, `"local"` (HuggingFace), or `"vllm"`. Sets the provider for text embedding calculations. |
| `embedding_model` | `string` | `"BAAI/bge-small-en-v1.5"` | Embedding model identifier used for RAG database indexing and searches. |

---

## RAG Ingestion Settings (`ingestion`)

Controls the chunking parameters for populating the ChromaDB vector collections under `rag_docs/`.

* **`articles`** (Scientific Papers)
  * `chunk_size` (default: `1500`): Character chunk size.
  * `chunk_overlap` (default: `300`): Chunk overlap size.
  * `summary_max_chars` (default: `10000`): Size limit for generated paper summaries.
* **`books`** (Reference Textbooks)
  * `chunk_size` (default: `2000`): Character chunk size.
  * `chunk_overlap` (default: `300`): Chunk overlap size.
* **`api_docs`** (MNE-Python API Documentation)
  * `parent_chunk_size` (default: `2000`): Large parent document chunk size.
  * `parent_chunk_overlap` (default: `200`): Parent document overlap.
  * `child_chunk_size` (default: `400`): Small child search chunk size.
  * `child_chunk_overlap` (default: `50`): Child chunk overlap.

---

## Retrieval Settings (`retrieval`)

* `methods_k` (default: `2`): Number of scientific paper chunks to retrieve for context in the Planner.
* `api_k` (default: `2`): Number of API reference documentation chunks to retrieve for debugging in the Executor.

---

## Sandbox Settings (`sandbox`)

* `gateway_url` (default: `"http://localhost:8888"`): Address of the Jupyter Gateway service.
* `ws_gateway_url` (default: `"ws://localhost:8888"`): WebSocket address of the Jupyter Gateway.
* `jupyter_token` (default: `"eeg_adk_sandbox_token"`): Token to authorize commands to the Jupyter Gateway.
* `timeout` (default: `300.0`): Execution timeout in seconds per sandbox code block (overridden by `SANDBOX_TIMEOUT`).

---

## Agent Specific Settings

* **`planner`**
  * `temperature` (default: `0.0`): LLM sampling temperature for plan proposals.
* **`executor`**
  * `max_retries` (default: `5`): Maximum retry count for self-debugging loops.

---

## Environment Variables

Environment variables override values in `config.json` and control runtime paths and optional security gates:

| Variable | Description |
| :--- | :--- |
| `GOOGLE_API_KEY` | API key for Gemini LLM and embedding calls. |
| `EEG_DATA_DIR` | Host/container directory containing EEG datasets (default: `./data`). |
| `ADMIN_API_KEY` | Optional secret; when set, `DELETE /api/runs/{run_id}` requires a matching `X-Admin-Key` header. |
| `LLM_PROVIDER` | Overrides `llm_provider` (`"gemini"` or `"vllm"`). |
| `EMBEDDING_PROVIDER` | Overrides `embedding_provider` (`"gemini"`, `"local"`, or `"vllm"`). |
| `GATEWAY_URL` | Overrides `sandbox.gateway_url`. |
| `WS_GATEWAY_URL` | Overrides `sandbox.ws_gateway_url`. |
| `JUPYTER_TOKEN` | Overrides `sandbox.jupyter_token`. |
| `SANDBOX_TIMEOUT` | Overrides `sandbox.timeout` in seconds. |
