# EEG-ADK Multi-Agent System: Agent Roles and Orchestration

This document outlines the architecture, roles, and interactions of the autonomous agents within the EEG-ADK Multi-Agent System, and how they interface with the web-based runtime and frontend client.

The system is built on a **State-Graph orchestration framework** (powered by LangGraph) combined with Google ADK methodology. This ensures memory-safe operations, recursive debugging, and verifiable quality assurance for complex MNE-Python workflows.

---

## 1. Core Agents

The system delegates specialized tasks to three primary agents, each configured with highly specific system prompts and tools.

![Agent Roles and Orchestration](docs/images/agent_orchestration.png)

### 🧠 Lead Planner (Strategist)
- **Role:** Neuroinformatics & Workflow Design
- **Source File:** `src/agents/planner.py`
- **Core Function:** Translates vague user descriptions (e.g., "clean the N400 data") and Phase 0 pre-extracted `raw_metadata` into concrete, technical MNE-Python analysis plans (raising a clear error if 3 generation attempts fail malformation checks).
- **Key Behaviors:** 
  - Scans raw data file headers using the `metadata_extractor` tool (for single files) or the `bids_inspector` tool (for BIDS datasets/directories) to understand subjects, tasks, channels, and triggers without fully loading the data.
  - Queries the offline Vector Database (`scientific_rag`) to automatically populate missing standard parameters (like standard filter cutoffs).
  - Outlines multi-subject loop and grand average architectures for group analyses, guided by the shared sandbox capabilities & resource-limits manifest (`src/utils/sandbox_env.py`: installed libraries, pre-baked `fsaverage`, headless `Agg` plotting, `24g` RAM, and `300s` cell timeout).
  - Outputs a structured Analysis Plan that is presented to the user for Human-in-the-Loop (HITL) approval (via terminal inputs or custom Next.js UI cards) before any code executes.

### 💻 Executor (Programmer)
- **Role:** Code Generation & Execution
- **Source File:** `src/agents/executor.py`
- **Core Function:** Writes and runs MNE-Python scripts to fulfill the Analysis Plan.
- **Key Behaviors:**
  - Operates safely inside a **Stateful Jupyter Sandbox** via the `stateful_jupyter_exec` WebSocket tool. Data loaded in previous turns is retained in memory.
  - Receives the shared sandbox capabilities manifest (`src/utils/sandbox_env.py`) covering pre-installed libraries (`mne`, `mne-bids`, `mne-connectivity`, `mne-bids-pipeline`, `nibabel`, `pooch`, `h5io`, `edfio`, `nilearn`, `scipy`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`), pre-cached `fsaverage`, headless 2D plotting (`MPLBACKEND=Agg`), `24g` RAM / `300s` per-cell timeout constraints, and moderate plot DPI / concise stdout discipline.
  - Adheres strictly to memory-safe constraints (`preload=False` and `MNE_MEMMAP_MIN_SIZE='10M'`) to prevent Out-Of-Memory (OOM) crashes on local hardware.
  - Recursively debugs and self-corrects: If an execution returns an error traceback, it analyzes the error, consults RAG or queries the internet via `web_search`, and rewrites the logic autonomously.

### 👁️ Critic (Reviewer & QA)
- **Role:** Quality Assurance & Reviewer
- **Source File:** `src/agents/critic.py`
- **Core Function:** Acts as a Multimodal Vision-Language Model (VLM) reviewer that validates the Executor's results, code correctness, and plan adherence.
- **Key Behaviors:**
  - Reviews the original `user_directive`, plus head/tail-bounded `analysis_plan` (`MAX_CRITIC_PLAN_CHARS`), `executed_code_blocks` (`MAX_CRITIC_CODE_CHARS`), and `execution_logs` (`MAX_CRITIC_LOGS_CHARS`), and visually inspects generated Base64 plots (validated, downscaled, and capped via `critic.max_images`, `critic.max_image_bytes`, and `critic.max_image_dim`).
  - Performs critical checks:
    - **Adherence to Plan:** Ensures the executed code conforms to the planned methodology.
    - **Memory Safety & Sandbox constraints:** Checks that `preload=False`, `MNE_MEMMAP_MIN_SIZE` configuration, sandbox RAM/timeout limits, moderate plot DPI, concise stdout, and loop-level memory management (`gc.collect()`, Matplotlib closure) are followed.
    - **Library Auditing:** Audits imports against the shared `SANDBOX_PACKAGES` allowlist (`get_allowed_library_summary()`).
    - **SNR & Artifact Validation:** Audits plots for ocular, muscle, and bad-channel artifacts.
  - Returns `REJECT` alongside detailed feedback if any code checks fail or artifacts remain, routing control back to the Executor.
  - Returns `APPROVE` when acceptable, synthesizing a final, manuscript-ready Methods & Results section based on the actual executed code.

---

## 2. Agent Tools

The agents interact with the environment and external knowledge bases using eight specialized tools:

1. **`metadata_extractor` (`src/tools/metadata_extractor.py`)**: A fast utility that peeks into raw EEG file headers (supporting `.fif`, `.set`, `.edf`, `.bdf`, `.vhdr`) to extract critical dimensions, classify channel types (EEG vs EOG vs Stimulus), and extract bounded channel names (`ch_names[:64]`, `ch_names_truncated`), normalized events/annotations (`[:50]`, `annotations_truncated`), and digital triggers (`[:50]`) without loading large binary arrays.
2. **`bids_inspector` (`src/tools/bids_inspector.py`)**: A directory-scanning microservice that parses BIDS dataset formats (`dataset_description.json`, `sub-*` folders), extracts subject lists, and captures representative EEG headers.
3. **`scientific_rag` (`src/tools/rag_search.py`)**: An offline RAG system powered by ChromaDB. It searches dual collections: scientific neuroimaging methods (including methods sections from EEG papers and textbooks for best-practice processing conventions) and the MNE-Python API documentation (for syntax), bounding parent document excerpts (`MAX_RAG_DOC_CHARS`) and total returned output (`MAX_RAG_TOTAL_CHARS`).
4. **`dataset_explorer` (`src/tools/dataset_explorer.py`)**: A dataset utility that lists directories recursively matching patterns, reads text configuration files (READMEs, JSON/TSV sidecars) within clamped byte limits (`MAX_READ_BYTES`), and performs automatic consistency checks across files (validating matching sampling rates, channel counts, and names).
5. **`stateful_jupyter_exec` (`src/tools/jupyter_exec.py`)**: A WebSocket client (`response_format="content_and_artifact"`) that sends code strings to a persistent Dockerized Jupyter Kernel gateway, verifying and reusing the active kernel across turns while keeping Base64 PNG plots in tool artifacts (out of LLM token context), stripping ANSI codes, discarding partial inline plots from failed cells, bypassing local proxy env vars for internal/loopback gateways, and suppressing parent LangChain callbacks on internal sandbox environment probes (`probe_sandbox_environment`).
6. **`web_search` (`src/tools/web_search.py`)**: A web search utility powered directly by `ddgs` (DuckDuckGo) that allows the Executor agent to retrieve API documentation, function syntax, and coding examples for third-party libraries (e.g. pandas, scikit-learn, scipy) and debug sandbox errors.
7. **`read_reference_run_file` (`src/tools/reference_run_reader.py`)**: A utility that allows the Planner and Executor agents to inspect previous reference runs' code execution scripts, final reports (bounded via `max_chars` / `MAX_REFERENCE_FILE_CHARS`, prioritizing primary findings before audit appendices), and run memories, resolving either a `thread_id` or a custom run name via `runs_index`. Paired with priority-ordered `format_reference_run_for_prompt` (keeping compact `methodology` and `artifacts` ahead of truncated prose and omitting raw channel dumps) and `load_confined_reference_memory` so discovered references automatically promote into `AgentState` (`reference_run` + `reuse_mode`) for downstream Executor and Critic turns.
8. **`search_past_runs` (`src/tools/reference_run_reader.py`)**: Bound to Planner so free-text mentions of past analyses or partial run names can search `runs_index` (`search_runs` with bounded `limit` and summary length) and disambiguate matching runs before planning.

---

## 3. Orchestration & State Graph

The interaction between the agents is strictly governed by a LangGraph state machine (`src/graph/workflow.py`). 

1. **Initialization:** The state initializes with the user's `user_directive`, extracted `raw_metadata`, and an optional `reference_run` memory object parsed from a past session.
2. **Planning:** The Planner formulates the `analysis_plan`.
3. **Human-in-the-Loop (HITL):** Execution explicitly pauses here. The user must review the plan:
   * **In CLI Mode:** The user is prompted in the shell to press `ENTER` to approve, type feedback to revise, or type `reject` to abort.
   * **In Web UI Mode:** The state is set to `awaiting_hitl`. The FastAPI backend streams this state change over WebSockets. The frontend UI renders an interactive **Plan Review** card with **Approve**, **Edit** → **Request Plan Revision** (with feedback), and **Reject** actions.
   * **Plan Revision Loop:** When feedback is submitted via **Request Plan Revision**, the backend updates the graph state with `planner_feedback` and loops back to the **Lead Planner** agent to generate a revised analysis plan. When **Approve** is clicked, the state is marked as approved and execution proceeds to the **Executor** (while **Reject** emits a `rejected` event and stops cleanly without launching execution).
4. **Execution Loop:** 
   - The Executor generates and runs code inside the sandbox (tagging `executed_code_blocks` with 1-based `iteration`), streaming live progress to the Web UI while `AgentProgressCallbackHandler` updates phase transitions (`executor` ↔ `critic`) accurately.
   - The Critic reviews the outputs.
   - If execution fails or the Critic rejects the output (e.g., poor data quality or unhandled errors), control loops back to the Executor up to `executor.max_retries` (capping both `error_count` and `retry_count` so non-crashing rejections never loop infinitely).
5. **Finalization:** Once the Critic approves, the graph terminates, and the final state (containing the exact methodology and plots) is saved as a complete report along with a structured `run_memory.json` memory file.

---

## 4. LLM Factory Architecture

To maintain flexibility between local deployment and cloud scalability, agent initialization is routed through an LLM Factory (`src/agents/llm_factory.py`).

By configuring `config.json` or environment variables (e.g., `LLM_PROVIDER`, `<ROLE>_LLM_PROVIDER`, `EMBEDDING_PROVIDER`), the agents can seamlessly switch globally or per-role between:
- **Cloud Multimodal Backends:** Google Gemini (active root `config.json` per-role defaults: `planner` & `critic` → `gemini-4-neon`, `executor` → `gemini-4-hydrogen`, top-level `gemini_model` / `summarizer` fallback → `gemini-3.5-flash`), OpenRouter (`qwen/qwen4-max`, `minimax/minimax-m4`), Alibaba Cloud DashScope (`qwen4-max`), and MiniMax (`MiniMax-M4`).
- **Local / OpenAI-Compatible Backends:** vLLM instances or generic OpenAI-compatible endpoints (`openai_compatible`), plus optional `local` HuggingFace embeddings.
- **Embeddings & Reasoning Safeguards:** `get_embeddings()` remains strictly decoupled from `llm_provider` so `./chroma_data` stays compatible with `models/gemini-embedding-001`; `src/utils/llm_output.py` strips `<think>`/`<reasoning>` blocks and validates Critic `APPROVE`/`REJECT` leads cleanly; and `src/agents/critic.py` validates/downscales base64 PNG plots and enforces `critic.max_images`.

---

## 5. State Persistence & Audit Trails

To ensure maximum transparency, reproducibility, and auditability, the system replaces ephemeral in-memory checkpointing with persistent session logging:

1. **Persistent Checkpoints (`logs/checkpoints.sqlite`):** Execution states are persisted via a shared `SqliteSaver` (`WAL` + `INCREMENTAL` auto-vacuum) keyed by unique `thread_id` (`run_YYYYMMDD_HHMMSS_uuid`) with optional custom `name`; intermediate checkpoint/write rows are pruned after finalization (`prune_intermediate_checkpoints`) to bound database growth, and partial execution artifacts (`executed_code_blocks`, `generated_plots`) + deterministic fallback summaries are persisted on failure or cancellation (`_persist_partial_run_artifacts`).
2. **Runs Database Index (`logs/checkpoints.sqlite`):** Active, failed/cancelled (including uncaught Phase 1/3 errors in `main.py`), and completed runs are indexed in the `runs_index` table (including `name`, `failure_reason`, `summary`, `reference_run_id`, `reference_run_ids`, and `is_template` columns; mirrored in `run_memory.json`). This allows the backend to serve searchable `/api/runs` queries (with `templates_only` filtering), return sanitized `GET /api/runs/{run_id}/memory` previews, resolve runs by ID or name, reconcile orphaned active runs as `failed` on startup (`mark_interrupted_runs`), and cleanly delete past runs (removing `output/{run_id}/` first, then pruning `runs_index`, `checkpoints`, and `writes`).
3. **Web Session Hydration:** When a client opens a session page (e.g. `http://localhost:3000/run/{thread_id}`), the FastAPI backend queries the SQLite checkpoints and `runs_index`, hydrates the frontend client, and opens finished runs directly on the **Summary** tab.
4. **RAG Provenance Auditing:** All scientific queries, retrieval contexts, and documentation excerpts populated by `scientific_rag` are tracked inside the `rag_history` list. This enables researchers to verify the origin of all inferred parameters.
5. **Executable Code Aggregation (`output/{thread_id}/analysis_pipeline.py`):** Successful Python code blocks executed in the stateful Jupyter sandbox are compiled into a standalone, reproducible MNE-Python script at the end of the execution run (with backslash/triple-quote docstring sanitization via `_sanitize_docstring_text`).
6. **Reader-First Audit Reporting (`output/{thread_id}/final_report.md`):** Places the **Executive Summary**, **Methods, Results & Quality Assurance**, and **Visual Artifacts** first, followed after `<!-- AUDIT_APPENDIX_START -->` by the **Detailed Audit & Provenance** section (original user directive, extracted raw metadata, executed plan, RAG logs, and full sandbox code execution traces formatted with dynamic backtick fences, ANSI stripping, and bounded log lengths). `GET /api/runs/{run_id}/report` splits these into `primary_report` and `audit_details` for both new and legacy reports.
