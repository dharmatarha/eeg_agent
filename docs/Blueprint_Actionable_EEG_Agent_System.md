# **Blueprint: Actionable EEG-ADK Multi-Agent System**

**Version:** 5.0 (Containerized Microservices & Web Interface)  
**Target:** High-Performance Local Workstation (License-Free / CPU or GPU)  
**Orchestration Paradigm:** State-Graph Multi-Agent Orchestration (powered by LangGraph) integrated with Google ADK, exposed via FastAPI, and controlled through a React/Next.js Web UI.

---

## **1\. Core Objectives: EEG-ADK Methodology**

The primary goal of this multi-agent architecture is to mitigate the inherent instability and reproducibility crisis in conventional EEG workflows. Key drivers include:

1. **Synthesizing Procedural Automation:** Reducing researcher overhead by automating the generation of boilerplate code for ingestion, signal filtering, epoching, and visualization.  
2. **Intelligent Parameter Inference:** Leveraging scientific RAG to function as an expert assistant, autonomously populating standardized research parameters (such as P300 filter specifications) when user input is underspecified.  
3. **Adaptive Script Rectification:** Maintaining execution flow through iterative self-debugging; the system dynamically resolves syntax errors or memory bottlenecks rather than halting at the first failure.  
4. **Verified Auditability & Persistence:** Ensuring every computational decision and inference is persisted to SQLite (`logs/checkpoints.sqlite`), indexing active and completed runs in the database to enable instant sidebar navigation, and producing a standalone, runnable script (`output/{thread_id}/analysis_pipeline.py`) alongside a manuscript-ready final audit report (`output/{thread_id}/final_report.md`) that documents exact RAG queries, code blocks executed, and validation steps.
5. **Zero-Setup Containerization:** Utilizing Docker Compose to bundle the frontend, backend, vector database, and sandbox environment into a single, portable application requiring zero configuration.

---

## **2\. System Architecture & Containerized Services**

The system operates as a decoupled microservices architecture coordinated via a Docker network:

* **`frontend` (Next.js client-server on port 3000):** A custom dark-themed dashboard written in TypeScript/React using `next/font/google` for optimized font rendering and `assistant-ui`'s `ExternalStoreRuntime`. Serves a central tabbed workspace separating **Summary** (shown first for finished runs), **Chat & Planning**, **Code Execution**, **Generated Plots**, and **Final Report** (primary results first with a collapsible **Detailed Audit & Provenance** appendix), alongside a searchable run-history sidebar.
* **`backend` (FastAPI bridge on port 8000):** Python 3.12-slim service coordinating LangGraph state-machine execution, live WebSocket streaming (sequenced `seq` events, custom run-name resolution, and atomic log replay), configurable `CORS_ORIGINS`, REST endpoints for browsing files, run naming/search/deletion, SQLite checkpoint hydration, and optional `INSTALL_INGEST=true` Docling support.
* **`sandbox` (Jupyter Kernel Gateway on port 8888):** Slim CPU `python:3.12-slim` default image (or optional CUDA image via `docker/docker-compose.gpu.yml` + `docker/Dockerfile.sandbox.gpu`) providing a stateful, isolated workspace containing `mne`, `mne-bids`, `mne-connectivity`, `mne-bids-pipeline`, `nibabel`, `pooch`, `h5io`, `edfio`, `nilearn`, headless `MPLBACKEND=Agg`, pre-baked `fsaverage`, and persistent kernels (`--KernelGatewayApp.list_kernels=True`).
* **Vector Knowledge Base (`./chroma_data`):** Embedded local ChromaDB + KV parent docstore mounted read-write into `backend`, holding the RAG knowledge collections for paper methods and MNE API syntax.

---

## **3\. System Architecture: State-Graph Orchestration**

The orchestration is built on a **State-Graph framework**, where a shared "State" dictionary is maintained and updated by each node, while Google ADK defines the individual agents and their tools.

* **State Object:** Maintains fields for `user_directive`, `data_path`, `raw_metadata`, `reference_run`, `analysis_plan`, `plan_approved`, `planner_feedback`, `execution_logs`, `generated_plots`, `error_count`, `retry_count`, `critic_feedback`, `is_approved`, as well as tracking fields `rag_history` (RAG citations) and `executed_code_blocks` (sandbox execution logs tagged with 1-based `iteration`).
* **Persistence & Session Isolation:** Uses a shared, cached LangGraph `SqliteSaver` (`WAL` + `INCREMENTAL` auto-vacuum) to maintain state checkpoints across interruptions, prunes intermediate checkpoints after finalization (`prune_intermediate_checkpoints`), and pairs with `runs_index` for sidebar navigation. Each execution uses a unique timestamped thread ID (`run_YYYYMMDD_HHMMSS_uuid`) and optional custom `name`.
* **Recursion Limits:** Hardcoded execution caps (`executor.max_retries`, default `5`) bound both runtime errors (`error_count`) and repeated Critic rejections (`retry_count`), cleanly terminating to `END` and report finalization rather than looping indefinitely.

---

## **4\. Multi-Agent Architecture (Core Agents)**

| Agent Role | Primary Responsibilities | Key Behaviors & Constraints |
| :---- | :---- | :---- |
| **Lead Planner (Strategist)** | Neuroinformatics & Workflow Design | Translates user methods into a technical pipeline; halts for user approval before execution; uses offline RAG to infer missing parameters. |
| **Executor (Programmer)** | Code Generation & Execution | Writes MNE-Python scripts; operates within a Stateful Jupyter Sandbox; implements memory-safe loading; self-corrects based on error logs and web searches. |
| **Critic (Reviewer)** | Quality Assurance & Reviewer (VLM) | Must be a Multimodal Vision-Language Model. Reviews user directive, plan, code, logs, and plots. Validates results against the plan, checks memory-safety constraints, audits libraries, and inspects plots for SNR/artifacts; synthesizes Methods and Results. |

---

## **5\. Refined Tool Specifications**

The following tools are registered via Google ADK to facilitate high-fidelity EEG processing.

| Tool Name | Input Parameters | Realistic Implementation Strategy |
| :---- | :---- | :---- |
| **scientific\_rag** | query (str), paradigm (str), target (str) | Cached ChromaDB collections (`neuroimage_methods` + `neuroimage_api` with local KV parent docstore), pre-populated with neuroimage methods papers, textbooks, and MNE-Python docs. Avoids live API rate limits and hallucinations. |
| **stateful\_jupyter\_exec** | code\_string (str) | Connects to a Dockerized Kernel Gateway via WebSocket (`response_format="content_and_artifact"`), synchronizing on both `execute_reply` and `iopub` `idle` to keep Base64 `image/png` plots out of LLM token context, strip ANSI codes, discard partial plots on cell failure, bypass local proxy env vars for internal gateways, and keep variables safely in RAM. |
| **metadata\_extractor** | file\_path (str) | Peeks into EEG headers (`mne.io.read_raw(..., preload=False)`) to dump bounded channel names, sampling frequency, triggers, and annotations to JSON, strictly confined within `DATA_DIR`. |
| **bids\_inspector** | bids\_root (str) | Crawls BIDS dataset structures (ignoring `derivatives`/`tmp` components), extracts subject lists, captures representative MNE raw headers mapped to `/mnt/data/...`, and enforces `DATA_DIR` containment. |
| **dataset\_explorer** | action (str), path (str), pattern (str), max\_bytes (int) | Lists files, reads UTF-8 text sidecars with exact clamped byte-limit truncation, and verifies cross-file header consistency strictly inside `DATA_DIR`. |
| **web\_search** | query (str) | `ddgs` DuckDuckGo search client to query API docs or troubleshoot error messages inside the sandbox. |
| **read\_reference\_run\_file** | filename (str), reference\_thread\_id (str), max\_chars (int) | Inspects previous reference runs' code execution scripts and bounded final reports (resolving by Run ID or custom Run Name, prioritizing primary results before audit appendices) to reuse parameters. |

---

## **6\. Operational Workflow Execution**

The practical deployment of the system follows a **Human-in-the-Loop (HITL)** state-graph trajectory as detailed below:

**Step 1: Data & Task Ingestion**
* The researcher opens the web dashboard, browses files mounted under `data/`, and selects a file or BIDS root.
* The researcher optionally enters a custom **Run Name**, writes a high-level natural language directive, and uses the searchable **Reference Run** picker if reusing parameters from a past run.

**Step 2: Analysis Planning & RAG Research**
* Phase 0 extracts file/BIDS headers into `raw_metadata`, which is injected directly into the **Planner Agent** prompt alongside any referenced run memory.
* If bandpass/parameter requirements are missing, the system queries the local vector DB to integrate standards into a formal Analysis Plan.
* A structured markdown Analysis Plan is generated.

**Step 3: Human-in-the-Loop Validation**
* State execution pauses and transitions to `awaiting_hitl`.
* The Web UI displays the plan along with a **Plan Review** card (or terminal prompt in CLI mode).
* The researcher can click **Approve** (to resume execution), **Edit** → **Request Plan Revision** (sending `planner_feedback` back to the Planner for a revised plan), or **Reject** (emitting a dedicated `rejected` event and aborting cleanly without entering execution).

**Step 4: Stateful Computation & Recursive Debugging**
* The **Executor Agent** initiates MNE-Python operations within the stateful Jupyter kernel sandbox.
* If a runtime error occurs, the Executor captures the traceback, queries MNE syntax docs via RAG or Web Search, and rewrites the logic autonomously within `executor.max_retries`.

**Step 5: VLM-Based Quality Assurance**
* Jupyter outputs Base64 ERP and Topomap visualizations, which are transmitted live to the **Critic Agent** while the UI switches to the live `critic` review status.
* The Critic visually audits the plots. If artifacts persist, the Critic rejects the state (preserving each `attempt` card in the UI) and demands a re-run until approved or `retry_count >= max_retries`.

**Step 6: Reporting & Synthesis**
* Upon Critic approval, the graph consolidates all actions into a final data package, including an auto-generated short run summary.
* The researcher receives processed datasets, visual plots, a standalone compiled Python script (`output/{thread_id}/analysis_pipeline.py`), and a reader-first audit report (`output/{thread_id}/final_report.md`) whose primary Executive Summary and Methods/Results are presented ahead of the collapsible Detailed Audit & Provenance appendix.
* Active and past runs can be searched, renamed, inspected on the **Summary** tab, or deleted via the Web UI sidebar or inspected via the `scripts/inspect_run.py` CLI utility.

---

## **7\. Edge Cases & Safety Protocols**

* **Memory Limits:** The Executor's system prompt MUST explicitly require the use of `mne.set_config('MNE_MEMMAP_MIN_SIZE', '10M')` and `preload=False` memory mapping techniques to ensure the local Docker container avoids Out-Of-Memory (OOM) crashes.  
* **Path Confinement:** Both the FastAPI backend API (`_resolve_safe_data_path`, `_resolve_safe_run_dir`) and all agent file tools (`resolve_host_path`) strictly enforce `os.path.realpath` + `os.path.commonpath` containment inside `DATA_DIR` / `OUTPUT_DIR`, blocking traversal, sibling-prefix bypasses, and symlink escapes.
* **Corrupt Triggers:** If the metadata\_extractor finds 0 triggers, the Planner must dynamically shift strategy to prompt the user for an external events file (e.g., `.vmrk` or `.csv`).
* **Network Failures:** In the event of temporary network or WebSocket disconnects between the browser and FastAPI backend, the backend persists execution checkpoints in SQLite, performs atomic sequenced (`seq`) replay on reconnect, and the UI runs bounded automatic reconnect retries alongside full hydration on reload.

---

## **8\. Technical Setup & Deployment Guide**

### **1. Configure Environment Credentials**
Create a `.env` file at the root of the project:
```env
GOOGLE_API_KEY=your_google_api_key_here
# Optional: omit to use ./data automatically, or provide an absolute path for Docker Compose
# EEG_DATA_DIR=/abs/path/to/eeg_data
# Optional: alternative LLM provider keys (Gemini embeddings still use GOOGLE_API_KEY)
# OPENROUTER_API_KEY=your_openrouter_key
# DASHSCOPE_API_KEY=your_dashscope_key
# MINIMAX_API_KEY=your_minimax_key
# Optional: gate DELETE /api/runs/{run_id} behind X-Admin-Key
# ADMIN_API_KEY=your_admin_secret
# Optional: comma-separated CORS origins for LAN/remote access
# CORS_ORIGINS=http://192.168.1.50:3000
```

### **2. Prepare Data and RAG Vector Database**
Before running the services, you must prepare the data folder and ingest the neuroinformatics reference knowledge base into Chroma DB on your host (or inside the backend container):

* **Ingest RAG Documents**:
  Make sure your `.env` contains the Gemini API key, then run:
  ```bash
  pip install -e ".[ingest]"
  python scripts/ingest_rag_data.py
  ```
  This creates the `./chroma_data` directory populated with layouts, summaries, and hierarchical indexes of standard neuroimaging papers and textbooks.
* **Organize EEG Data**:
  Place your EEG raw recordings under `./data`. Organize BIDS datasets under subfolders (e.g., `./data/ds004408/`).

### **3. Deploy with Docker Compose**
Start all containerized microservices:
```bash
docker compose -f docker/docker-compose.yml up -d --build
```
Optional overlays: add `-f docker/docker-compose.gpu.yml` for NVIDIA GPU sandbox support (`Dockerfile.sandbox.gpu`), or `-f docker/docker-compose.freesurfer.yml` to mount a host FreeSurfer installation read-only.
* **Web Dashboard (Next.js)**: `http://localhost:3000` (auto-detects `<browser-host>:8000` on LAN unless `NEXT_PUBLIC_API_URL` is pinned)
* **API Bridge (FastAPI)**: `http://localhost:8000`
* **Sandbox Gateway (Jupyter)**: Runs internally on port `8888`
* **Vector Knowledge Base**: Embedded local ChromaDB + docstore under `./chroma_data` (mounted into `backend`)

### **4. Run Locally (Workstation Development Mode)**
If running outside containers:
```bash
# Install core, web, and test dependencies
pip install -e .
pip install -r requirements-web.txt
pip install -r requirements-dev.txt

# Start only the sandbox container
cd docker && docker compose up -d sandbox && cd ..

# Run FastAPI backend
python -m uvicorn src.web.server:app --reload --host 127.0.0.1 --port 8000

# Start UI
cd ui && npm install && npm run dev
```