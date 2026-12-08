# EEG-ADK Multi-Agent System

This repository implements a multi-agent AI system designed to automate processing, filtering, and reporting workflows for EEG data. It utilizes a state-graph orchestration framework (LangGraph) combined with a sandbox container to run MNE-Python code. The system provides a command-line interface (CLI) and a web-based dashboard (React/Next.js).

---

## Architecture Overview

The system consists of three agents cooperating via a shared, persistent state and orchestrated as containerized services:

```mermaid
graph TD
    subgraph "Host Machine / Client Browser"
        Browser["EEG-ADK Analysis Studio<br/>(React / Next.js Client on Port 3000)"]
        HostData["Raw Data Directory<br/>(./data)"]
        HostOut["Outputs Directory<br/>(./output)"]
        HostLogs["State Database / Checkpoints<br/>(./logs)"]
    end

    subgraph "Containerized Services (Docker Compose Network)"
        Frontend["frontend Container<br/>(Node 20 / Next.js Server)"]
        Backend["backend Container<br/>(Python 3.12 / FastAPI Server)"]
        Sandbox["sandbox Container<br/>(Python 3.12 CPU / Optional GPU Jupyter Gateway)"]
        Chroma["chromadb Container<br/>(Chroma DB Store)"]
    end

    Browser -->|HTTP / WebSockets| Frontend
    Browser -->|REST API / WebSockets on Port 8000| Backend
    Backend -->|REST / WebSocket on Port 8888| Sandbox
    Backend -->|Local FS Read/Write| Chroma

    HostData -->|Mounted read-only| Backend
    HostData -->|Mounted read-only| Sandbox
    HostOut -->|Mounted read-write| Backend
    HostOut -->|Mounted read-write| Sandbox
    HostLogs -->|Mounted read-write| Backend
```

### 1. Agents
* **Planner:** Parses user directives and Phase 0 pre-extracted `raw_metadata` to generate an MNE-Python processing plan. It utilizes the **Dataset Explorer**, **Metadata Extractor**, or **BIDS Inspector** (all strictly confined within `DATA_DIR`) to extract dataset info, channels, and triggers, and references the **Scientific RAG** tool to look up processing parameters from neuroimaging papers and textbooks.
* **Executor:** Generates and executes Python code matching the approved plan. It runs code inside the **Sandbox** container (via Jupyter Kernel Gateway with persistent kernel reuse, synchronized on both `execute_reply` and `iopub` `idle`). It uses memory-safe options (`preload=False`, `gc.collect()`, `plt.close('all')`) to manage memory and recovers from runtime errors or Critic rejections up to `executor.max_retries` (default `5`) using tracebacks, RAG, and Web Search (`ddgs`).
* **Critic:** A Vision-Language Model (VLM) that audits code correctness, memory constraints, and output plots (checking for artifacts and signal quality). It approves the output or rejects it back to the Executor with feedback.

### 2. Interfaces
* **FastAPI Backend Server (`src/web/server.py`):** Serves REST endpoints for file browsing, run creation, run naming/renaming (`PATCH /api/runs/{run_id}`), run search (`GET /api/runs?q=...`), on-demand summary regeneration (`POST /api/runs/{run_id}/summary`), active-run cancellation (`POST /api/runs/{run_id}/cancel`), and permanent deletion (`DELETE /api/runs/{run_id}`, optionally gated by `ADMIN_API_KEY`). It streams logs and plots via WebSockets, maintains `logs/checkpoints.sqlite` (`runs_index` + LangGraph checkpoints), and reconciles interrupted runs on startup.
* **Next.js UI (`ui/`):** A web-based workspace. Powered by `assistant-ui`, it provides:
  * A file browser matching the mounted data folder, optional custom **Run Name** input, and a **searchable Reference Run** picker.
  * A central tabbed workspace with **Summary** (shown first for finished runs with an auto-generated short summary), **Chat & Planning**, **Code Execution**, **Generated Plots**, and **Final Report** (displaying the concise primary report first and a collapsible **Detailed Audit & Provenance** appendix underneath).
  * Interactive **Plan Review** cards to approve or request revisions to the Planner's plan.
  * A searchable sidebar showing **Active Runs** (with live phase badges) and **Past Runs** (displaying run names, summaries, and delete confirmation).

---

## RAG Database Architecture

The system uses ChromaDB alongside a local filesystem key-value store to lookup parameters and API usage:

```mermaid
graph TD
    subgraph Ingestion Pipelines
        A[Scientific Papers PDF] -->|Docling / Fallback PyPDF| B[HybridChunker / TextSplitter]
        B --> C[LLM Summarization full text]
        C -->|Inject Summary Metadata| D[(Chroma: neuroimage_methods)]
        
        E[Textbooks PDF] -->|Docling / Fallback PyPDF| F[HybridChunker / TextSplitter]
        F -->|Inject Book Title Metadata| D
        
        G[MNE-Python API Docs TXT/MD] -->|TextLoader| H[Parent Splitter 2000]
        H -->|Local KV Storage| I[(Persistent Docstore)]
        H -->|Child Splitter 400| J[(Chroma: neuroimage_api)]
    end

    subgraph Retrieval Flow
        K[Planner Query] -->|scientific_rag tool| L{Target Filter}
        L -->|methods / both| M[Similarity Search k=5]
        M --> D
        D -->|Return Excerpts + Summaries| N[Combined Text Payload]
        
        L -->|api / both| O[Child Vector Match]
        O --> J
        J -->|Parent Document Resolution| I
        I -->|Return Top 3 Full Parents| N
    end
```

#### 1. Scientific Papers (`rag_docs/articles/`)
* **Purpose:** Supplies experimental design details (frequencies, epoch offsets, ICA details).
* **Ingestion:** Parsed via IBM Docling (`HybridChunker`, `docling_max_tokens: 512`) with `pypdf` + `RecursiveCharacterTextSplitter` (`2,000` chars) fallback. Chunks are tagged with a global summary generated by the LLM.
* **Retrieval:** Combines matched chunks (`methods_k: 5` in `config.json`) and the global summary to provide context to the Planner.

#### 2. Reference Textbooks (`rag_docs/books/`)
* **Purpose:** Supplies theoretical concepts and formulas.
* **Ingestion:** Parsed via IBM Docling (`docling_max_tokens: 512`, `pypdf` fallback `3,000` chars) and tagged with the textbook title.

#### 3. API Documentation (`rag_docs/mne_python_docs/`)
* **Purpose:** Supplies MNE class, function signatures, and examples.
* **Parent-Child Indexing:** Child chunks (400 characters) are embedded in `neuroimage_api` for similarity search, resolving to the full parent chunks (2,000 characters) stored in a local directory (`chroma_data/docstore/`).

---

## Prerequisites

* **Docker** and **Docker Compose**
* **Python 3.10+** (if running commands directly on the host)
* **Google Gemini API Key** (configured as an environment variable in `.env`)

---

## Quickstart Data Setup

Before running the application, you need to populate the `./data` directory with your EEG datasets. The directory structure must match the following guidelines:

### A. Directory Structure
* **Single EEG Files**: Place files (e.g., `.fif`, `.edf`, `.bdf`, `.set`) directly inside the `./data` folder on your host:
  ```text
  ./data/
  ├── sample.fif
  └── recording.edf
  ```
* **BIDS Datasets**: Must be placed in their own subdirectories inside `./data`. A BIDS directory is automatically identified if it contains a `dataset_description.json` and subject folders starting with `sub-`:
  ```text
  ./data/
  └── ds004408/
      ├── dataset_description.json
      ├── participants.tsv
      ├── sub-001/
      │   └── eeg/
      │       ├── sub-001_task-listening_run-01_eeg.vhdr
      │       ├── sub-001_task-listening_run-01_eeg.vmrk
      │       └── sub-001_task-listening_run-01_eeg.eeg
      └── sub-002/
  ```
* **Non-BIDS / Custom Directories**: You can also structure datasets in custom directories (e.g. `subject0/`, `subject1/`) containing subject-specific files. If you select a non-BIDS directory in the web UI, the backend will scan for files directly within it, select a representative EEG file to extract raw headers, and supply the list of files to the Planner/Executor for processing.

### B. Getting Sample Data
For testing, you can download:
1. **MNE-Python Sample Dataset**: A standard single-subject recording (`sample_audvis_raw.fif`) can be downloaded using MNE-Python's built-in downloader or directly from [MNE's sample data repository](https://mne.tools/stable/overview/datasets_index.html#sample).
2. **BIDS Auditory Dataset (ds004408)**: You can fetch the auditory BIDS dataset using Datalad (`datalad install https://github.com/OpenNeuroDatasets/ds004408.git`) or download it directly from [OpenNeuro](https://openneuro.org/datasets/ds004408).

---

## Preparing the Knowledge Base (RAG Ingestion)

The system relies on an offline Chroma DB instance populated with academic papers, textbooks, and MNE documentation. The Docker stack mounts the host-side `./chroma_data` directory. If it is empty, the agents will not have access to best-practice research parameters or API syntax.

> **Compatibility Requirement:** The existing `./chroma_data` knowledge base is embedded with `models/gemini-embedding-001` (`embedding_provider: "gemini"`). Keeping Gemini embeddings enabled (with a valid `GOOGLE_API_KEY`) is a **hard requirement** for querying the existing knowledge base—even if you configure a different provider for chat/planning/coding—unless you perform a full re-ingestion with a different embedding model.

1. **Verify Source Documents**:
   The raw source documents are already pre-loaded in the repository:
   * **Scientific Articles**: `rag_docs/articles/` (PDFs)
   * **Reference Textbooks**: `rag_docs/books/` (PDFs)
   * **MNE API Reference**: `rag_docs/mne_python_docs/` (TXT/MD)

2. **Configure Environment Credentials**:
   Ensure you have a `.env` file in the root directory with a valid Gemini key (used for embeddings and summarization):
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

3. **Run the Ingestion Script**:
   Install the package with the optional `ingest` extras on your host (for IBM Docling layout-aware PDF parsing and MNE doc scraping) and execute the ingestion script to populate `./chroma_data`:
   ```bash
   pip install -e ".[ingest]"
   python scripts/ingest_rag_data.py
   ```
   *(Lightweight runtime installs without `.[ingest]` still work and automatically use the `pypdf` fallback parser.)*
   *Note: Ingestion uses layout-aware chunking and LLM summarization. It may take several minutes depending on your internet connection and API rate limits.*

4. **Adding Custom Documents (Incremental Updates)**:
   Advanced users can place their own neuroimaging reference papers (PDFs) into `rag_docs/articles/` or textbooks into `rag_docs/books/`.
   The ingestion script is incremental (it automatically skips files that have already been processed). If you are using the dockerized stack (`./rag_docs` and `scripts/` are available inside `backend`; set `INSTALL_INGEST=true` in `.env` or `--build-arg INSTALL_INGEST=true` if you also want Docling inside the container rather than `pypdf` fallback), run:
   ```bash
   docker compose -f docker/docker-compose.yml exec backend python scripts/ingest_rag_data.py
   ```
   Since `./chroma_data` is mounted from the host, any new embeddings are persisted immediately and available to the agents without restarting the container.

---

## Setup & Installation

### A. Run via Docker Compose (Recommended)
This method launches all services together using containerized environments. It mounts `./data` (read-only), `./rag_docs` (read-only in `backend`), `./output` (read-write), `./logs` (read-write), `./chroma_data` (read-write, shared by both `backend` and `chromadb`), and a persistent `mne_data` volume (`/opt/mne_data`, pre-baked with `fsaverage` for template source-space workflows alongside `pooch`, `nibabel`, `h5io`, `edfio`, and `nilearn`). The default `sandbox` uses a slim CPU `python:3.12-slim` image running headless (`MPLBACKEND=Agg`) with Jupyter Kernel Gateway (`--KernelGatewayApp.list_kernels=True`) so execution kernels persist across steps.

1. **Configure Environment Variables**:
   Create a `.env` file in the root directory:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   EEG_DATA_DIR=./data
   # Optional: require X-Admin-Key header for DELETE /api/runs/{run_id}
   # ADMIN_API_KEY=your_admin_secret
   # Optional: comma-separated origins for LAN/remote web access (defaults to localhost:3000)
   # CORS_ORIGINS=http://192.168.1.50:3000
   ```
2. **Start Services**:
   Execute the boot command from the root directory:
   ```bash
   docker compose -f docker/docker-compose.yml up -d --build
   ```
   * *(Optional GPU Sandbox)*: To build the CUDA sandbox (`docker/Dockerfile.sandbox.gpu`) with NVIDIA GPU passthrough, add `-f docker/docker-compose.gpu.yml`.
   * *(Optional FreeSurfer)*: If individual-subject T1 MRI `recon-all` is needed, mount a host FreeSurfer installation read-only by adding `-f docker/docker-compose.freesurfer.yml`.
   * **Web Dashboard**: Access at [http://localhost:3000](http://localhost:3000) (for LAN/remote hosts, the UI automatically targets `<browser-host>:8000` unless `NEXT_PUBLIC_API_URL` is explicitly pinned).
   * **API Backend**: Runs on [http://localhost:8000](http://localhost:8000)
   * **Chroma DB**: Runs internally, exposing port `8001` on host.
   * **Jupyter Sandbox**: Runs internally on port `8888`.

### B. Run via Local Workstation (Development Mode)
If you want to run the python backend components or Next.js dev server outside of Docker:

1. **Install Python Package and Optional Extras**:
   ```bash
   # Core agents and sandbox interfaces
   pip install -e .
   # FastAPI web bridge dependencies
   pip install -r requirements-web.txt
   # (Optional) Offline RAG ingestion / Docling dependencies
   pip install -r requirements-ingest.txt
   # (Optional) Dev dependencies for unit tests
   pip install -r requirements-dev.txt
   ```
2. **Start Sandbox Container**:
   The code must execute within the isolated Docker sandbox. Boot only the sandbox container:
   ```bash
   cd docker
   docker compose up -d sandbox
   ```
3. **Start FastAPI Backend**:
   Run the development web server on the host:
   ```bash
   python -m uvicorn src.web.server:app --reload --host 127.0.0.1 --port 8000
   ```
4. **Start Frontend Dev Server**:
   ```bash
   cd ui
   npm install
   npm run dev
   ```
   Open [http://localhost:3000](http://localhost:3000) to view the application.

5. **Run Tests**:
   ```bash
   pytest
   ```

### C. Advanced Configuration (`config.json`)
You can fine-tune LLM backends (Gemini by default, or OpenRouter / DashScope / MiniMax / vLLM / OpenAI-compatible endpoints, including per-role overrides for Planner, Executor, and Critic), embeddings (keep `models/gemini-embedding-001` for compatibility with `./chroma_data`), sandbox limits, RAG ingestion, and Critic image caps using `config.json` at the root. For a detailed reference of all settings, presets, and environment variables, see the [Configuration Guide](docs/configuration.md).

---

## Usage Instructions

### Web Interface
1. Navigate to [http://localhost:3000](http://localhost:3000).
2. Select your file/directory in the file browser.
3. Optionally enter a custom **Run Name**, write your analysis directive (e.g. *"Realign recordings to start/stop triggers and calculate average frequency spectra"*), and use the searchable **Reference Run** picker if building on a past run.
4. Click **Start Analysis**.
5. When the plan is ready, review it in the **Plan Review** card: click **Approve** to execute, **Edit** -> **Request Plan Revision** with feedback to revise the plan, or **Reject** to abort.
6. Monitor progress across the **Chat & Planning**, **Code Execution**, and **Generated Plots** tabs. When finished (or when opening a past run), the **Summary** tab opens first, and the **Final Report** tab shows the primary results with a collapsible **Detailed Audit & Provenance** section below.

### Command-Line Interface (CLI)
1. Run the terminal command:
   ```bash
   eeg-agent
   ```
2. Enter your relative file path, directive, optional run name, and optional reference Run ID or Run Name.
3. Type adjustments or press `ENTER` to approve the printed plan.

---

## Persistence & Outputs

Each completed run persists the following files inside `output/{thread_id}/`:
* `analysis_pipeline.py`: A compiled MNE-Python script containing the successful code blocks.
* `final_report.md`: Reader-first Markdown report starting with the Executive Summary, Methods/Results & Quality Assurance, and Visual Artifacts, followed after `<!-- AUDIT_APPENDIX_START -->` by the Detailed Audit & Provenance appendix (directive, metadata, plan, RAG queries, and code execution trace).
* `run_memory.json`: Structured run metadata containing optional `name`, auto-generated `summary`, parameters, and results.
* Generated Figures: Matplotlib plots saved as PNG/JPEG files.

---

## Inspecting Past Runs
Run the inspection script from the host workstation:

* **List runs** (includes run names and summaries):
  ```bash
  python scripts/inspect_run.py --list
  ```
* **Interactive inspect**:
  ```bash
  python scripts/inspect_run.py
  ```
* **Inspect specific thread or run name**:
  ```bash
  python scripts/inspect_run.py -t <thread_id_or_name>
  ```
* **Show plan details**:
  ```bash
  python scripts/inspect_run.py -t <thread_id> --show-plan
  ```

---

## Technical Constraints & Safety
* **Pathing & Isolation:** Files must be relative to `./data` (`EEG_DATA_DIR`, e.g. `ds004408/sub-001/...`). Both Web API endpoints and agent file tools enforce `os.path.realpath` + `os.path.commonpath` containment against `DATA_DIR` and `OUTPUT_DIR`, blocking traversal, sibling-prefix bypasses, and symlink escapes.
* **Volume Mapping**: Ensure permissions allow the containers to write to `./output` and `./logs`.
