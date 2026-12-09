# Cloud Architecture: On-Demand EEG-ADK Multi-Agent Workflow on GCP

## Overview & Scope

This document defines the Google Cloud Platform (GCP) target architecture for deploying **EEG-ADK** as a **shared single-tenant team workspace** accessible from anywhere in the world, without paying for 24/7 high-memory compute.

The architecture splits the system cleanly into an **always-reachable control & orchestration plane** on **Cloud Run** and an **on-demand compute sandbox** on **Compute Engine**:

* **Frontend, FastAPI Orchestrator & RAG on Cloud Run (behind Cloud IAP):** Hosts the Next.js UI, FastAPI bridge (`src/web/server.py`), LangGraph workflow (Planner, Executor, Critic orchestration), embedded read-only ChromaDB (`chroma_data/`), and all LLM/web-search API calls. Users can sign in, browse datasets, upload new EEG recordings, inspect past runs/reports, and run **Phase 0–2 (Metadata Ingest, Planning & HITL Review)** while zero compute VMs are running.
* **Always-On Persistence on GCS + Cloud SQL PostgreSQL:** Replaces local container/host SQLite (`logs/checkpoints.sqlite`) and host output folders (`output/`) with **Cloud SQL PostgreSQL** (run index + LangGraph checkpoints) and **Google Cloud Storage** (datasets + run artifacts), ensuring history, summaries, reports, plots, and reference runs remain available even across Cloud Run cold starts.
* **Private High-Memory Jupyter Sandbox on Compute Engine (`highmem-8`):** Only the isolated MNE-Python Jupyter Kernel Gateway container (`docker/Dockerfile.sandbox`, 8 vCPUs / 64 GB RAM, CPU-first) runs on the on-demand VM. The VM has **no public IP**, holds **no LLM API keys**, requires **no Cloud NAT**, wakes on demand when a plan is approved, stages the target dataset from GCS onto local SSD/scratch, streams execution back to Cloud Run over Private VPC, stages outputs back to GCS, and shuts down automatically after an idle timeout.

---

## High-Level Architecture

```mermaid
graph TD
    Browser["Team Researcher Browser<br/>(Anywhere in the world)"] -->|HTTPS + WebSocket| IAP["Cloud Load Balancer / Cloud IAP<br/>(Google Identity Auth Allowlist)"]
    IAP --> CR

    subgraph CR["Cloud Run Service (max-instances=1, --no-cpu-throttling, --timeout=3600)"]
        UI["Next.js Web Studio<br/>(:3000 / reverse proxy)"]
        API["FastAPI Bridge & LangGraph Orchestrator<br/>(Planner / Executor / Critic / HITL)"]
        RAG["Embedded ChromaDB + KV Docstore<br/>(./chroma_data read-only)"]
        GCSFuse["GCS FUSE Read-Only Volume<br/>(/workspace/data for header peeks)"]
        UI <-->|REST + WS| API
        API --> RAG
        API --> GCSFuse
    end

    API -->|"Signed URLs + Artifacts"| GCS["Google Cloud Storage (Single Region)<br/>gs://bucket/datasets/ & output/"]
    Browser -->|"Direct Browser Upload / Download<br/>(V4 Signed URLs)"| GCS

    API -->|"runs_index + Checkpoints<br/>(Unix socket / Private IP)"| SQL["Cloud SQL (PostgreSQL)"]
    API -->|"API Keys"| Secrets["Secret Manager"]
    API -->|"Gemini / Vertex AI / OpenRouter /<br/>DashScope / MiniMax + ddgs"| LLMs["External & Google LLM APIs<br/>(Managed Cloud Run Egress)"]
    API -->|"instances.start / stop"| GCE["Compute Engine API"]

    CR -->|"Direct VPC Egress (Private IP :8888 & :8890)"| VM

    subgraph VM["Private Compute Engine VM (n4-highmem-8 / e2-highmem-8: 8 vCPU, 64 GB RAM, No Public IP)"]
        Agent["Lightweight VM Control Daemon (:8890)<br/>(/health, /stage-in, /stage-out, idle monitor)"]
        Sandbox["Isolated Jupyter Sandbox Container (:8888)<br/>(Dockerfile.sandbox + fsaverage; 169.254.169.254 blocked)"]
        Scratch["Local SSD / Scratch Disk<br/>(/mnt/data & /output/{run_id})"]
        Agent -->|Stage-in / Stage-out| Scratch
        Sandbox -->|"/mnt/data (ro), /output (rw)"| Scratch
    end

    Agent <-->|"Private Google Access ($0 NAT)"| GCS
```

---

## Core Components

### 1. Access Control, Frontend & Control Plane (Cloud Run + Cloud IAP)

* **Global Sign-In (`Cloud IAP`):** Cloud Run sits behind an HTTPS Load Balancer with **Identity-Aware Proxy (IAP)** configured for an allowlist of authorized researcher Google accounts/groups. No custom password/session table is required in the app to support sign-in from anywhere.
* **Single-Tenant Concurrency Settings:** Because `src/web/server.py` uses an in-memory `active_run` lock, WebSocket observer registry, and `asyncio.Event` HITL gate for one active analysis at a time, Cloud Run **must** be configured with:
  * `--max-instances=1` (prevents split-brain across multiple containers),
  * `--no-cpu-throttling` (instance-based billing so background `asyncio` LangGraph loops continue cleanly if the browser refreshes or momentarily disconnects), and
  * `--timeout=3600` (maximum 60-minute WebSocket lifetime, paired with the UI's existing bounded WebSocket reconnect and `/api/runs/{run_id}/state` hydration).
* **Reachability vs. Cost (`min-instances`):**
  * With `min-instances=0`, the service is always reachable via HTTPS and scales to zero when idle (few-second cold start on the first page load).
  * With `min-instances=1`, one small Cloud Run instance (e.g., 2 vCPU / 2–4 GB RAM) stays warm 24/7 (~$15–$30/month) for instant response and uninterrupted long sessions.
* **Private Link to VM:** Uses **Direct VPC Egress** so Cloud Run reaches the compute VM's private RFC1918 IP directly inside the VPC (for Jupyter Kernel Gateway on port `8888` and the VM stage/health daemon on port `8890`).
* **LLM Keys & Web Search Stay on Cloud Run:** Secret Manager credentials (`GOOGLE_API_KEY`, `OPENROUTER_API_KEY`, `DASHSCOPE_API_KEY`, `MINIMAX_API_KEY`, `ADMIN_API_KEY`), LLM calls (`src/agents/llm_factory.py`), and `web_search` (`ddgs`) stay strictly inside Cloud Run—keeping outbound LLM routing simple and leaving the compute VM completely secret-free.

---

### 2. Always-On Persistence & RAG Store (Cloud SQL + GCS + Embedded ChromaDB)

Cloud Run's local filesystem is ephemeral, and SQLite WAL mode is unsafe over network FUSE mounts due to POSIX file-locking semantics. Moving the orchestrator to Cloud Run therefore splits local state cleanly:

* **Run Index & LangGraph Checkpoints (`Cloud SQL PostgreSQL`):**
  * Migrate `runs_index` (`src/web/db.py`) and LangGraph's checkpointer (`langgraph-checkpoint-sqlite` → `langgraph-checkpoint-postgres`) onto a small managed Cloud SQL PostgreSQL instance (e.g., `db-f1-micro` or `db-custom-1-3840`).
  * Preserves run names, search (`GET /api/runs?q=...`), `failure_reason`, HITL state, and interrupt reconciliation even if Cloud Run restarts or scales to zero.
* **Run Outputs & Artifacts (`GCS`):**
  * Persist each run's `final_report.md`, `analysis_pipeline.py`, `run_memory.json`, and `plot_*.png` files under `gs://<bucket>/output/{run_id}/`.
  * Cloud Run reads `final_report.md` and `run_memory.json` directly from GCS (or serves short-lived V4 `GET` Signed URLs for plots/downloads), keeping **Run History**, **Summary**, **Final Report**, and **Reference Runs** 100% functional while the compute VM is off.
* **RAG Knowledge Base (`chroma_data/` ~419 MB):**
  * Keep ChromaDB + the parent KV docstore (`chroma_data/` + `chroma_data/docstore/`) embedded read-only inside the Cloud Run backend container (no separate Chroma server needed, avoiding cross-service lock contention):
    * **Option A (Fastest cold start):** Bake `chroma_data/` directly into the backend Docker image via Artifact Registry.
    * **Option B (Decoupled updates):** Sync `gs://<bucket>/rag/chroma_data/` into local `/tmp/chroma_data` on Cloud Run startup so the corpus can be updated via `scripts/ingest_rag_data.py` without rebuilding the image.
  * Keep Gemini embeddings (`models/gemini-embedding-001` via `GOOGLE_API_KEY`) unless the entire corpus is re-ingested with Vertex AI embeddings.

---

### 3. Direct-to-GCS Any-Format Dataset Upload & Zero-VM Header Inspection

EEG data comes in single files (`.fif`, `.edf`, `.bdf`), paired sidecar files (`.vhdr` + `.vmrk` + `.eeg`, `.set` + `.fdt`), compressed archives (`.zip`, `.tar.gz`), and deep BIDS folder hierarchies (`ds004408/sub-*/eeg/*`).

* **Bypassing Cloud Run's 32 MB Body Limit:** The Next.js UI never proxies dataset bytes through FastAPI. Instead:
  * **Single files & archives:** Cloud Run issues a **GCS V4 Signed URL** (standard `PUT` for smaller files or **Resumable Upload Session URL** for multi-GB recordings/archives) so browsers stream directly to `gs://<bucket>/datasets/...`.
  * **Multi-file & BIDS folders:** Using browser folder selection / drag-and-drop (`webkitdirectory` / `DataTransferItem`), Cloud Run issues a **batch of V4 Signed URLs** preserving every file's relative path under `gs://<bucket>/datasets/<dataset-name>/...`.
  * **Bucket CORS:** Configured for the Cloud Run origin (`PUT`, `POST`, `GET`, `OPTIONS`, `Content-Type`, `x-goog-resumable`).
* **Browsing & Metadata Extraction Without Waking the VM:**
  * Mount `gs://<bucket>/datasets/` read-only on Cloud Run at `/workspace/data` using **Cloud Run GCS FUSE** (only for directory listing and small header reads, never for SQLite).
  * `/api/data/browse`, `dataset_explorer`, `bids_inspector`, and `metadata_extractor` (`preload=False`) list files and peek at MNE headers directly on Cloud Run. The **Planner** can draft plans and ask clarifying questions with **zero VM uptime**.

---

### 4. On-Demand Compute Sandbox (`Compute Engine highmem-8` VM)

* **Machine Profile:** `n4-highmem-8` or `e2-highmem-8` (**8 vCPUs, 64 GB RAM, CPU-only**; co-located in the exact same GCP region as Cloud Run and the GCS bucket for `$0` internal data transfer). Optional GPU variant can use `Dockerfile.sandbox.gpu` if needed later.
* **Private Network & Zero Cloud NAT:**
  * Assigned **no external/public IP address**.
  * Uses **Private Google Access** on its VPC subnet so the VM pulls sandbox images from **Artifact Registry** and transfers datasets/outputs to **GCS** over Google's private backbone without a Cloud NAT gateway.
  * Because all LLM inference (`llm_factory.py`) and web search (`ddgs`) stay on Cloud Run, **the VM needs no internet egress and no Cloud NAT**.
* **Containerized Execution + Stage Daemon:**
  * **Sandbox Container (`docker/Dockerfile.sandbox`):** Runs `jupyter kernelgateway` on internal port `8888` with `MNE_DATA=/opt/mne_data` (pre-baked `fsaverage`), `MPLBACKEND=Agg`, `/mnt/data` mounted read-only from host scratch, and `/output` mounted read-write from host scratch.
  * **VM Control Daemon (`:8890` internal only):** Lightweight `systemd` service on the VM host exposing internal endpoints callable only by Cloud Run:
    * `GET /health`: Verifies host daemon + Jupyter Kernel Gateway (`http://127.0.0.1:8888/api/kernelspecs`) are ready.
    * `POST /stage-in`: Uses parallel `gcloud storage cp` / `google-cloud-storage` transfers to copy only the selected dataset (or extract an uploaded archive) from `gs://<bucket>/datasets/<path>` into local NVMe/Persistent Disk scratch (`/scratch/data`), and ensures `/scratch/output/{run_id}` exists.
    * `POST /stage-out`: Syncs `/scratch/output/{run_id}/` (intermediate `.fif`/`.npz`, saved files) to `gs://<bucket>/output/{run_id}/` and cleans up local scratch after completion.
* **Critical Security Hardening (Sandbox Isolation):**
  * **Block GCE Metadata Server (`169.254.169.254`) from the Sandbox Container:** Untrusted LLM-generated Python executes inside the Jupyter container. Host `iptables` (`DOCKER-USER` chain) or an isolated Docker bridge network **must drop egress from the sandbox container to `169.254.169.254` (and `metadata.google.internal`)** so generated code cannot request the VM Service Account's OAuth token.
  * The sandbox container also receives **zero LLM secrets**, **no Docker socket**, and **no outbound internet route**.
* **HITL-Aware Idle Auto-Shutdown:**
  * Because Planning & HITL happen on Cloud Run *before* starting the VM (or optional pre-warming once planning starts), the VM stays powered off until needed.
  * On the VM, a lightweight idle watchdog checks both active Jupyter kernel execution (`busy` vs `idle`) and a heartbeat/lease from Cloud Run (e.g., whether `active_run` is running or paused). After `IDLE_TIMEOUT_MINUTES` (e.g., 20–30 min) with no active run or recent execution, the VM calls `poweroff` cleanly—reducing Compute Engine billing to `$0` while idle (only modest boot/template Persistent Disk storage remains).

---

## End-to-End Request & Data Flow

```mermaid
sequenceDiagram
    actor User as Researcher Browser
    participant IAP as Cloud IAP
    participant CR as Cloud Run (UI + FastAPI + Graph + RAG)
    participant GCS as GCS Bucket (datasets/ & output/)
    participant DB as Cloud SQL (Postgres)
    participant VM as Private GCE highmem-8 VM

    User->>IAP: Open dashboard & authenticate
    IAP->>CR: Forward authenticated request
    CR->>DB: Load past runs & summaries (VM still OFF)
    User->>CR: Select folder/files to upload
    CR->>GCS: Generate V4 Signed URL(s)
    User->>GCS: Upload .fif / .vhdr+.vmrk+.eeg / BIDS tree directly

    User->>CR: POST /api/runs (data_path, directive, name, ref_run)
    CR->>DB: Insert run row (status=ingest)
    Note over CR,GCS: Phase 0: Extract EEG headers via GCS FUSE read-only mount (VM still OFF)
    CR->>CR: Phase 1 Planner + ChromaDB RAG -> Propose Analysis Plan
    CR->>User: WebSocket: plan_ready + hitl_required
    Note over CR,User: Phase 2 HITL: User reviews/revises plan (zero VM cost)

    User->>CR: WS hitl_response (decision=approve)
    CR->>VM: Compute Engine API instances.start (if TERMINATED)
    loop Readiness check (~35-50s cold boot)
        CR->>VM: GET http://<vm-private-ip>:8890/health
    end
    CR->>VM: POST /stage-in (dataset -> VM local scratch)
    VM->>GCS: Parallel pull selected dataset

    loop Phase 3 Executor <-> Critic (up to max_retries)
        CR->>VM: Execute MNE code over WS (:8888)
        VM-->>CR: Stream stdout + Base64 plots live
        CR->>User: Stream code_block + plot + critic_verdict events
    end

    CR->>VM: POST /stage-out (run output dir -> GCS)
    VM->>GCS: Sync /output/{run_id}/
    CR->>GCS: Write final_report.md, analysis_pipeline.py, run_memory.json, plots
    CR->>DB: Update final status, summary, & prune intermediate checkpoints
    CR->>User: WebSocket: completed

    Note over VM: After idle timeout with no active run -> VM powers off
```

1. **Sign In & Browse (VM Off):** Researcher authenticates via Cloud IAP. Cloud Run serves the React studio, past run list (from Cloud SQL), and reports/plots (from GCS).
2. **Direct Dataset Upload (VM Off):** Researcher picks any EEG file, multi-file folder, BIDS directory, or archive. Cloud Run issues V4 Signed URLs and the browser uploads directly to `gs://<bucket>/datasets/...`.
3. **Phase 0–2 Ingest, Planning & HITL Review (VM Off):** Cloud Run inspects headers over the read-only GCS FUSE mount (`preload=False`), runs the Planner with embedded `chroma_data/`, and streams the plan over WebSocket. User approves, requests revisions, or rejects with `$0` VM spend.
4. **On-Demand Wake-Up & Stage-In:** On approval (or optionally pre-warmed once planning starts), Cloud Run calls `instances.start` on the private `highmem-8` VM, polls `:8890/health` over Direct VPC Egress (~35–50s), and triggers `/stage-in` to copy the selected dataset to fast local scratch.
5. **Phase 3 Stateful Execution & Critic Review:** The LangGraph Executor drives the remote Jupyter kernel over `ws://<vm-private-ip>:8888` while Cloud Run handles LLM inference, `ddgs` web search, and VLM Critic review—streaming live progress back to the browser.
6. **Phase 4 Stage-Out & Auto-Shutdown:** Cloud Run triggers `/stage-out` to push saved intermediate/output files from VM scratch to GCS, writes `final_report.md` / `analysis_pipeline.py` / `run_memory.json`, updates Cloud SQL, and clears VM scratch. After the idle window expires with no active run, the VM powers itself down.

---

## Component & Billing Summary

| Layer | GCP Service | Primary Role | Availability & Billing |
| :--- | :--- | :--- | :--- |
| **Auth** | Cloud IAP + HTTPS LB | Global team sign-in & allowlist | Always on (~flat LB/IAP or serverless NEG) |
| **Control Plane & UI** | Cloud Run (`max-instances=1`, `--no-cpu-throttling`) | Next.js UI, FastAPI, LangGraph, embedded `chroma_data/`, GCS FUSE header peeks | Always reachable; scale-to-zero or 1 warm instance |
| **State & History** | Cloud SQL (PostgreSQL) | `runs_index` metadata & LangGraph checkpoints | Small always-on managed instance |
| **Datasets & Outputs** | Google Cloud Storage (Regional) | Direct browser uploads, `output/{run_id}/` reports/plots/artifacts, lifecycle expiration | Always persisted (~$0.02/GB-month) |
| **Compute Sandbox** | Compute Engine (`n4-highmem-8` / `e2-highmem-8`, Private IP) | Isolated `Dockerfile.sandbox` Jupyter kernel + `/stage-in` & `/stage-out` | Wakes on demand for Phase 3; `$0` compute when shut down |
| **Networking & Secrets** | Direct VPC Egress + Private Google Access + Secret Manager | Private Cloud Run → VM link, `$0` NAT access to GCS/Artifact Registry, API key storage | No Cloud NAT required for VM |

---

## Security & Isolation Highlights

* **Zero Public IP & Zero Secrets on the Compute VM:** LLM API keys live strictly in Cloud Run / Secret Manager. The VM holds no inference secrets and cannot reach the public internet.
* **Metadata Server Hardening:** Host firewall rules (`169.254.169.254` dropped from the sandbox container bridge) prevent LLM-generated code inside Jupyter from querying GCE Instance Metadata tokens.
* **Read-Only Data Mount + Run-Scoped Output:** Raw datasets are mounted read-only (`/mnt/data:ro`) inside the sandbox; path traversal/symlink guards in `src/utils/path_resolver.py`, `src/tools/reference_run_reader.py`, and `src/web/server.py` remain active on Cloud Run.
* **Scoped IAM:** Cloud Run's service account has least-privilege permissions (`compute.instances.start/get`, Cloud SQL Client, GCS Object User, Secret Accessor); the VM's service account only needs Artifact Registry Reader and GCS Object permissions on the workspace bucket.

---

## Concrete Codebase Migration Checklist

When implementing this architecture in `eeg_agent`, the required codebase changes remain localized and modular:

1. **Persistence Adapter (`src/web/db.py`, `src/graph/workflow.py`):** Abstract `runs_index` and checkpointer initialization to select PostgreSQL (`DATABASE_URL` via `psycopg` + `langgraph-checkpoint-postgres`) in cloud deployments while retaining SQLite for local dev/Docker Compose.
2. **Artifact Storage Adapter (`src/web/finalize.py`, `src/web/server.py`, `src/tools/reference_run_reader.py`):** Support a `GCS_OUTPUT_BUCKET` backend alongside local `OUTPUT_DIR` so finalized reports, plots, `run_memory.json`, and reference-run reads persist in GCS.
3. **VM Lifecycle & Stage Hooks (`src/web/server.py`, `src/tools/jupyter_exec.py`):** Add a cloud sandbox lifecycle hook before Phase 3 in `run_execution_loop` (start VM → poll `/health` → `/stage-in` → pass `ws://<vm-private-ip>:8888` dynamically to `jupyter_exec`) and `/stage-out` in Phase 4.
4. **Direct GCS Upload UI & Endpoints (`src/web/server.py`, `ui/src/components/data-intake-form.tsx`, `ui/src/lib/api.ts`):** Add `POST /api/data/upload-urls` (returning single/resumable or folder-batch V4 Signed URLs) and upload progress UI directly in the Data Intake panel.
5. **VM Control Daemon & Container Registry (`docker/`):** Package a small host daemon alongside `docker/Dockerfile.sandbox`, push images to GCP Artifact Registry, and configure `iptables` metadata-server blocking on the VM template.
6. **Optional Vertex AI Provider (`src/agents/llm_factory.py`):** Add a `"vertexai"` provider option using ADC if preferring GCP-native billing for Gemini alongside existing Google AI Studio / OpenRouter / DashScope / MiniMax providers.
