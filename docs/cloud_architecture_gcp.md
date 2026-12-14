# Cloud Architecture: On-Demand EEG-ADK Multi-Agent Workflow on GCP

## Overview & Scope

This document defines the Google Cloud Platform (GCP) target architecture for deploying **EEG-ADK** as a **shared single-tenant team workspace** accessible from anywhere in the world, without paying for 24/7 high-memory compute.

The architecture splits the system cleanly into an **always-reachable control & orchestration plane** on **Cloud Run** and an **on-demand compute sandbox** on **Compute Engine**:

* **Multi-Container Control Plane on Cloud Run (with Direct Cloud IAP):** Hosts a lightweight same-origin reverse proxy ingress (`:8080`) routing `/*` to the Next.js UI (`127.0.0.1:3000`) and `/api/*` (REST + WebSockets) to the FastAPI/LangGraph orchestrator (`127.0.0.1:8000`), alongside embedded writable ChromaDB (`/tmp/chroma_data` or writable image layer) and all LLM/web-search API calls. Users sign in via **Cloud Run Direct IAP (`--iap`)**, browse/upload datasets, inspect past runs/reports, and run **Phase 0–2 (Metadata Ingest, Planning & HITL Review)** while zero compute VMs are running.
* **Always-On Persistence on GCS + Cloud SQL PostgreSQL:** Replaces local SQLite (`logs/checkpoints.sqlite`) and host output folders (`output/`) with **Cloud SQL PostgreSQL** (run index + pruned LangGraph checkpoints, connected via Cloud Run's built-in Cloud SQL Unix socket) and **Google Cloud Storage** (datasets + run artifacts/plots), ensuring history, summaries, reports, plots, and reference runs survive Cloud Run restarts and scale-to-zero events.
* **Private High-Memory Jupyter Sandbox on Compute Engine (`highmem-8`):** Only the isolated MNE-Python Jupyter Kernel Gateway container (`docker/Dockerfile.sandbox`, 8 vCPUs / 64 GB RAM, CPU-first) runs on the on-demand VM. The VM has **no public IP**, holds **no LLM API keys**, requires **no Cloud NAT**, wakes on demand when a plan is approved, stages the target dataset from GCS onto fast block scratch storage, executes inside a per-run isolated Jupyter kernel authenticated via `KG_AUTH_TOKEN`, stages outputs back to GCS, tears down the kernel & scratch files, and powers down automatically after an idle lease timeout.

---

## High-Level Architecture

![GCP Cloud Architecture](images/cloud_architecture_gcp.png)

---

## Core Components

### 1. Access Control, Same-Origin Routing & Control Plane (Cloud Run + Direct IAP)

* **Global Sign-In (`Cloud Run Direct IAP`):** Enable Identity-Aware Proxy directly on the Cloud Run service (`gcloud run services update --iap`) with IAM `roles/iap.secureWebAccessor` granted to an allowlist of researcher Google accounts/groups. This eliminates the cost and complexity of an always-on Global HTTPS Load Balancer (~$18–25/month saved), while an external HTTPS Load Balancer + Serverless NEG remains an optional drop-in if a custom domain or Cloud Armor WAF is required.
* **Researcher Attribution (`X-Goog-Authenticated-User-Email`):** FastAPI reads the IAP-injected identity header to record `created_by` on each run in `runs_index` and optionally gate destructive actions (`DELETE /api/runs/{run_id}`) by authorized admin emails alongside or instead of `ADMIN_API_KEY`.
* **Same-Origin Multi-Container Service (Single Ingress Port `:8080`):** Because Cloud Run exposes one ingress port and IAP session cookies work cleanest on a single origin (no cross-origin CORS/cookie issues on WebSockets or REST), deploy Cloud Run as a **multi-container service**:
  * **Ingress Proxy (`Nginx` or `Caddy`, `:8080`):** Serves `/api/*` (including `Upgrade: websocket` for `/api/runs/{run_id}/stream`) to `http://127.0.0.1:8000` and all other routes `/*` to `http://127.0.0.1:3000`. *(Note: Next.js standalone `rewrites()` does not reliably proxy WebSockets, so a dedicated thin reverse proxy container handles both REST and WS cleanly.)*
  * **Frontend Sidecar (`ui/Dockerfile`, `127.0.0.1:3000`):** Next.js standalone server configured for **same-origin relative URLs** by building/running with `NEXT_PUBLIC_API_URL="/"` (or `"same-origin"`), so `ui/src/lib/api.ts` resolves REST to `""` (`/api/...`) and WebSockets to `wss://${window.location.host}/api/...` instead of targeting `:8000`.
  * **Backend Sidecar (`docker/Dockerfile.backend`, `127.0.0.1:8000`):** FastAPI + LangGraph orchestrator + embedded ChromaDB.
* **Single-Tenant Concurrency, Memory & Timeout Settings:** Because `src/web/server.py` enforces one active analysis at a time with an in-memory `active_run` coordinator, Cloud Run **must** be configured with:
  * `--max-instances=1` (prevents split-brain across multiple orchestrator containers),
  * `--no-cpu-throttling` (instance-based CPU allocation so background `asyncio` LangGraph loops and VM polling continue cleanly if the browser refreshes or temporarily disconnects),
  * `--memory=4Gi --cpu=2` (minimum recommended sizing to hold Python/MNE, Next.js, active run buffers, and ~419 MB of writable `/tmp/chroma_data` in Cloud Run's memory-backed tmpfs without OOM), and
  * `--timeout=3600` (maximum 60-minute WebSocket lifetime).
* **WebSocket Resilience & HITL Reliability:**
  * Run Uvicorn with `--ws-ping-interval=25 --ws-ping-timeout=25` so Google Front End / IAP proxies never drop idle sockets during long MNE execution cells or HITL review pauses.
  * Support `?last_seq=<n>` on `/api/runs/{run_id}/stream` so clients reconnecting after the 60-minute cap or a network blip resume cleanly without replaying large historical events.
  * Expose a REST endpoint `POST /api/runs/{run_id}/hitl` as a reliable transport/fallback for **Approve / Request Revision / Reject** so user decisions never drop if the WebSocket is mid-reconnect.
* **Reachability vs. Cost (`min-instances`):**
  * `min-instances=0`: Always reachable via HTTPS and scales to zero when idle (few-second cold start on first load).
  * `min-instances=1`: Keeps one 2 vCPU / 4 GB Cloud Run instance warm 24/7 for instant response and zero cold-start latency.
* **Private Link to VM (`--vpc-egress=private-ranges-only`):** Configure **Direct VPC Egress** onto `eeg-cloudrun-egress-subnet` (`10.10.1.0/24`) with `--vpc-egress=private-ranges-only` so ONLY RFC1918 traffic (`<vm-private-ip>:8888` & `:8890` in `eeg-sandbox-vm-subnet` `10.10.2.0/28`) traverses the VPC, while external LLM APIs (`src/agents/llm_factory.py`), `web_search` (`ddgs`), and GCS traffic route over Google's managed Cloud Run egress directly—requiring **zero Cloud NAT** and leaving the compute VM completely secret-free.

---

### 2. Always-On Persistence & RAG Store (Cloud SQL + GCS + Embedded ChromaDB)

Cloud Run's local filesystem is ephemeral, and SQLite WAL mode is unsafe over network FUSE mounts due to POSIX file-locking semantics. Moving the orchestrator to Cloud Run therefore splits local state cleanly:

* **Run Index & LangGraph Checkpoints (`Cloud SQL PostgreSQL`):**
  * Migrate `runs_index` (`src/web/db.py`, adding `created_by`) and LangGraph's checkpointer (`langgraph-checkpoint-sqlite` → `langgraph-checkpoint-postgres`) onto a small managed Cloud SQL PostgreSQL instance (e.g., `db-f1-micro` for low-cost single-team use or `db-custom-1-3840` for higher concurrency).
  * Connect via Cloud Run's built-in **Cloud SQL Auth Proxy Unix socket** (`--add-cloudsql-instances`), providing encrypted IAM-authenticated connections without requiring Private Services Access VPC peering (or use Private IP if strict VPC-only database policy is mandated).
  * Preserves run names, search (`GET /api/runs?q=...`), `failure_reason`, HITL state, and interrupt reconciliation across Cloud Run restarts or scale-to-zero cycles.
* **Run Outputs, Plots & Checkpoint Size Control (`GCS`):**
  * Persist each run's `final_report.md`, `analysis_pipeline.py`, `run_memory.json`, and `plot_*.png` files under `gs://<bucket>/output/{run_id}/`.
  * **Stream plots to GCS rather than bloating Postgres/RAM:** As plots arrive from the sandbox during Phase 3, persist `plot_*.png` directly to GCS and store lightweight object references/URLs in LangGraph checkpoints and `event_log` instead of retaining duplicated multi-MB Base64 payloads in Cloud Run RAM and every Postgres checkpoint row.
  * Cloud Run reads `final_report.md` and `run_memory.json` directly from GCS (and proxies or issues short-lived V4 `GET` Signed URLs for plots/downloads), keeping **Run History**, **Summary**, **Final Report**, and **Reference Runs** 100% functional while the compute VM is off.
* **RAG Knowledge Base (`chroma_data/` ~419 MB):**
  * Keep ChromaDB + the parent KV docstore (`chroma_data/` + `chroma_data/docstore/`) embedded inside the Cloud Run backend container (no separate Chroma server needed).
  * **Writable filesystem requirement:** ChromaDB's embedded SQLite client opens `chroma.sqlite3` in read-write mode on initialization even when only querying; mounting it on a strictly read-only volume will fail. Support a `CHROMA_DATA_DIR` env var in `src/tools/rag_search.py` and choose between:
    * **Option A (Fastest cold start):** Bake `chroma_data/` into a writable directory inside the backend container image in Artifact Registry.
    * **Option B (Decoupled updates):** Sync `gs://<bucket>/rag/chroma_data/` into `/tmp/chroma_data` on Cloud Run startup so the corpus can be refreshed via `scripts/ingest_rag_data.py` without rebuilding the image (ensure Cloud Run memory is `>= 4 GiB` since `/tmp` is RAM-backed).
  * Keep Gemini embeddings (`models/gemini-embedding-001` via `GOOGLE_API_KEY`) unless the entire corpus is re-ingested with Vertex AI embeddings.

---

### 3. Direct-to-GCS Any-Format Dataset Upload & Zero-VM Header Inspection

EEG data comes in single files (`.fif`, `.edf`, `.bdf`), paired sidecar files (`.vhdr` + `.vmrk` + `.eeg`, `.set` + `.fdt`), compressed archives (`.zip`, `.tar.gz`), and deep BIDS folder hierarchies (`ds004408/sub-*/eeg/*`).

* **Bypassing Cloud Run's 32 MB Body Limit:** The Next.js UI never proxies dataset bytes through FastAPI. Instead:
  * **Single files & archives:** Cloud Run issues a **GCS V4 Signed URL** (standard `PUT` for smaller files or **Resumable Upload Session URL** for multi-GB recordings/archives) so browsers stream directly to `gs://<bucket>/datasets/...`.
  * **Multi-file & BIDS folders:** Using browser folder selection / drag-and-drop (`webkitdirectory` / `DataTransferItem`), Cloud Run issues a **batch of V4 Signed URLs** preserving every file's relative path under `gs://<bucket>/datasets/<dataset-name>/...` (with path-sanitization rules blocking `..`, leading `/`, and hidden traversal segments).
  * **Keyless V4 Signing IAM:** To sign URLs on Cloud Run without storing static JSON private keys, grant the Cloud Run service account `roles/iam.serviceAccountTokenCreator` on itself so `google-cloud-storage` signs via the IAM Credentials API (`signBlob`).
  * **Bucket CORS:** Configured for the Cloud Run / IAP origin (`PUT`, `POST`, `GET`, `OPTIONS`, `Content-Type`, `x-goog-resumable`).
* **Instant Browsing & Zero-VM Header Inspection:**
  * **Direct GCS List API for `/api/data/browse`:** Query `google-cloud-storage` object prefixes directly to render the dataset file tree—avoiding GCS FUSE's default ~60s metadata/directory cache lag so newly uploaded datasets appear immediately in the UI.
  * **GCS FUSE Read-Only Mount (`/workspace/data`) for Header Peeks:** Mount `gs://<bucket>/datasets/` read-only via Cloud Run GCS FUSE (configured with short/zero metadata cache TTL) solely for `metadata_extractor`, `bids_inspector`, and `dataset_explorer` (`preload=False`) so MNE peeks into headers via byte-range reads with **zero VM uptime**.
  * **Disable Phase 1 Live Sandbox Probing:** Gate `_get_sandbox_runtime_info()` (`src/graph/workflow.py`) with `SANDBOX_PROBE_ON_PLAN=false` in cloud mode so the Planner relies on the static sandbox capabilities manifest (`src/utils/sandbox_env.py`) and never blocks trying to contact a powered-off VM during Phase 1. Live probing executes only after VM wake-up in Phase 3.

---

### 4. On-Demand Compute Sandbox (`Compute Engine highmem-8` VM)

* **Machine & Disk Profile:**
  * **Recommended (Modern High-Throughput):** `n4-highmem-8` (**8 vCPUs, 64 GB RAM**, Intel Emerald Rapids) paired with a **Hyperdisk Balanced** scratch disk for `/scratch`.
  * **Cost-Optimized Alternative:** `e2-highmem-8` (**8 vCPUs, 64 GB RAM**) paired with a **`pd-ssd` or `pd-balanced`** Persistent Disk for `/scratch`.
  * *(Note: Neither `n4-highmem-8` nor `e2-highmem-8` supports Local SSD; Hyperdisk Balanced / `pd-ssd` provides fast, compatible block scratch storage co-located in the exact same GCP region as Cloud Run and the GCS bucket for `$0` internal transfer. Optional GPU workloads can provision a separate GPU VM running `docker/Dockerfile.sandbox.gpu`.)*
* **Private Network & Zero Cloud NAT:**
  * Deployed in `eeg-sandbox-vm-subnet` (`10.10.2.0/28`) with **no external/public IP address** (`--no-address`).
  * Uses **Private Google Access** on `eeg-sandbox-vm-subnet` so the VM pulls sandbox images from **Artifact Registry** and transfers datasets/outputs to **GCS** over Google's private backbone without a Cloud NAT gateway.
  * VPC ingress firewall rules restrict ports `8888` and `8890` **exclusively to the Cloud Run Direct VPC Egress subnet CIDR (`10.10.1.0/24`)** (plus optional IAP-for-TCP SSH `tcp:22` from `35.235.240.0/20` for maintenance).
  * Because all LLM inference (`llm_factory.py`) and web search (`ddgs`) stay on Cloud Run, **the VM needs no internet egress and no Cloud NAT**.
* **Containerized Execution, Auth & Per-Run Isolation:**
  * **Sandbox Container (`docker/Dockerfile.sandbox`):** Runs `jupyter kernelgateway` as a non-root user on internal port `8888` with **`KG_AUTH_TOKEN`** (fetched from Secret Manager at boot—note `jupyter_kernel_gateway` reads `KG_AUTH_TOKEN` / `--KernelGatewayApp.auth_token`, **not** `JUPYTER_TOKEN`), `MNE_DATA=/opt/mne_data` (pre-baked `fsaverage`), `MPLBACKEND=Agg`, `/mnt/data` mounted read-only from host scratch, and `/output` mounted read-write from host scratch.
  * **Per-Run Kernel Lifecycle:** Unlike local single-user dev where one kernel persists across runs, the cloud orchestrator creates a **dedicated Jupyter kernel per `run_id`**, explicitly sends `POST /api/kernels/{kid}/interrupt` + `DELETE /api/kernels/{kid}` on cancellation, 300s timeout, or Phase 4 completion so RAM variables and EEG arrays never leak between consecutive team runs.
  * **VM Control Daemon (`:8890`, bearer-token authenticated):** Lightweight `systemd` service on the VM host callable only by Cloud Run:
    * `GET /health`: Verifies host daemon + Jupyter Kernel Gateway (`http://127.0.0.1:8888/api/kernelspecs`) are ready.
    * `POST /stage-in`: Uses parallel `google-cloud-storage` / `gcloud storage cp` transfers to stage only the selected dataset from `gs://<bucket>/datasets/<path>` into `/scratch/data`, and creates `/scratch/output/{run_id}`. If extracting an uploaded `.zip` / `.tar.gz` archive, strictly enforces **Zip-Slip/Tar-Slip path validation**, rejects symlinks/device nodes, and enforces an uncompressed byte cap.
    * `POST /stage-out`: Syncs `/scratch/output/{run_id}/` (intermediate `.fif`/`.npz`, saved files) to `gs://<bucket>/output/{run_id}/`, then wipes `/scratch/output/{run_id}` and ephemeral staged datasets.
    * `POST /lease`: Lightweight heartbeat updated by Cloud Run throughout Phase 3 (including Critic VLM review turns) and Phase 4 `/stage-out`.
* **Critical Security Hardening (Sandbox Isolation):**
  * **Block GCE Metadata Server (`169.254.169.254`) from the Sandbox Container:** Untrusted LLM-generated Python executes inside the Jupyter container. Host `iptables` (`DOCKER-USER` chain) **must drop egress from the sandbox Docker bridge to `169.254.169.254` (and `metadata.google.internal`)** so generated code cannot request the VM Service Account's OAuth token.
  * The sandbox container also receives **zero LLM secrets**, **no Docker socket**, **non-root UID**, and **no outbound internet route**.
* **VM State Machine & Lease-Aware Idle Auto-Shutdown:**
  * **Start/Stop Race Handling:** Before calling `compute.instances.start`, Cloud Run checks the VM's current status; if the VM is mid-shutdown (`STOPPING`), Cloud Run waits for `TERMINATED` before issuing `start`.
  * **Lease-Aware Idle Watchdog:** On the VM, a lightweight watchdog checks active Jupyter kernel execution (`busy` vs `idle`) **and** the Cloud Run `/lease` timestamp (preventing premature shutdown while the Critic VLM is inspecting plots). After `IDLE_TIMEOUT_MINUTES` (e.g., 20–30 min) with no active lease or busy kernel, the VM calls `poweroff` cleanly—transitioning to `TERMINATED` and reducing Compute Engine vCPU/RAM billing to `$0` while idle.

---

## End-to-End Request & Data Flow

![GCP Cloud Sequence Flow](images/cloud_sequence_gcp.png)

1. **Sign In & Browse (VM Off):** Researcher authenticates via Cloud Run Direct IAP. The multi-container Cloud Run service serves the Next.js studio, past run list (from Cloud SQL), dataset tree (via GCS List Objects API), and reports/plots (from GCS).
2. **Direct Dataset Upload (VM Off):** Researcher selects any EEG file, multi-file folder, BIDS directory, or archive. Cloud Run signs V4 Signed URLs (using IAM `signBlob`) and the browser uploads directly to `gs://<bucket>/datasets/...`.
3. **Phase 0–2 Ingest, Planning & HITL Review (VM Off):** Cloud Run peeks at MNE headers over the read-only GCS FUSE mount (`preload=False`), runs the Planner with embedded writable ChromaDB and the static sandbox manifest (`SANDBOX_PROBE_ON_PLAN=false`), and streams the plan over WebSocket. User approves, requests revisions, or rejects (via WS or REST `POST /api/runs/{run_id}/hitl`) with `$0` VM spend.
4. **On-Demand Wake-Up & Hardened Stage-In:** On approval, Cloud Run checks VM state (waiting out `STOPPING` if needed), calls `instances.start` on the private `highmem-8` VM, polls `:8890/health` over Direct VPC Egress (~35–50s), triggers `/stage-in` to pull the target dataset onto fast block scratch, and allocates a fresh authenticated Jupyter kernel (`KG_AUTH_TOKEN`).
5. **Phase 3 Stateful Execution & Critic Review:** The LangGraph Executor drives the per-run Jupyter kernel over `ws://<vm-private-ip>:8888` while Cloud Run refreshes `/lease`, handles LLM inference, `ddgs` web search, and VLM Critic review—persisting plots to GCS and streaming live progress (with 25s WS heartbeats and `?last_seq` resume) to the browser.
6. **Phase 4 Stage-Out, Kernel Teardown & Auto-Shutdown:** Cloud Run deletes the run's Jupyter kernel, triggers `/stage-out` to sync `/scratch/output/{run_id}/` to GCS and wipe local scratch, writes `final_report.md` / `analysis_pipeline.py` / `run_memory.json` to GCS, updates Cloud SQL (pruning intermediate checkpoints), and closes the stream. After the idle window expires with no active lease, the VM powers itself down.

---

## Component & Billing Summary

| Layer | GCP Service | Primary Role | Availability & Billing |
| :--- | :--- | :--- | :--- |
| **Auth** | Cloud Run Direct IAP (`--iap`) *(or optional HTTPS LB + IAP)* | Global team sign-in, allowlist & `X-Goog-Authenticated-User-Email` attribution | Always on (`$0` LB cost with Direct IAP; optional LB ~$18–25/mo for custom domain/WAF) |
| **Control Plane & UI** | Cloud Run Multi-Container (`max-instances=1`, `--no-cpu-throttling`, `2 vCPU / 4 GB`, `--timeout=3600`) | Nginx/Caddy same-origin proxy (`:8080`), Next.js (`:3000`), FastAPI/LangGraph (`:8000`), writable ChromaDB, GCS FUSE header peeks | Always reachable; scale-to-zero or 1 warm instance |
| **State & History** | Cloud SQL (PostgreSQL, `db-f1-micro` or `db-custom-1-3840`) | `runs_index` metadata (incl. `created_by`) & pruned LangGraph checkpoints via Unix socket | Small always-on managed instance (~$8–$35/mo) |
| **Datasets & Outputs** | Google Cloud Storage (Regional) | Direct browser uploads, instant GCS List browsing, `output/{run_id}/` artifacts & plots, lifecycle expiration | Always persisted (~$0.02/GB-month) |
| **Compute Sandbox** | Compute Engine (`n4-highmem-8` + Hyperdisk Balanced, or `e2-highmem-8` + `pd-ssd`, Private IP) | Isolated `Dockerfile.sandbox` Jupyter kernel (`KG_AUTH_TOKEN`) + `/stage-in`, `/stage-out`, `/lease` | Wakes on demand for Phase 3; `$0` vCPU/RAM when shut down (only modest disk storage) |
| **Networking & Secrets** | Direct VPC Egress (`private-ranges-only`) + Private Google Access + Secret Manager | Private Cloud Run → VM link, `$0` NAT access to GCS/Artifact Registry, API key & token storage | No Cloud NAT required |

---

## Security, Isolation & Data Governance Highlights

* **Zero Public IP & Zero LLM Secrets on the Compute VM:** LLM API keys live strictly in Cloud Run / Secret Manager. The VM holds no inference secrets and has no outbound public internet route.
* **Authenticated Sandbox & Daemon (`KG_AUTH_TOKEN`):** Jupyter Kernel Gateway enforces `KG_AUTH_TOKEN` (`--KernelGatewayApp.auth_token`) rather than ignored `JUPYTER_TOKEN`, the `:8890` Control Daemon enforces bearer auth, and VPC firewall rules limit ingress strictly to the Cloud Run Direct VPC Egress subnet.
* **Metadata Server Hardening (`169.254.169.254`):** Host `iptables` (`DOCKER-USER` chain) drops all traffic from the sandbox Docker bridge to `169.254.169.254` and `metadata.google.internal`, preventing LLM-generated code from obtaining the VM Service Account token.
* **Per-Run Kernel & Scratch Teardown:** Fresh kernel per `run_id`, forced kernel interrupt + delete on cancel/timeout/completion, and scratch wipe after `/stage-out` prevent cross-run memory or data leakage across team members.
* **Hardened Ingestion & Path Containment:** `/stage-in` blocks Zip-Slip/Tar-Slip, symlinks, and zip bombs; raw datasets are mounted read-only (`/mnt/data:ro`); path containment guards in `src/utils/path_resolver.py`, `src/tools/reference_run_reader.py`, and `src/web/server.py` remain active on Cloud Run.
* **Human-Subjects Data Governance:** Research teams processing human EEG (EDF/BDF/BIDS headers may carry participant metadata) should de-identify recordings prior to upload, configure GCS Bucket Lifecycle retention rules, and restrict GCS bucket/Cloud SQL regions to comply with institutional IRB/GDPR/HIPAA requirements.
* **Scoped IAM:** Cloud Run's service account holds least-privilege roles (`compute.instances.start/get`, Cloud SQL Client, GCS Object User, Secret Accessor, and self-scoped `iam.serviceAccountTokenCreator` for keyless V4 Signed URLs); the VM's service account holds only Artifact Registry Reader, Secret Accessor (for sandbox tokens), and scoped GCS bucket access.

---

## Concrete Codebase Implementation & Migration Status

Upstream `eeg_agent` already includes the local prerequisites for cloud readiness, while the dedicated GCP deployment implementation and infrastructure setup live in [`dharmatarha/eeg_agent_gcp`](https://github.com/dharmatarha/eeg_agent_gcp).

### Already Prepared in Upstream `eeg_agent`
* **Non-root Sandbox & `KG_AUTH_TOKEN`:** `Dockerfile.sandbox` / `Dockerfile.sandbox.gpu` run as non-root `sandbox` (UID 1000) and read `KG_AUTH_TOKEN`.
* **Per-Run Kernel Interrupt & Teardown:** `src/tools/jupyter_exec.py` provides `interrupt_kernel()`, `delete_kernel()`, and `reset_run_kernel()`, triggered on timeout, cancellation, and completion.
* **Single Active Run Serialization & Cancel Coordination:** `src/web/server.py` uses `asyncio.Lock` around `active_run` creation and a cooperative `cancel_event`.
* **Same-Origin UI & Resilient HITL Streaming:** `ui/src/lib/api.ts` supports `NEXT_PUBLIC_API_URL="/"` (or `"same-origin"`), `ui/src/lib/ws.ts` + `server.py` support `?last_seq=<n>` resume, and `POST /api/runs/{run_id}/hitl` provides a REST HITL fallback.
* **Zero-VM Planning Flag & Configurable ChromaDB:** `SANDBOX_PROBE_ON_PLAN` gates Phase 1 live sandbox probing (`src/graph/workflow.py`), and `CHROMA_DATA_DIR` overrides the vector DB path (`src/tools/rag_search.py`, `scripts/ingest_rag_data.py`).
* **Path Confinement & Media Allowlist:** `os.path.realpath` + `os.path.commonpath` guards in `path_resolver.py`, `main.py`, and `server.py`, plus image-only plot serving.

### Remaining Cloud-Native Implementations in `eeg_agent_gcp`
1. **PostgreSQL Persistence Adapter (`src/web/db.py`, `src/graph/workflow.py`):** Implement Cloud SQL PostgreSQL support (`DATABASE_URL` via `psycopg` + `langgraph-checkpoint-postgres`), adding `created_by` attribution from `X-Goog-Authenticated-User-Email` while retaining SQLite fallback for pure local unit tests.
2. **GCS Artifact & Plot Storage Adapter (`src/web/finalize.py`, `src/web/server.py`, `src/tools/reference_run_reader.py`):** Add a `GCS_OUTPUT_BUCKET` backend so `final_report.md`, `analysis_pipeline.py`, `run_memory.json`, and streamed `plot_*.png` files persist directly to GCS (storing object references instead of multi-MB Base64 strings in Postgres checkpoints and `event_log`).
3. **Direct GCS Browsing & V4 Signed Upload UI (`src/web/server.py`, `ui/src/components/data-intake-form.tsx`, `ui/src/lib/api.ts`):** Query the `google-cloud-storage` List Objects API in `/api/data/browse` (avoiding GCS FUSE stat-cache lag) and add `POST /api/data/upload-urls` (single, resumable, and BIDS folder-batch V4 Signed URLs via IAM `signBlob`) plus browser upload progress UI.
4. **Compute Engine VM Lifecycle Orchestrator (`src/web/server.py`, `src/web/vm_controller.py`):** Add the Phase 3 cloud lifecycle hook before `run_execution_loop` (check VM state/wait out `STOPPING` → `instances.start` → poll `:8890/health` → `/stage-in` → `/lease` heartbeat → dynamic `http/ws://<SANDBOX_VM_PRIVATE_IP>:8888`) and Phase 4 `/stage-out` + kernel teardown.
5. **VM Control Daemon & Idle Watchdog (`vm_daemon/`):** Package the `:8890` `systemd` FastAPI/HTTP service with bearer-token auth, Zip-Slip/Tar-Slip & byte-cap archive validation, parallel `gsutil`/`google-cloud-storage` staging, and lease-aware `poweroff` idle watchdog.
6. **Multi-Container Cloud Run Packaging & IaC (`docker/`, `deploy/`):** Add the Nginx/Caddy `:8080` ingress reverse-proxy image (REST + WebSocket upgrade), Cloud Run Knative `service.yaml` (with `ws-ping-interval=25`, Cloud SQL socket, Direct VPC Egress, GCS FUSE mount), and Terraform/deploy scripts (see the [GCP Development Infrastructure Setup Guide](https://github.com/dharmatarha/eeg_agent_gcp/blob/main/docs/dev_infrastructure_setup.md)).
7. **Optional Vertex AI Provider (`src/agents/llm_factory.py`):** Add a `"vertexai"` provider option using Application Default Credentials (ADC) alongside Google AI Studio / OpenRouter / DashScope / MiniMax.
