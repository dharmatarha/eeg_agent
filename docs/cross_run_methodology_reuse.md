# Cross-Run Methodology Reuse Design Plan

> **Scope:** Design specification for discovering, inspecting, replicating, adapting, and tracing past EEG analysis methodologies across runs in `eeg_agent` (local workstation / Docker Compose) and `eeg_agent_gcp` (Cloud Run + Cloud SQL + GCS).

---

## 1. Overview & Current Architecture Analysis

### 1.1 How Reference Runs Work Today

Users can already assign a custom name to a run (on creation in `DataIntakeForm` or inline via `PATCH /api/runs/{run_id}`) and reuse a completed run in two explicit ways:

1. **Web UI / REST Creation (`POST /api/runs`)**:
   - Choosing a run in the **Reference Run** picker (`ui/src/components/data-intake-form.tsx`) or opening `/?ref=<run_id_or_name>` sets `CreateRunRequest.reference_run_id`.
   - `create_run()` (`src/web/server.py`) calls `_load_reference_memory()`, which resolves either a `thread_id` or a case-insensitive exact run name via `resolve_run_id(DB_PATH, ref_run_id)` (`src/web/db.py`), loads `output/{resolved_id}/run_memory.json`, and stores it in `initial_state["reference_run"]`.
   - `planner_node()` and `executor_node()` (`src/graph/workflow.py`) serialize `state["reference_run"]` via `_format_reference_run_for_prompt(ref_run, max_chars=8000)`, while `critic_node()` (`src/agents/critic.py`) receives a shorter summary slice (`reference_run` thread ID, name, and directive).
   - **Planner** (`src/agents/planner.py`) and **Executor** (`src/agents/executor.py`) bind `read_reference_run_file` (`src/tools/reference_run_reader.py`), which accepts a `thread_id` or exact run name and reads `run_memory.json`, `analysis_pipeline.py`, or `final_report.md` (bounded by `max_chars=24000`, `MAX_REFERENCE_READ_LIMIT=64000`, prioritizing primary report sections before `<!-- AUDIT_APPENDIX_START -->`).
2. **CLI Mode (`main.py`)**:
   - Prompts separately for an optional reference Run ID or Run Name before launching the graph.

### 1.2 Current Gaps & Failure Modes

| # | Gap | Current Behavior | Impact on Researchers |
| :--- | :--- | :--- | :--- |
| 1 | **Exact-name-only resolution** | `resolve_run_id()` only checks `run_id = ?` or `lower(name) = lower(?)`. Agents have no search tool over `runs_index`. | Mentioning a partial name, typo, or topic in the prompt (*"reuse my alpha connectivity run"*) causes `read_reference_run_file` to fail with `"File not found"`. |
| 2 | **Planner prompt gating** | `src/agents/planner.py` only instructs reusing reference files *"If a REFERENCE RUN MEMORY is provided in the prompt"*. | If the user names a past run inside `user_directive` without using the UI picker, the Planner may ignore the reference completely. |
| 3 | **No downstream propagation** | If Planner resolves a reference run mid-planning via `read_reference_run_file`, `state["reference_run"]` stays `None`. | Executor and Critic do not automatically receive `REFERENCE RUN MEMORY` unless Planner copies every parameter into `analysis_plan`. |
| 4 | **Raw JSON truncation in prompts** | `_format_reference_run_for_prompt()` dumps raw `run_memory.json` JSON (starting with `raw_metadata` and `analysis_plan`) and cuts off at `8000` chars. | Bulky `raw_metadata` channel arrays can crowd out `critic_feedback` and `artifacts`; key numeric parameters (filter cutoffs, epoch windows, connectivity metric) are buried inside prose. |
| 5 | **No adaptation diff, lineage, or templates** | No structured parameter comparison table, no `reference_run_id` column in `runs_index`, and no template pinning or `@mention` binding in the UI. | Hard to audit what was kept verbatim vs. adapted, impossible to trace study lineage in the sidebar, and tedious to trigger replication from the directive box. |

### 1.3 Target End-to-End Architecture

```mermaid
flowchart TD
    UI["Web UI Intake Form<br/>(@mention autocomplete, Reference Picker,<br/>Preview Card & Mode Toggle)"] -->|"POST /api/runs<br/>(reference_run_id / reference_run_ids / reuse_mode)"| API["FastAPI create_run<br/>(DB + File Confinement)"]
    API -->|"Pre-loaded reference_run memory"| Planner["Planner Agent<br/>(search_past_runs + read_reference_run_file)"]
    Directive["Free-text directive naming a past run<br/>(no picker selected)"] --> Planner
    Planner -->|"1. Discover & disambiguate<br/>2. Promote resolved run into state"| State["LangGraph AgentState<br/>(reference_run + reuse_mode)"]
    State -->|"Compact structured methodology +<br/>Reference Reuse & Adaptation Diff"| HITL["HITL Approval Gate"]
    HITL -->|Approve| Executor["Executor Agent<br/>(Reads reference analysis_pipeline.py<br/>for exact MNE calls & styling)"]
    Executor --> Critic["Critic VLM<br/>(Verifies methodological parity<br/>and dataset adaptations)"]
    Critic -->|Approve| Finalize["Phase 4 Finalize<br/>(Extract methodology schema +<br/>record reference_run_id lineage)"]
    Finalize --> Store["SQLite runs_index / Cloud SQL +<br/>run_memory.json + final_report.md"]
```

---

## 2. Step 1: Agent-Side Run Discovery (`search_past_runs`) & Downstream Propagation

### 2.1 `search_past_runs` Tool (`src/tools/reference_run_reader.py`)

Expose existing backend search (`src/web/db.py:search_runs`) to agents as a read-only discovery tool with bounded output size.

* **Tool Signature:**
  ```python
  @tool
  def search_past_runs(
      query: str = "",
      status: str = "completed",
      approved_only: bool = False,
      limit: int = 10,
  ) -> str:
      """
      Search indexed past EEG analysis runs by name, run_id, dataset path, directive, or summary.
      Use this when the user references a past run by partial name or description.
      """
  ```
* **Behavior & Constraints:**
  1. Clamp `limit` to `[1, 25]` (default `10`).
  2. Resolve `DB_PATH` safely (`<project_root>/logs/checkpoints.sqlite`), returning `{"runs": [], "total_matched": 0}` cleanly if the DB does not yet exist.
  3. Call `search_runs(db_path, q=query or None, status=status or None, approved_only=approved_only)` and return compact JSON:
     ```json
     {
       "query": "alpha connectivity",
       "total_matched": 2,
       "returned": 2,
       "runs": [
         {
           "run_id": "run_20261215_210903_23421f71",
           "name": "ds004408-alpha-v1",
           "timestamp": "2026-12-15T21:09:03",
           "data_path": "/mnt/data/ds004408",
           "status": "completed",
           "is_approved": true,
           "summary": "...",
           "is_template": false
         }
       ]
     }
     ```
  4. Never include raw `raw_metadata`, plots, or full reports in search results to keep Planner token usage minimal.

### 2.2 Planner Tool Binding & Prompt Rules (`src/agents/planner.py`)

* Bind `search_past_runs` alongside `[metadata_extractor, bids_inspector, scientific_rag, dataset_explorer, read_reference_run_file]` in `get_planner_agent()`.
* Update Section 5 (`Reference Run Adaptation`) of `get_planner_agent()` system prompt:
  * **Pre-injected reference:** If `REFERENCE RUN MEMORY` is present, inspect both its structured methodology and `read_reference_run_file("analysis_pipeline.py", <thread_id>)` to match exact filter/epoch/spectral implementations.
  * **Free-text reference discovery:** If the user's directive mentions a previous run, named analysis, or *"same method as before"* without `REFERENCE RUN MEMORY` in the prompt, call `search_past_runs(query=...)` (first searching `approved_only=True` or `status="completed"`, broadening to `status=""` only if needed):
    * **Single unambiguous match:** Inspect its `run_memory.json` and `analysis_pipeline.py` using `read_reference_run_file`.
    * **Multiple plausible matches:** Do **not** guess silently; output a clarifying question listing the candidate `name`, `run_id`, `timestamp`, and `data_path` so the user confirms before planning proceeds.
    * **Zero matches:** Ask the user for the exact run name/ID or confirmation to design a fresh pipeline from scratch.

### 2.3 Automatic Downstream State Promotion (`src/graph/workflow.py`)

When the Planner discovers and reads a reference run via `read_reference_run_file` during Phase 1 even though `state["reference_run"]` started as `None`:

1. Extend `extract_tool_trace()` (`src/utils/llm_output.py` / `src/graph/workflow.py`) or add a lightweight helper `_extract_discovered_reference_ids(messages)` inspecting successful `read_reference_run_file` tool outputs for `"reference_thread_id"`.
2. In `planner_node()`, if `not state.get("reference_run")` and a valid `reference_thread_id` was read from `OUTPUT_DIR/<resolved_id>/run_memory.json` (enforcing `os.path.realpath` + `os.path.commonpath` confinement), populate `"reference_run": loaded_memory` in `planner_node()`'s returned state dict.
3. Add optional `reference_run: Optional[dict]` update support on `AgentState` (`src/graph/state.py` already declares `reference_run: Any`) so **Executor** and **Critic** automatically receive the discovered reference memory during Phase 3 without duplicate lookup calls.

---

## 3. Step 2: Structured `methodology` in `run_memory.json` & Priority Prompt Serialization

### 3.1 Normalized `methodology` Schema in `run_memory.json`

Extend `finalize_run()` (`src/web/finalize.py`) to persist a machine-readable `methodology` block inside `run_memory.json` right alongside `summary` and `artifacts`:

```json
{
  "schema_version": 1,
  "paradigm": "resting-state | ERP | spectral | connectivity | source-space | decoding",
  "preprocessing": {
    "resample_hz": 250.0,
    "bandpass_hz": [0.5, 40.0],
    "fir_design": "firwin",
    "notch_hz": [50.0],
    "reference": "average",
    "montage": "biosemi128",
    "bad_channels_handling": "interpolate_bads(reset_bads=True)",
    "ica": {
      "enabled": false,
      "method": null,
      "n_components": null,
      "excluded_labels": []
    }
  },
  "epoching": {
    "mode": "fixed_length | event_locked | continuous",
    "duration_sec": 5.0,
    "tmin_sec": null,
    "tmax_sec": null,
    "baseline": null,
    "reject_criteria": null
  },
  "spectral": {
    "method": "welch",
    "fmin_hz": 0.5,
    "fmax_hz": 40.0,
    "n_fft": 1024,
    "bands_hz": {
      "alpha": [8.0, 12.0]
    }
  },
  "connectivity": {
    "method": "imcoh",
    "mode": "multitaper",
    "fmin_hz": 8.0,
    "fmax_hz": 12.0,
    "faverage": true
  },
  "source_space": {
    "enabled": false,
    "template": null,
    "inverse_method": null
  },
  "libraries": ["mne", "mne-bids", "mne-connectivity", "numpy", "pandas", "matplotlib"],
  "notes": "Channel-wise alpha imaginary coherence summarized across upper triangle."
}
```

### 3.2 Extraction Strategy (`src/web/finalize.py`)

* Implement `extract_methodology_metadata(analysis_plan, successful_code, critic_feedback, use_llm=True) -> dict`:
  1. **Primary (Production, `use_llm=True`):** Invoke `get_llm(agent_type="text", temperature=0.0, role="summarizer")` with a bounded prompt (`analysis_pipeline.py` head/tail + `analysis_plan` excerpt + Pydantic `with_structured_output` or strict JSON parsing) to populate only parameters actually present in the executed code/plan (leaving unused steps `null`).
  2. **Deterministic Fallback (Testing / Offline / LLM Error):** Add a regex/AST heuristic extractor (`_extract_methodology_heuristic(code)`) that captures common MNE calls (`raw.filter(...)`, `raw.notch_filter(...)`, `raw.set_montage(...)`, `raw.set_eeg_reference(...)`, `ICA(...)`, `Epochs(...)` / `make_fixed_length_epochs(...)`, `compute_psd(...)`, `spectral_connectivity_epochs(...)`) and imported packages so `run_memory.json["methodology"]` is populated even when `use_llm=False` (such as unit tests).
  3. **Legacy Backfill Compatibility:** Both `_format_reference_run_for_prompt()` and UI preview consumers treat `methodology` as optional, gracefully falling back to `summary` and `analysis_plan` for historical runs generated before `schema_version: 1`.

### 3.3 Priority-Ordered `_format_reference_run_for_prompt()` (`src/graph/workflow.py`)

Replace raw full-dict `json.dumps(ref_run, indent=2)[:8000]` with a budgeted, priority-ordered serializer:

1. **Always include first (high-signal compact block):**
   - `thread_id`, `name`, `is_approved`, `data_path`, `user_directive`, `summary`
   - `methodology` (full compact JSON when present)
   - `artifacts` (`pipeline_script`, `report`, plot count / filenames)
2. **Include within remaining character budget (`max_chars=8000`):**
   - `analysis_plan` excerpt (up to ~2,500 chars)
   - `critic_feedback` excerpt (up to ~1,500 chars)
3. **Omit from default inline injection:**
   - Full `raw_metadata` channel lists/headers from the reference run (Planner/Executor can call `read_reference_run_file("run_memory.json", <id>)` on demand if needed).

This guarantees the LLM never loses `methodology`, `critic_feedback`, or `artifacts.pipeline_script` due to large channel arrays in `raw_metadata`.

---

## 4. Step 3: Reference Reuse & Adaptation Diff Across Planner, Executor, and Critic

### 4.1 Reuse Mode Control

Add an optional `reuse_mode` parameter (`"adapt_to_dataset"` default vs. `"strict_replicate"`):
* **API & State:** Add `reuse_mode: Literal["adapt_to_dataset", "strict_replicate"] = "adapt_to_dataset"` on `CreateRunRequest` (`src/web/server.py`, `ui/src/lib/types.ts`) and `AgentState` (`src/graph/state.py`).
* **`strict_replicate`:** Preserves reference parameters strictly and asks/fails early if incompatible (e.g., missing event triggers or incompatible montage without substitution).
* **`adapt_to_dataset` (default):** Preserves core methodological choices (filter bands, reference scheme, spectral estimator, connectivity metric) while adapting dataset-specific fields (subject IDs, file layout, sampling rate / `n_fft`, channel montage) and documenting every adaptation.

### 4.2 Role-Specific Prompt Updates

1. **Planner (`src/agents/planner.py`):**
   - When `reference_run` is active, require a mandatory Markdown section in the Analysis Plan before the step-by-step code blueprint:
     ```markdown
     ## Reference Methodology Reuse & Adaptation
     | Component | Reference Run (`<name_or_id>`) | Current Run | Status | Rationale |
     | :--- | :--- | :--- | :--- | :--- |
     | Filter | 0.5–40 Hz firwin | 0.5–40 Hz firwin | Verbatim | Matches reference |
     | Montage | biosemi128 | standard_1020 | Adapted | Current dataset uses 64-ch 10-20 |
     ```
2. **Executor (`src/agents/executor.py`):**
   - When `REFERENCE RUN MEMORY` is present and `artifacts.pipeline_script` exists, instruct Executor to call `read_reference_run_file("analysis_pipeline.py", <thread_id>)` before writing code so exact MNE function calls, PSD normalization conventions (`10 * np.log10`), connectivity matrix symmetrization, and figure layouts stay consistent across runs.
3. **Critic (`src/agents/critic.py`):**
   - Extend Critic's `reference_run` context block (`_build_reference_context()`) to include the reference run's compact `methodology` JSON alongside `thread_id`/`name`/`directive`.
   - Instruct Critic to flag **unjustified methodological drift** (e.g., switching from `imcoh` to `coh` or changing `8–12 Hz` to `8–13 Hz` when `Analysis Plan` specified `Verbatim`).

---

## 5. Step 4: UI Ergonomics (`@mention`, Reference Preview & Protocol Templates)

### 5.1 Directive `@mention` Autocomplete (`ui/src/components/data-intake-form.tsx`)

1. Detect `@<query>` tokens at the caret position inside the directive `<textarea>` (e.g., `@alpha` or `@ds004408-v1`).
2. Debounce (200 ms) `GET /api/runs?q=<query>&status=completed` (prioritizing templates & named runs) and render an accessible floating listbox anchored near the textarea.
3. On keyboard (`ArrowUp`/`ArrowDown`/`Enter`/`Escape`) or click selection:
   - Replace `@<query>` with `@<run_name_or_id>` cleanly (or insert the run label).
   - Automatically set `referenceRun` (and append to `referenceRuns` if multi-reference mode is enabled) so selection is guaranteed in `POST /api/runs`, not dependent solely on text parsing.

### 5.2 Reference Run Preview Card & One-Click Starter Directive

When `referenceRun` is selected (via picker, `@mention`, or `/?ref=<id>`):
* Fetch lightweight run memory metadata (new `GET /api/runs/{run_id}/memory` returning sanitized `name`, `summary`, `data_path`, `is_approved`, `methodology`, `artifacts`, `is_template`—reusing `_load_reference_memory` without exposing full host paths).
* Render an expandable **Reference Methodology Preview** box directly beneath the selected chip in `DataIntakeForm`:
  - Displays QA badge (`✅ QA Approved`), source dataset, extracted parameter pills (`0.5–40 Hz`, `average ref`, `welch`, `imcoh 8–12 Hz`), and link to inspect the reference run.
  - Includes a **Reuse Mode** selector (`Adapt to new dataset` vs. `Strict replication`).
  - Includes a **"Fill Replication Directive"** helper button when the directive box is empty (or appendable):
    > *"Replicate the methodology from `<name_or_id>` on the selected dataset, matching preprocessing, spectral/connectivity parameters, and summary plots, while adapting dataset-specific subject/channel paths as needed."*

### 5.3 Protocol Templates & Optional Multi-Run References

* **Pinning / Protocol Templates:**
  - Add `"Pin as Protocol Template"` toggle button on `RunSummaryCard` (`ui/src/components/run-summary-card.tsx`) calling `PATCH /api/runs/{run_id}` with `{ is_template: boolean }`.
  - Surface pinned templates at the top of the **Reference Run** picker in `DataIntakeForm` (filterable via `GET /api/runs?templates_only=true`) so validated lab pipelines act like reusable SOPs.
* **Multi-Run Reference Support (`reference_run_ids`):**
  - Evolve `CreateRunRequest` to accept `reference_run_ids: Optional[list[str]] = None` (capped at e.g. `3` references) while retaining `reference_run_id: Optional[str]` for backward API compatibility.
  - Merge `reference_run_id` + `reference_run_ids` (deduplicated preserving order) and budget `_format_reference_run_for_prompt()` evenly across attached references so combined prompt size stays strictly within `8000` chars.

---

## 6. Step 5: Run Lineage, Persistence & GCP Parity

### 6.1 Database Schema & API Updates (`src/web/db.py`, `src/web/server.py`)

1. **Idempotent SQLite Migration in `init_db()` (`src/web/db.py`):**
   - Inspect `PRAGMA table_info(runs_index)` and add if absent:
     - `reference_run_id TEXT` (primary reference run ID; store JSON array in `reference_run_ids TEXT` if multi-reference is enabled)
     - `is_template INTEGER NOT NULL DEFAULT 0`
   - Update `_row_to_run_dict()`, `insert_run()`, `search_runs(..., templates_only: bool = False)`, and add `update_run_template(db_path, run_id, is_template)`.
2. **Extend `PATCH /api/runs/{run_id}` (`UpdateRunRequest`):**
   - Allow updating `name` and/or `is_template` atomically in SQLite and `run_memory.json`.
3. **Lineage Persistence & Exposure:**
   - Persist `reference_run_id` / `reference_run_ids` and `reuse_mode` inside:
     - `runs_index` row on `create_run()`
     - `run_memory.json` inside `finalize_run()`
     - `GET /api/runs`, `GET /api/runs/{run_id}/state`, and `GET /api/runs/{run_id}/memory`
4. **UI Lineage Display (`ui/src/components/run-summary-card.tsx`):**
   - If `reference_run_id` is set, display a metadata tile / pill: **`Derived from: <ref_name || ref_id>`** linking directly to `/run/<ref_id>`.

### 6.2 Security & Token-Budget Guardrails

* **Path Confinement:** Both `_load_reference_memory()`, `GET /api/runs/{run_id}/memory`, `planner_node()` reference promotion, and `read_reference_run_file` must continue resolving paths with `os.path.realpath(os.path.abspath(...))` + `os.path.commonpath([OUTPUT_ROOT, ...]) == OUTPUT_ROOT` after `resolve_run_id()`.
* **No Secret / Host-Path Leakage:** `GET /api/runs/{run_id}/memory` and `search_past_runs` must normalize or omit host-only filesystem paths.
* **Bounded Context:** Keep hard character caps across `_format_reference_run_for_prompt` (`8000`), `read_reference_run_file` (`24000` default / `64000` max), and `search_past_runs` (`limit <= 25`), even with multi-reference runs.

### 6.3 Parity Plan for `eeg_agent_gcp`

When porting to `/home/aboncz/workspace/eeg_agent_gcp`:

| Layer | Local (`eeg_agent`) | GCP (`eeg_agent_gcp`) |
| :--- | :--- | :--- |
| **Database Index** | SQLite `runs_index` (`ALTER TABLE` in `src/web/db.py`) | Cloud SQL PostgreSQL `runs_index` migration adding `reference_run_id`, `reference_run_ids`, `is_template` (`src/web/db_postgres.py` + `src/web/db.py`). |
| **Agent Tools (`search_past_runs`, `read_reference_run_file`)** | Reads local SQLite + `output/<id>/` | Uses active DB adapter (`search_runs`) and active `ArtifactStore` (`GCSArtifactStore` or `LocalArtifactStore`) via `read_text()`, running with **zero Compute Engine VM uptime** during Phase 1 planning. |
| **Lineage & Template Updates** | Writes SQLite + local `run_memory.json` | Updates Cloud SQL + `ArtifactStore` (`write_text("run_memory.json", ...)`) cleanly. |

---

## 7. Phased Implementation & Verification Roadmap

| Phase | Included Steps | Target Files | Acceptance & Verification |
| :--- | :--- | :--- | :--- |
| **Phase A: Agent Discovery & Structured Memory** *(Implemented)* | Step 1 (`search_past_runs`, prompt discovery, state promotion) + Step 2 (`methodology` schema, priority serialization) + Step 3 (Adaptation Diff prompts) | `src/tools/reference_run_reader.py`, `src/agents/planner.py`, `src/agents/executor.py`, `src/agents/critic.py`, `src/graph/state.py`, `src/graph/workflow.py`, `src/web/finalize.py`, `src/web/server.py`, `main.py`, `tests/` | Unit tests for `search_past_runs` (clamping, filtering, empty/missing DB), `planner_node` state promotion, `_extract_methodology_heuristic`, `_format_reference_run_for_prompt` priority order, role prompts, and `reuse_mode`. Live E2E test: mention a named run only in directive text (without UI picker) and verify Planner discovers it and replicates parameters. |
| **Phase B: Lineage & Templates Backend/UI** *(Implemented)* | Step 4 (`@mention`, Reference Preview card, starter directive, `reuse_mode`, templates) + Step 5 (`runs_index` migration, `GET /api/runs/{id}/memory`, lineage badges) | `src/web/db.py`, `src/web/server.py`, `ui/src/lib/types.ts`, `ui/src/lib/api.ts`, `ui/src/components/data-intake-form.tsx`, `ui/src/components/run-summary-card.tsx`, `ui/src/app/run/[runId]/page.tsx` | FastAPI `TestClient` tests for `reference_run_id` persistence, `is_template` `PATCH`/`GET` filtering, `GET /api/runs/{id}/memory` path safety; Next.js `npm run lint && npx tsc --noEmit && npm run build`; Playwright/browser verification of `@mention` selection and lineage link. |
| **Phase C: Cloud Parity (`eeg_agent_gcp`)** *(Implemented)* | Port Phases A–B to GCS `ArtifactStore` + Cloud SQL PostgreSQL backend | `eeg_agent_gcp/src/...`, `eeg_agent_gcp/tests/...`, `eeg_agent_gcp/ui/...` | Full `eeg_agent_gcp` `pytest` suite (mocked GCS/Postgres + local fallback) and UI lint/tsc/build pass. |
