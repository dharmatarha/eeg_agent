"""
FastAPI bridge server for the EEG-ADK Multi-Agent System.

Wraps the existing LangGraph workflow with HTTP + WebSocket endpoints
so the assistant-ui React frontend can drive the analysis pipeline.

Usage:
    uvicorn src.web.server:app --host 127.0.0.1 --port 8000

The server binds to localhost only (no auth required).
Supports one active run at a time (single-session design).
"""

import ast
import asyncio
import csv
import hmac
import inspect
import io
import json
import logging
import mimetypes
import os
import posixpath
import shutil
import sys
import threading
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from src.graph.workflow import build_workflow, close_default_checkpointer, _sweep_local_run_plots
from src.tools.jupyter_exec import CURRENT_RUN_ID
from src.tools.metadata_extractor import metadata_extractor
from src.utils.logging_config import setup_logging
from src.utils.path_resolver import scan_non_bids_directory, to_container_data_path
from src.web.finalize import (
    finalize_run,
    generate_run_summary,
    build_fallback_summary,
    split_report_sections,
)
from src.web.db import (
    init_db,
    insert_run,
    update_run_status,
    update_run_name,
    update_run_summary,
    update_run_template,
    update_run_study_tag,
    update_run_reference_lineage,
    resolve_run_id,
    search_runs,
    delete_run as delete_run_db,
    prune_intermediate_checkpoints,
    list_runs as list_runs_db,
    get_run_by_id,
    sync_past_runs,
    mark_interrupted_runs,
)
from langchain_core.callbacks import BaseCallbackHandler

class AgentProgressCallbackHandler(BaseCallbackHandler):
    """
    LangChain callback handler that intercepts tool starts/ends, LLM starts/ends,
    and streams real-time status and artifact events back to the client.
    """
    def __init__(self, run_id: str, loop: asyncio.AbstractEventLoop, broadcast_func):
        self.run_id = run_id
        self.loop = loop
        self.broadcast_func = broadcast_func
        self.tool_inputs = {}
        self.code_block_index = 0
        self.plot_index = 0
        self.saw_chain_events = False
        self.streamed_code_blocks: list[dict] = []
        self.streamed_plots: list[str] = []
        self.iter_blocks_streamed = 0
        self.iter_plots_streamed = 0
        self.iter_streamed_plots: list[str] = []

    def _broadcast(self, event: dict):
        if self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast_func(event), self.loop)

    @staticmethod
    def _parse_tool_input(input_str: Any) -> Any:
        if isinstance(input_str, dict):
            return input_str
        if not isinstance(input_str, str):
            return input_str
        try:
            return json.loads(input_str)
        except Exception:
            pass
        try:
            return ast.literal_eval(input_str)
        except Exception:
            return input_str

    @staticmethod
    def _parse_tool_output(output: Any) -> dict:
        if isinstance(output, dict):
            return output
        artifact = getattr(output, "artifact", None)
        raw = output.content if hasattr(output, "content") else output
        if isinstance(raw, dict):
            parsed = dict(raw)
        else:
            if isinstance(raw, list):
                parts = []
                for part in raw:
                    if isinstance(part, str):
                        parts.append(part)
                    elif isinstance(part, dict) and "text" in part:
                        parts.append(str(part["text"]))
                    else:
                        parts.append(str(part))
                raw = "".join(parts)
            parsed = json.loads(str(raw))
        if isinstance(parsed, dict) and isinstance(artifact, dict):
            if isinstance(artifact.get("images"), list) and not parsed.get("images"):
                parsed["images"] = artifact["images"]
            if isinstance(artifact.get("logs"), str) and artifact["logs"]:
                parsed["logs"] = artifact["logs"]
        return parsed

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        phase_str = "executor"
        entry = _get_active_run(self.run_id)
        if entry:
            phase = entry["phase"]
            phase_str = phase.value if hasattr(phase, "value") else str(phase)

        message = "🤖 AI is generating thoughts and code..."
        if phase_str == "planner":
            message = "🤖 Planner is generating the analysis plan..."
        elif phase_str == "critic":
            message = "🤖 Critic is reviewing the analysis..."

        self._broadcast({
            "type": "status",
            "phase": phase_str,
            "message": message,
        })

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        name = serialized.get("name", "") or kwargs.get("name", "")
        raw_input = kwargs.get("inputs") if isinstance(kwargs.get("inputs"), dict) else input_str
        self.tool_inputs[run_id] = (name, raw_input)
        parsed_input = self._parse_tool_input(raw_input)

        if name == "stateful_jupyter_exec":
            msg = "💻 Running python analysis script in the Jupyter Sandbox..."
        elif name == "scientific_rag":
            query = parsed_input.get("query", input_str) if isinstance(parsed_input, dict) else input_str
            msg = f"🔍 Searching offline Vector DB for: '{query}'..."
        elif name == "web_search":
            query = parsed_input.get("query", input_str) if isinstance(parsed_input, dict) else input_str
            msg = f"🌐 Searching the web for: '{query}'..."
        elif name == "metadata_extractor":
            msg = "📋 Peeking into raw file headers to extract metadata..."
        elif name == "bids_inspector":
            msg = "📁 Inspecting BIDS dataset structure..."
        elif name == "dataset_explorer":
            msg = "📂 Exploring dataset directory..."
        elif name == "read_reference_run_file":
            msg = "📖 Reading reference run files for code consistency..."
        elif name == "search_past_runs":
            query = parsed_input.get("query", input_str) if isinstance(parsed_input, dict) else input_str
            msg = f"🔎 Searching past runs matching '{query}'..."
        else:
            msg = f"Executing tool: {name}..."

        phase_str = "executor"
        entry = _get_active_run(self.run_id)
        if entry:
            phase = entry["phase"]
            phase_str = phase.value if hasattr(phase, "value") else str(phase)

        self._broadcast({
            "type": "status",
            "phase": phase_str,
            "message": msg,
        })

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        tool_info = self.tool_inputs.pop(run_id, None)
        if not tool_info:
            return
        name, input_str = tool_info

        phase_str = "executor"
        entry = _get_active_run(self.run_id)
        if entry:
            phase = entry["phase"]
            phase_str = phase.value if hasattr(phase, "value") else str(phase)

        if name == "stateful_jupyter_exec":
            try:
                res = self._parse_tool_output(output)
                logs = res.get("logs", "")
                error = res.get("error", False)
                images = res.get("images", [])

                parsed_input = self._parse_tool_input(input_str)
                code = (
                    parsed_input.get("code_string", input_str)
                    if isinstance(parsed_input, dict)
                    else str(input_str)
                )

                # Record & broadcast code block immediately
                self.streamed_code_blocks.append({
                    "code": code,
                    "logs": logs,
                    "error": bool(error),
                })
                self._broadcast({
                    "type": "code_block",
                    "index": self.code_block_index,
                    "code": code,
                    "logs": logs,
                    "error": error,
                })
                self.code_block_index += 1
                self.iter_blocks_streamed += 1

                # Record & broadcast plots immediately
                for img in images:
                    self.streamed_plots.append(img)
                    self.iter_streamed_plots.append(img)
                    self._broadcast({
                        "type": "plot",
                        "index": self.plot_index,
                        "base64": img,
                    })
                    self.plot_index += 1
                    self.iter_plots_streamed += 1

                self._broadcast({
                    "type": "status",
                    "phase": phase_str,
                    "message": f"Finished executing code block. Success={not error}.",
                })
            except Exception as e:
                logger.error("Callback failed parsing stateful_jupyter_exec output: %s", e)
        elif name == "scientific_rag":
            self._broadcast({
                "type": "status",
                "phase": phase_str,
                "message": "🔍 Offline search completed.",
            })
        elif name == "web_search":
            self._broadcast({
                "type": "status",
                "phase": phase_str,
                "message": "🌐 Web search completed.",
            })
        elif name == "search_past_runs":
            self._broadcast({
                "type": "status",
                "phase": phase_str,
                "message": "🔎 Past run search completed.",
            })

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        meta = kwargs.get("metadata") or {}
        node_name = meta.get("langgraph_node") or (serialized or {}).get("name")
        entry = _get_active_run(self.run_id)
        if not entry:
            return
        if node_name == "critic":
            self.saw_chain_events = True
            if entry.get("phase") != RunPhase.REVIEWING:
                entry["phase"] = RunPhase.REVIEWING
                self._broadcast({
                    "type": "status",
                    "phase": RunPhase.REVIEWING.value,
                    "message": "🔍 Critic agent is reviewing the analysis and plots...",
                })
        elif node_name == "executor":
            self.saw_chain_events = True
            self.iter_blocks_streamed = 0
            self.iter_plots_streamed = 0
            self.iter_streamed_plots = []
            if entry.get("phase") != RunPhase.EXECUTING:
                entry["phase"] = RunPhase.EXECUTING

# ---------------------------------------------------------------------------
# Initialization & Paths
# ---------------------------------------------------------------------------

load_dotenv(override=True)
setup_logging()

logger = logging.getLogger("eeg_agent.web")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DEFAULT_DATA_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, "data"))
_INITIAL_DATA_DIR = os.path.abspath(os.environ.get("EEG_DATA_DIR") or _DEFAULT_DATA_DIR)
DATA_DIR = _INITIAL_DATA_DIR
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
DB_PATH = os.path.join(PROJECT_ROOT, "logs", "checkpoints.sqlite")


def _get_data_dir() -> str:
    """Return the active data directory, honoring runtime EEG_DATA_DIR updates or test patches."""
    if DATA_DIR != _INITIAL_DATA_DIR:
        return os.path.abspath(DATA_DIR)
    env_dir = os.environ.get("EEG_DATA_DIR")
    return os.path.abspath(env_dir) if env_dir else _DEFAULT_DATA_DIR

async def _flush_active_run_on_shutdown() -> None:
    """Best-effort graceful flush of active Phase 3 work on backend shutdown."""
    for run in _all_active_runs():
        phase = run.get("phase")
        if phase not in (RunPhase.EXECUTING, RunPhase.REVIEWING, RunPhase.FINALIZING):
            continue
        run_id = run.get("run_id")
        if not run_id:
            continue
        logger.warning("Backend shutdown received during %s for active run %s; flushing partial state.", phase, run_id)
        cancel_ev = run.get("cancel_event")
        if cancel_ev is not None:
            cancel_ev.set()
        try:
            await asyncio.to_thread(
                _persist_partial_run_artifacts,
                run.get("graph_app"),
                run_id,
                run.get("callback_handler"),
            )
        except Exception as exc:
            logger.warning("Shutdown partial artifact flush failed for %s: %s", run_id, exc)
        try:
            await asyncio.to_thread(
                update_run_status,
                DB_PATH,
                run_id,
                RunPhase.FAILED.value,
                failure_reason="backend_shutdown",
            )
        except Exception as exc:
            logger.warning("Shutdown status update failed for %s: %s", run_id, exc)
        try:
            await asyncio.to_thread(_cleanup_sandbox_kernel, True, run_id)
        except Exception as exc:
            logger.warning("Shutdown sandbox kernel cleanup failed for %s: %s", run_id, exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize database schema, synchronize past runs, and reconcile interrupted runs on startup
    init_db(DB_PATH)
    sync_past_runs(DB_PATH, OUTPUT_DIR)
    mark_interrupted_runs(DB_PATH, preserve_hitl=True)
    try:
        yield
    finally:
        await _flush_active_run_on_shutdown()
        pending_tasks = []
        for entry in _all_active_runs():
            t = entry.get("task")
            if t is not None and hasattr(t, "done") and not t.done():
                t.cancel()
                pending_tasks.append(t)
        if pending_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending_tasks, return_exceptions=True),
                    timeout=3.0,
                )
            except asyncio.TimeoutError:
                pass
        close_default_checkpointer()

app = FastAPI(
    title="EEG-ADK Web Bridge",
    description="Bridge server connecting the assistant-ui frontend to the EEG multi-agent graph.",
    version="0.1.0",
    lifespan=lifespan,
)

def _get_cors_origins() -> list[str]:
    """Return allowed CORS origins from CORS_ORIGINS env var or localhost defaults."""
    raw = os.environ.get("CORS_ORIGINS", "")
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["http://localhost:3000", "http://127.0.0.1:3000"]


# CORS: allow the Next.js UI (configurable via CORS_ORIGINS for LAN/custom hosts)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# EEG file extensions we surface in the browser
EEG_EXTENSIONS = {".fif", ".set", ".edf", ".bdf", ".vhdr", ".cnt", ".cdt", ".xdf", ".mff"}
MAX_EVENT_LOG_PLOT_BYTES = 32 * 1024 * 1024


# ---------------------------------------------------------------------------
# Concurrent Phase 0–2 planning registry + FIFO Phase 3 execution queue
# ---------------------------------------------------------------------------

active_run: Optional[dict] = None  # Legacy alias synced for backward compatibility
active_runs: dict[str, dict] = {}
MAX_CONCURRENT_PLANNING_RUNS = max(
    1, int(os.environ.get("MAX_CONCURRENT_PLANNING_RUNS", "8"))
)
_active_run_lock = asyncio.Lock()
_vm_execution_locks: dict[int, asyncio.Lock] = {}
_vm_execution_queue: list[str] = []


def _get_vm_execution_lock() -> asyncio.Lock:
    """Return the sandbox execution lock bound to the active running event loop."""
    loop = asyncio.get_running_loop()
    lock = _vm_execution_locks.get(id(loop))
    if lock is None:
        lock = asyncio.Lock()
        _vm_execution_locks[id(loop)] = lock
    return lock


def _get_active_run(run_id: str) -> Optional[dict]:
    """Look up an active run in `active_runs`, falling back to legacy patched `active_run`."""
    if not run_id:
        return None
    found = active_runs.get(run_id)
    if found is not None:
        return found
    if active_run and active_run.get("run_id") == run_id:
        return active_run
    return None


def _all_active_runs() -> list[dict]:
    items = list(active_runs.values())
    if active_run and active_run.get("run_id") not in active_runs:
        items.append(active_run)
    return items


def _sync_legacy_active_run() -> None:
    """Keep module-level `active_run` synced to the executing or most recent run."""
    global active_run
    if not active_runs:
        # Preserve a directly-patched module-level `active_run` (legacy unit tests)
        return
    exec_phases = {RunPhase.EXECUTING, RunPhase.REVIEWING, RunPhase.FINALIZING}
    for entry in active_runs.values():
        if entry.get("phase") in exec_phases:
            active_run = entry
            return
    active_run = next(iter(reversed(list(active_runs.values()))), None)


def _register_active_run(run_id: str, run: dict) -> None:
    active_runs[run_id] = run
    _sync_legacy_active_run()


def _unregister_active_run(run_id: str) -> None:
    global active_run
    active_runs.pop(run_id, None)
    if run_id in _vm_execution_queue:
        try:
            _vm_execution_queue.remove(run_id)
        except ValueError:
            pass
    if active_runs:
        _sync_legacy_active_run()
    elif active_run and active_run.get("run_id") == run_id:
        active_run = None


def _prepare_run_kernel(run_id: str | None = None) -> None:
    """Reset any cached Jupyter kernel for `run_id` before Phase 3 so runs do not share RAM state."""
    from src import config as app_config

    if app_config.is_testing:
        return
    try:
        from src.tools.jupyter_exec import reset_run_kernel

        reset_run_kernel(run_id=run_id)
    except Exception as e:
        logger.debug("Skipping sandbox kernel reset: %s", e)


def _cleanup_sandbox_kernel(interrupt: bool = False, run_id: str | None = None) -> None:
    """Best-effort interrupt and deletion of the active Jupyter kernel for `run_id`."""
    from src import config as app_config

    if app_config.is_testing:
        return
    try:
        from src.tools.jupyter_exec import delete_kernel, interrupt_kernel

        if interrupt:
            interrupt_kernel(run_id=run_id)
        delete_kernel(run_id=run_id)
    except Exception as e:
        logger.debug("Skipping sandbox kernel cleanup: %s", e)


class RunPhase(str, Enum):
    INGEST = "ingest"
    PLANNING = "planner"
    AWAITING_HITL = "awaiting_hitl"
    QUEUED = "queued"
    EXECUTING = "executor"
    REVIEWING = "critic"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class CreateRunRequest(BaseModel):
    data_path: str = Field(
        "", description="Path relative to the data/ directory (e.g. 'sample.fif'); optional for followup_derivatives"
    )
    directive: str = Field(
        ..., description="High-level analysis directive"
    )
    reference_run_id: Optional[str] = Field(
        None, description="Thread ID or run name of a past run to use as reference"
    )
    reference_run_ids: Optional[list[str]] = Field(
        None, description="Optional list of up to 3 reference Thread IDs or run names"
    )
    name: Optional[str] = Field(
        None, description="Optional human-readable name for the run"
    )
    reuse_mode: Literal["adapt_to_dataset", "strict_replicate", "followup_derivatives"] = Field(
        "adapt_to_dataset",
        description="How to apply a referenced run's methodology ('adapt_to_dataset', 'strict_replicate', or 'followup_derivatives')",
    )
    study_tag: Optional[str] = Field(
        None, description="Optional study/project tag for grouping runs in history"
    )


class CreateRunResponse(BaseModel):
    run_id: str
    data_path: str
    container_data_path: str
    is_bids: bool
    name: Optional[str] = None
    study_tag: Optional[str] = None
    reuse_mode: Optional[str] = None
    reference_run_id: Optional[str] = None
    reference_run_ids: list[str] = Field(default_factory=list)


class UpdateRunRequest(BaseModel):
    name: Optional[str] = Field(None, description="New name for the run (or empty/null to clear)")
    is_template: Optional[bool] = Field(None, description="Pin/unpin this run as a reusable protocol template")
    study_tag: Optional[str] = Field(None, description="Optional study/project tag (or empty/null to clear)")


class HitlDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    feedback: Optional[str] = None


class RunSummary(BaseModel):
    run_id: str
    timestamp: str
    directive: str
    is_approved: Optional[bool] = None
    name: Optional[str] = None
    summary: Optional[str] = None
    reference_run_id: Optional[str] = None
    reference_run_ids: Optional[list[str]] = None
    is_template: bool = False


class FileTreeNode(BaseModel):
    name: str
    path: str  # relative to data/
    type: str  # "file" or "directory"
    size: Optional[int] = None  # bytes, for files
    is_bids: bool = False
    children: Optional[list] = None  # for directories


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _build_file_tree(base_path: str, rel_prefix: str = "") -> list[dict]:
    """Recursively build a file tree from base_path, filtering to EEG-relevant items."""
    entries = []
    try:
        items = sorted(os.listdir(base_path))
    except PermissionError:
        return entries

    for item in items:
        # Skip hidden files/dirs
        if item.startswith("."):
            continue

        full_path = os.path.join(base_path, item)
        rel_path = os.path.join(rel_prefix, item) if rel_prefix else item

        if os.path.isdir(full_path):
            if item.lower().endswith(".mff"):
                entries.append(
                    {
                        "name": item,
                        "path": rel_path,
                        "type": "file",
                        "is_bids": False,
                    }
                )
                continue
            children = _build_file_tree(full_path, rel_path)
            # Check BIDS markers
            is_bids = os.path.exists(
                os.path.join(full_path, "dataset_description.json")
            ) or any(
                d.startswith("sub-")
                for d in os.listdir(full_path)
                if os.path.isdir(os.path.join(full_path, d))
            )
            entries.append(
                {
                    "name": item,
                    "path": rel_path,
                    "type": "directory",
                    "is_bids": is_bids,
                    "children": children,
                }
            )
        elif os.path.isfile(full_path):
            _, ext = os.path.splitext(item)
            if ext.lower() in EEG_EXTENSIONS:
                entries.append(
                    {
                        "name": item,
                        "path": rel_path,
                        "type": "file",
                        "size": os.path.getsize(full_path),
                    }
                )

    return entries


def _resolve_safe_data_path(rel_path: str) -> str:
    """Resolve a data path relative to data directory, blocking traversal and symlink escapes."""
    if not rel_path or os.path.isabs(rel_path):
        raise HTTPException(status_code=400, detail="Data path escapes the data directory.")
    real_data_dir = os.path.realpath(_get_data_dir())
    real_target = os.path.realpath(os.path.abspath(os.path.join(real_data_dir, rel_path)))
    try:
        contained = os.path.commonpath([real_data_dir, real_target]) == real_data_dir
    except ValueError:
        contained = False
    if not contained:
        raise HTTPException(status_code=400, detail="Data path escapes the data directory.")
    return real_target


def _resolve_safe_run_dir(resolved_id: str) -> str:
    """Resolve a run output directory under OUTPUT_DIR, blocking traversal and escapes."""
    if not resolved_id or resolved_id in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid run ID.")
    real_output_dir = os.path.realpath(os.path.abspath(OUTPUT_DIR))
    real_target = os.path.realpath(os.path.abspath(os.path.join(real_output_dir, resolved_id)))
    try:
        contained = os.path.commonpath([real_output_dir, real_target]) == real_output_dir
    except ValueError:
        contained = False
    if not contained or real_target == real_output_dir:
        raise HTTPException(status_code=400, detail="Invalid run ID.")
    return real_target


def _load_reference_memory(ref_run_id: str) -> Optional[dict]:
    """Load run_memory.json for a previous run (accepts run_id or run name), or None if not found."""
    resolved_id = (resolve_run_id(DB_PATH, ref_run_id) or ref_run_id or "").strip()
    if not resolved_id or resolved_id in {".", ".."} or any(sep in resolved_id for sep in ("/", "\\", "\x00")):
        return None
    output_root = os.path.realpath(os.path.abspath(OUTPUT_DIR))
    ref_dir = os.path.realpath(os.path.abspath(os.path.join(output_root, resolved_id)))
    if os.path.commonpath([output_root, ref_dir]) != output_root or ref_dir == output_root:
        return None
    ref_memory_path = os.path.join(ref_dir, "run_memory.json")
    if not os.path.exists(ref_memory_path):
        return None
    with open(ref_memory_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _update_run_memory_fields(run_id: str, updates: dict) -> None:
    """Update fields inside output/{run_id}/run_memory.json if it exists."""
    output_root = os.path.realpath(os.path.abspath(OUTPUT_DIR))
    run_dir = os.path.realpath(os.path.abspath(os.path.join(output_root, run_id)))
    if os.path.commonpath([output_root, run_dir]) != output_root or run_dir == output_root:
        return
    memory_path = os.path.join(run_dir, "run_memory.json")
    if not os.path.exists(memory_path):
        return
    try:
        with open(memory_path, "r", encoding="utf-8") as f:
            mem = json.load(f)
        mem.update(updates)
        tmp_path = memory_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(mem, f, indent=2)
        os.replace(tmp_path, memory_path)
    except Exception as e:
        logger.warning("Failed to update run_memory.json for %s: %s", run_id, e)


def _detect_is_bids(data_path: str) -> bool:
    """Fast check to see if a directory matches BIDS format, without loading any files."""
    if os.path.isdir(data_path):
        desc_exists = os.path.exists(
            os.path.join(data_path, "dataset_description.json")
        )
        try:
            has_sub_dirs = any(
                d.startswith("sub-")
                for d in os.listdir(data_path)
                if os.path.isdir(os.path.join(data_path, d))
            )
        except OSError:
            has_sub_dirs = False
        return desc_exists or has_sub_dirs
    return False


def _extract_metadata(data_path: str, container_data_path: str) -> tuple[str, bool]:
    """
    Extract metadata from the data path, mirroring main.py's pre-flight logic.
    Returns (raw_metadata_json_string, is_bids).
    """
    is_bids = False

    if os.path.isdir(data_path):
        desc_exists = os.path.exists(
            os.path.join(data_path, "dataset_description.json")
        )
        has_sub_dirs = any(
            d.startswith("sub-")
            for d in os.listdir(data_path)
            if os.path.isdir(os.path.join(data_path, d))
        )
        if desc_exists or has_sub_dirs:
            is_bids = True

    if is_bids:
        logger.info("BIDS dataset detected at %s. Invoking bids_inspector...", data_path)
        from src.tools.bids_inspector import bids_inspector

        raw_metadata = bids_inspector.invoke({"bids_root": data_path})
    elif os.path.isdir(data_path) and not data_path.lower().endswith(".mff"):
        logger.info("Directory detected at %s. Scanning contents recursively...", data_path)
        raw_metadata = scan_non_bids_directory(
            data_path,
            container_data_path,
            extractor=metadata_extractor,
            data_dir=_get_data_dir(),
        )
    else:
        logger.info("Extracting metadata for %s...", data_path)
        raw_metadata = metadata_extractor.invoke({"file_path": data_path})

    return raw_metadata, is_bids


# ---------------------------------------------------------------------------
# REST Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/data/browse")
async def browse_data():
    """Return a recursive directory tree of the data/ directory."""
    data_dir = _get_data_dir()
    await asyncio.to_thread(os.makedirs, data_dir, exist_ok=True)
    tree = await asyncio.to_thread(_build_file_tree, data_dir)
    return JSONResponse(content={"data_dir": "/mnt/data", "tree": tree})


@app.get("/api/config/auth")
async def get_auth_config():
    """Return lightweight auth configuration flags for the UI."""
    admin_key = os.environ.get("ADMIN_API_KEY", "").strip()
    return JSONResponse(content={"delete_requires_admin_key": bool(admin_key)})


@app.get("/api/runs")
async def list_runs(
    q: Optional[str] = Query(None, description="Search query across run name, id, directive, summary, and data path"),
    status: Optional[str] = Query(None, description="Optional run status filter"),
    approved_only: bool = Query(False, description="Only return critic-approved runs"),
    templates_only: bool = Query(False, description="Only return runs pinned as protocol templates"),
    study_tag: Optional[str] = Query(None, description="Filter runs by study/project tag"),
):
    """List and search past completed and active runs from the SQLite database."""
    if q is None and status is None and not approved_only and not templates_only and study_tag is None:
        runs = await asyncio.to_thread(list_runs_db, DB_PATH)
    else:
        runs = await asyncio.to_thread(
            search_runs,
            DB_PATH,
            q=q,
            status=status,
            approved_only=approved_only,
            templates_only=templates_only,
            study_tag=study_tag,
        )
    return JSONResponse(content={"runs": runs})


def _append_bounded_event_log(event_log: list[dict], payload: dict) -> None:
    """Append an event to `event_log`, capping cached Base64 plot memory."""
    if payload.get("type") == "plot" and isinstance(payload.get("base64"), str):
        new_bytes = len(payload["base64"])
        if new_bytes > MAX_EVENT_LOG_PLOT_BYTES:
            return
        plot_indices = [
            idx
            for idx, ev in enumerate(event_log)
            if ev.get("type") == "plot" and isinstance(ev.get("base64"), str)
        ]
        total_plot_bytes = sum(len(event_log[idx]["base64"]) for idx in plot_indices)
        removed = 0
        for idx in plot_indices:
            if total_plot_bytes + new_bytes <= MAX_EVENT_LOG_PLOT_BYTES:
                break
            popped = event_log.pop(idx - removed)
            total_plot_bytes -= len(popped["base64"])
            removed += 1
    event_log.append(payload)


async def _broadcast_to_run(run: dict, event: dict) -> None:
    """Append a sequenced event to `run["event_log"]` and fan out to connected WebSockets."""
    lock = run.setdefault("event_lock", asyncio.Lock())
    async with lock:
        seq = run.get("event_seq", 0) + 1
        run["event_seq"] = seq
        payload = {**event, "seq": seq}
        _append_bounded_event_log(run.setdefault("event_log", []), payload)
        sockets = run.setdefault("websockets", set())
        disconnected = set()
        for ws in list(sockets):
            try:
                await ws.send_json(payload)
            except Exception:
                disconnected.add(ws)
        sockets -= disconnected


async def _close_run_websockets(run: dict, code: int = 1000) -> None:
    """Close all WebSocket observers attached to `run`."""
    sockets = run.setdefault("websockets", set())
    for ws in list(sockets):
        try:
            res = ws.close(code=code)
            if inspect.isawaitable(res):
                await res
        except Exception:
            pass
    sockets.clear()


async def _cancel_active_run(run_id: str, reason: str = "Run cancelled by user.") -> Optional[str]:
    """Cancel an active run (accepts run_id or run name), notify observers, and unregister it."""
    resolved_id = resolve_run_id(DB_PATH, run_id) or run_id
    run = _get_active_run(resolved_id)
    if not run:
        return None
    entered_phase_3 = run.get("phase") in {RunPhase.EXECUTING, RunPhase.REVIEWING, RunPhase.FINALIZING}
    run["phase"] = RunPhase.FAILED
    run["cancelled"] = True
    cancel_ev = run.get("cancel_event")
    if cancel_ev is not None:
        cancel_ev.set()

    ok_code_count, plot_count = await asyncio.to_thread(
        _persist_partial_run_artifacts,
        run.get("graph_app"),
        resolved_id,
        run.get("callback_handler"),
    )
    fallback_summary = None
    if run.get("directive") or ok_code_count or plot_count:
        fallback_summary = build_fallback_summary(
            directive=run.get("directive", ""),
            data_path=run.get("container_data_path", ""),
            is_approved=None,
            code_count=ok_code_count,
            plot_count=plot_count,
        )
        run["summary"] = fallback_summary
        update_run_summary(DB_PATH, resolved_id, fallback_summary)

    cancel_payload: dict[str, Any] = {
        "type": "cancelled",
        "thread_id": resolved_id,
        "message": reason,
    }
    if fallback_summary is not None:
        cancel_payload["summary"] = fallback_summary
    if run.get("timestamp") is not None:
        cancel_payload["timestamp"] = run.get("timestamp")

    await _broadcast_to_run(run, cancel_payload)
    await _close_run_websockets(run, code=1000)
    if run.get("task"):
        run["task"].cancel()
    _unregister_active_run(resolved_id)
    update_run_status(DB_PATH, resolved_id, RunPhase.FAILED.value, failure_reason="cancelled")
    if entered_phase_3:
        try:
            asyncio.get_running_loop().create_task(
                asyncio.to_thread(_cleanup_sandbox_kernel, True, resolved_id)
            )
        except RuntimeError:
            pass
    return resolved_id


def _persist_partial_run_artifacts(
    graph_app: Any,
    run_id: str,
    cb: Optional[AgentProgressCallbackHandler],
) -> tuple[int, int]:
    """
    Persist streamed code blocks and plots into the LangGraph checkpoint on failure/cancel
    so reloading or switching back to an aborted run preserves partial execution artifacts.
    Returns (successful_code_count, plot_count).
    """
    if graph_app is None or cb is None:
        return 0, 0

    config = {"configurable": {"thread_id": run_id}}
    existing_blocks: list[dict] = []
    existing_plots: list[str] = []
    try:
        snapshot = graph_app.get_state(config)
        if snapshot and snapshot.values:
            existing_blocks = list(snapshot.values.get("executed_code_blocks") or [])
            existing_plots = list(snapshot.values.get("generated_plots") or [])
    except Exception as e:
        logger.debug("Could not read checkpoint state before partial artifact persist for %s: %s", run_id, e)

    streamed_blocks = list(cb.streamed_code_blocks)
    # Prefer current iteration's plots so Critic retries do not concatenate prior attempts
    candidate_plots = list(cb.iter_streamed_plots) if cb.iter_streamed_plots else list(cb.streamed_plots)
    update_payload: dict[str, Any] = {}
    if len(streamed_blocks) > len(existing_blocks):
        # executed_code_blocks uses operator.add in AgentState, so only append unseen tail
        update_payload["executed_code_blocks"] = streamed_blocks[len(existing_blocks):]
    if cb.iter_streamed_plots:
        if candidate_plots != existing_plots:
            update_payload["generated_plots"] = candidate_plots
    elif len(candidate_plots) > len(existing_plots):
        update_payload["generated_plots"] = candidate_plots

    if update_payload:
        try:
            graph_app.update_state(config, update_payload)
        except Exception as e:
            logger.warning("Failed to persist partial run artifacts for %s: %s", run_id, e)

    final_blocks = streamed_blocks if len(streamed_blocks) >= len(existing_blocks) else existing_blocks
    final_plots = candidate_plots if candidate_plots else existing_plots
    ok_code_count = len([b for b in final_blocks if not b.get("error")])
    return ok_code_count, len(final_plots)


async def run_execution_loop(run_id: str, resume_from_hitl: bool = False):
    """
    Background execution loop for the LangGraph workflow.
    Supports concurrent Phase 0–2 planning and serializes Phase 3–4 execution
    through a FIFO queue with per-run Jupyter kernel isolation.
    """
    run = _get_active_run(run_id)
    if not run:
        return

    entered_phase_3 = False
    vm_lock_acquired = False
    vm_lock: Optional[asyncio.Lock] = None
    run_ctx_token = CURRENT_RUN_ID.set(run_id)
    graph_app = None
    cb: Optional[AgentProgressCallbackHandler] = None

    async def broadcast_event(event: dict):
        if _get_active_run(run_id) is None:
            return
        await _broadcast_to_run(run, event)

    try:
        loop = asyncio.get_running_loop()
        if resume_from_hitl and run.get("graph_app") is not None and run.get("graph_config") is not None:
            graph_app = run["graph_app"]
            config = dict(run["graph_config"])
            cb = AgentProgressCallbackHandler(run_id, loop, broadcast_event)
            config["callbacks"] = [cb]
            run["graph_config"] = config
            run["callback_handler"] = cb
            is_first_planning = False
            skip_initial_plan = True
        else:
            # --- Phase 0: Metadata Ingestion ---
            await broadcast_event(
                {
                    "type": "status",
                    "phase": "ingest",
                    "message": "Initializing session and scanning files...",
                }
            )

            try:
                logger.info("Run %s: Asynchronously extracting metadata for %s...", run_id, run["data_path"])
                raw_metadata, _ = await asyncio.to_thread(
                    _extract_metadata, run["data_path"], run["container_data_path"]
                )
                run["initial_state"]["raw_metadata"] = raw_metadata
                try:
                    parsed_meta = json.loads(raw_metadata) if isinstance(raw_metadata, str) else {}
                except Exception:
                    parsed_meta = {}
                if isinstance(parsed_meta, dict) and parsed_meta.get("privacy_notice"):
                    notice = str(parsed_meta["privacy_notice"])
                    run["privacy_notice"] = notice
                    run["initial_state"]["privacy_notice"] = notice
                    await broadcast_event(
                        {
                            "type": "privacy_notice",
                            "message": notice,
                            "redacted_fields": parsed_meta.get("redacted_phi_fields") or [],
                        }
                    )
            except Exception as e:
                logger.error("Metadata extraction failed for run %s: %s", run_id, e)
                update_run_status(
                    DB_PATH,
                    run_id,
                    RunPhase.FAILED.value,
                    failure_reason=f"error: {str(e)}",
                )
                await broadcast_event(
                    {
                        "type": "error",
                        "message": f"Metadata extraction failed: {str(e)}",
                    }
                )
                if _get_active_run(run_id) is not None:
                    _unregister_active_run(run_id)
                return

            # Build the graph
            logger.info("Building workflow for run %s in background...", run_id)
            graph_app = build_workflow(db_path=DB_PATH)
            cb = AgentProgressCallbackHandler(run_id, loop, broadcast_event)
            config = {
                "configurable": {"thread_id": run_id},
                "callbacks": [cb]
            }
            run["graph_app"] = graph_app
            run["graph_config"] = config
            run["callback_handler"] = cb
            is_first_planning = True
            skip_initial_plan = False

        # --- Phase 1 & 2: Planning and HITL Revision Loop ---
        while True:
            if not skip_initial_plan:
                if is_first_planning:
                    await broadcast_event(
                        {
                            "type": "status",
                            "phase": "planner",
                            "message": "Planner agent is generating the analysis plan...",
                        }
                    )
                run["phase"] = RunPhase.PLANNING
                update_run_status(DB_PATH, run_id, RunPhase.PLANNING.value)

                # Run the graph until it hits the interrupt_before=["approval_gate"]
                # First run: start from initial_state. Subsequent runs (loops): resume execution by passing None
                initial_val = run["initial_state"] if is_first_planning else None
                await asyncio.to_thread(
                    _run_graph_phase_1, graph_app, initial_val, config
                )
                is_first_planning = False

                # Read the state after planner completes
                state_after_plan = graph_app.get_state(config)
                plan_text = state_after_plan.values.get("analysis_plan", "")
                discovered_ref = state_after_plan.values.get("reference_run")
                if discovered_ref:
                    ref_list = discovered_ref if isinstance(discovered_ref, list) else [discovered_ref]
                    ref_ids = [
                        str(item.get("thread_id") or item.get("run_id")).strip()
                        for item in ref_list
                        if isinstance(item, dict) and (item.get("thread_id") or item.get("run_id"))
                    ]
                    if ref_ids:
                        run["reference_run_id"] = ref_ids[0]
                        run["reference_run_ids"] = ref_ids
                        update_run_reference_lineage(DB_PATH, run_id, ref_ids[0], ref_ids)

                await broadcast_event({
                    "type": "plan_ready",
                    "plan": plan_text,
                    "plan_kind": state_after_plan.values.get("plan_kind") or "plan_ready",
                })
                plan_kind = state_after_plan.values.get("plan_kind") or "plan_ready"
                run["plan_kind"] = plan_kind

                # --- Phase 2: HITL — wait for user decision ---
                run["hitl_event"].clear()
                run["phase"] = RunPhase.AWAITING_HITL
                update_run_status(DB_PATH, run_id, RunPhase.AWAITING_HITL.value)
                await broadcast_event({
                    "type": "hitl_required",
                    "plan": plan_text,
                    "plan_kind": plan_kind,
                })
            else:
                skip_initial_plan = False

            # Wait for the HITL event to be set (triggered from WS client or REST call)
            await run["hitl_event"].wait()

            # Check if cancelled while waiting
            if _get_active_run(run_id) is None:
                logger.info("Run %s: Execution aborted during HITL wait.", run_id)
                return

            hitl_decision = run["hitl_decision"]
            if hitl_decision is None:
                # Client cancelled or disconnected
                logger.info("Run %s: HITL cancelled by client.", run_id)
                run["phase"] = RunPhase.FAILED
                run["cancelled"] = True
                update_run_status(DB_PATH, run_id, RunPhase.FAILED.value, failure_reason="cancelled")
                await broadcast_event(
                    {"type": "cancelled", "thread_id": run_id, "message": "Run cancelled."}
                )
                return

            if hitl_decision.get("decision") == "reject":
                run["phase"] = RunPhase.FAILED
                run["plan_rejected"] = True
                update_run_status(
                    DB_PATH,
                    run_id,
                    RunPhase.FAILED.value,
                    is_approved=False,
                    failure_reason="plan_rejected",
                )
                await broadcast_event(
                    {
                        "type": "rejected",
                        "thread_id": run_id,
                        "message": "Plan rejected by user.",
                    }
                )
                return

            # If user provided feedback, loop back to the Planner agent
            feedback = (hitl_decision.get("feedback") or "").strip()
            if feedback:
                run["hitl_decision"] = None
                logger.info("User requested changes on plan. Routing back to planner node.")
                graph_app.update_state(
                    {"configurable": {"thread_id": run_id}},
                    {
                        "plan_approved": False,
                        "planner_feedback": feedback,
                    },
                )
                update_run_status(DB_PATH, run_id, RunPhase.PLANNING.value)
                await broadcast_event(
                    {
                        "type": "status",
                        "phase": "planner",
                        "message": f"Planner agent is revising the plan based on feedback: {feedback}...",
                    }
                )
                continue
            else:
                logger.info("Plan approved by user. Proceeding to code execution.")
                graph_app.update_state(
                    {"configurable": {"thread_id": run_id}},
                    {
                        "plan_approved": True,
                        "planner_feedback": "",
                    },
                )
                update_run_status(DB_PATH, run_id, RunPhase.EXECUTING.value)
                break

        # FIFO queue: serialize only Phase 3–4 execution across concurrent planning runs
        vm_lock = _get_vm_execution_lock()
        if vm_lock.locked():
            if run_id not in _vm_execution_queue:
                _vm_execution_queue.append(run_id)
            pos = _vm_execution_queue.index(run_id) + 1
            run["phase"] = RunPhase.QUEUED
            await asyncio.to_thread(update_run_status, DB_PATH, run_id, RunPhase.QUEUED.value)
            await broadcast_event(
                {
                    "type": "status",
                    "phase": RunPhase.QUEUED.value,
                    "message": f"⏳ Queued for sandbox execution (position #{pos})...",
                    "queue_position": pos,
                }
            )
        await vm_lock.acquire()
        vm_lock_acquired = True
        if run_id in _vm_execution_queue:
            try:
                _vm_execution_queue.remove(run_id)
            except ValueError:
                pass
        if _get_active_run(run_id) is None or run.get("cancelled"):
            return
        CURRENT_RUN_ID.set(run_id)
        run["phase"] = RunPhase.EXECUTING
        if run_id in active_runs:
            _sync_legacy_active_run()

        # Ensure the per-run sandbox output directory exists and kernel is fresh before Phase 3 execution
        os.makedirs(os.path.join(OUTPUT_DIR, run_id), exist_ok=True)
        await asyncio.to_thread(_prepare_run_kernel, run_id)
        entered_phase_3 = True

        # --- Phase 3: Executor → Critic loop (streamed live) ---
        await broadcast_event(
            {
                "type": "status",
                "phase": "executor",
                "message": "Executor agent is running code in the sandbox...",
            }
        )
        run["phase"] = RunPhase.EXECUTING
        update_run_status(DB_PATH, run_id, RunPhase.EXECUTING.value)

        phase2_queue: asyncio.Queue = asyncio.Queue()
        phase2_done = object()
        critic_attempt = 0

        def on_phase2_event(node_name: str, node_data: dict) -> None:
            if loop.is_running():
                loop.call_soon_threadsafe(phase2_queue.put_nowait, (node_name, node_data))

        def invoke_phase2() -> list[tuple[str, dict]]:
            try:
                sig = inspect.signature(_run_graph_phase_2)
                kwargs: dict[str, Any] = {}
                if "on_event" in sig.parameters:
                    kwargs["on_event"] = on_phase2_event
                if "cancel_event" in sig.parameters:
                    kwargs["cancel_event"] = run.get("cancel_event")
                return _run_graph_phase_2(graph_app, config, **kwargs)
            finally:
                if loop.is_running():
                    loop.call_soon_threadsafe(phase2_queue.put_nowait, phase2_done)

        async def handle_phase2_node(node_name: str, node_data: dict) -> bool:
            nonlocal critic_attempt
            if _get_active_run(run_id) is None:
                logger.info("Run %s: Execution cancelled during executor/critic loop.", run_id)
                return False

            if node_name == "executor":
                if not cb.saw_chain_events:
                    run["phase"] = RunPhase.EXECUTING
                update_run_status(DB_PATH, run_id, RunPhase.EXECUTING.value)
                code_blocks = node_data.get("executed_code_blocks", [])
                plots = node_data.get("generated_plots", [])

                # Only emit executor blocks/plots as fallback if callbacks didn't stream them live
                if cb.code_block_index == 0:
                    for block in code_blocks:
                        await broadcast_event(
                            {
                                "type": "code_block",
                                "index": cb.code_block_index,
                                "code": block.get("code", ""),
                                "logs": block.get("logs", ""),
                                "error": block.get("error", False),
                            }
                        )
                        cb.code_block_index += 1

                if cb.plot_index == 0:
                    for b64 in plots:
                        await broadcast_event(
                            {"type": "plot", "index": cb.plot_index, "base64": b64}
                        )
                        cb.plot_index += 1

                await broadcast_event(
                    {
                        "type": "status",
                        "phase": "executor",
                        "message": f"Executed {len(code_blocks)} code block(s), generated {len(plots)} plot(s).",
                    }
                )

            elif node_name == "critic":
                critic_attempt += 1
                feedback_text = node_data.get("critic_feedback", "")
                is_approved = node_data.get("is_approved", False)
                if not cb.saw_chain_events:
                    run["phase"] = RunPhase.REVIEWING
                update_run_status(DB_PATH, run_id, RunPhase.REVIEWING.value, is_approved=is_approved)

                await broadcast_event(
                    {
                        "type": "critic_verdict",
                        "attempt": critic_attempt,
                        "approved": is_approved,
                        "feedback": feedback_text,
                    }
                )

                if not is_approved:
                    if not cb.saw_chain_events:
                        run["phase"] = RunPhase.EXECUTING
                    update_run_status(DB_PATH, run_id, RunPhase.EXECUTING.value)
                    await broadcast_event(
                        {
                            "type": "status",
                            "phase": "executor",
                            "message": "Critic rejected. Executor is retrying...",
                        }
                    )

            return True

        phase2_task = asyncio.create_task(asyncio.to_thread(invoke_phase2))
        streamed_count = 0
        try:
            while True:
                item = await phase2_queue.get()
                if item is phase2_done:
                    break
                streamed_count += 1
                node_name, node_data = item
                if not await handle_phase2_node(node_name, node_data):
                    phase2_task.cancel()
                    return
            returned_events = await phase2_task
        except asyncio.CancelledError:
            phase2_task.cancel()
            raise

        # Fallback if _run_graph_phase_2 didn't invoke on_event (e.g. legacy 2-arg mock)
        if streamed_count == 0 and returned_events:
            for node_name, node_data in returned_events:
                if not await handle_phase2_node(node_name, node_data):
                    return

        # --- Phase 4: Finalize ---
        run["phase"] = RunPhase.FINALIZING
        update_run_status(DB_PATH, run_id, RunPhase.FINALIZING.value)
        await broadcast_event(
            {
                "type": "status",
                "phase": RunPhase.FINALIZING.value,
                "message": "Generating output artifacts...",
            }
        )

        result = await asyncio.to_thread(
            finalize_run,
            graph_app,
            config,
            run_id,
            run["directive"],
            OUTPUT_DIR,
            run.get("name"),
            None,
            run.get("study_tag"),
        )
        await asyncio.to_thread(prune_intermediate_checkpoints, DB_PATH, run_id)

        run["summary"] = result.get("summary")
        if result.get("summary"):
            update_run_summary(DB_PATH, run_id, result["summary"])
        if result.get("reference_run_id") or result.get("reference_run_ids"):
            update_run_reference_lineage(
                DB_PATH,
                run_id,
                result.get("reference_run_id"),
                result.get("reference_run_ids"),
            )
            run["reference_run_id"] = result.get("reference_run_id")
            run["reference_run_ids"] = list(result.get("reference_run_ids") or [])

        run["phase"] = RunPhase.COMPLETED
        update_run_status(DB_PATH, run_id, RunPhase.COMPLETED.value, is_approved=result.get("is_approved"))

        await broadcast_event(
            {
                "type": "completed",
                "thread_id": run_id,
                "summary": result.get("summary"),
                "is_approved": result.get("is_approved"),
                "data_path": run.get("container_data_path"),
                "directive": run.get("directive"),
                "timestamp": run.get("timestamp"),
                "artifacts": {
                    "report": "final_report.md" if result.get("report_path") else None,
                    "pipeline": "analysis_pipeline.py" if result.get("pipeline_path") else None,
                    "notebook": "analysis_notebook.ipynb" if result.get("notebook_path") else None,
                    "plots": result.get("plot_files", []),
                },
            }
        )

        logger.info("Run %s completed successfully.", run_id)

    except asyncio.CancelledError:
        logger.warning("Run %s background task was cancelled.", run_id)
        if entered_phase_3:
            ok_code_count, plot_count = await asyncio.to_thread(
                _persist_partial_run_artifacts, graph_app, run_id, cb
            )
        else:
            ok_code_count, plot_count = 0, 0
        fallback_summary = build_fallback_summary(
            directive=run["directive"],
            data_path=run["container_data_path"],
            is_approved=None,
            code_count=ok_code_count,
            plot_count=plot_count,
        )
        run["summary"] = fallback_summary
        update_run_summary(DB_PATH, run_id, fallback_summary)
        update_run_status(DB_PATH, run_id, RunPhase.FAILED.value, failure_reason="cancelled")
        if not run.get("cancelled"):
            try:
                await broadcast_event(
                    {
                        "type": "cancelled",
                        "thread_id": run_id,
                        "message": "Run execution cancelled.",
                        "summary": fallback_summary,
                        "timestamp": run.get("timestamp"),
                    }
                )
            except Exception:
                pass
    except Exception as e:
        logger.error("Run %s failed: %s", run_id, e, exc_info=True)
        run["error"] = str(e)
        ok_code_count, plot_count = await asyncio.to_thread(
            _persist_partial_run_artifacts, graph_app, run_id, cb
        )
        fallback_summary = build_fallback_summary(
            directive=run["directive"],
            data_path=run["container_data_path"],
            is_approved=None,
            code_count=ok_code_count,
            plot_count=plot_count,
        )
        run["summary"] = fallback_summary
        update_run_summary(DB_PATH, run_id, fallback_summary)
        update_run_status(
            DB_PATH,
            run_id,
            RunPhase.FAILED.value,
            failure_reason=f"error: {str(e)}",
        )
        try:
            await broadcast_event(
                {
                    "type": "error",
                    "message": str(e),
                    "summary": fallback_summary,
                    "timestamp": run.get("timestamp"),
                }
            )
        except Exception:
            pass
    finally:
        if entered_phase_3:
            try:
                await asyncio.to_thread(_cleanup_sandbox_kernel, bool(run.get("cancelled")), run_id)
            except Exception:
                pass
        if vm_lock_acquired and vm_lock is not None:
            try:
                vm_lock.release()
            except RuntimeError:
                pass
        try:
            await _close_run_websockets(run, code=1000)
        except Exception:
            pass
        _unregister_active_run(run_id)
        try:
            CURRENT_RUN_ID.reset(run_ctx_token)
        except ValueError:
            pass


@app.post("/api/runs", response_model=CreateRunResponse)
async def create_run(req: CreateRunRequest):
    """
    Create a new analysis run.

    Validates the data path, extracts metadata, and prepares the initial state.
    Starts the graph execution inside a managed background asyncio Task.
    Allows concurrent Phase 0–2 planning runs up to MAX_CONCURRENT_PLANNING_RUNS.
    """
    async with _active_run_lock:
        if len(_all_active_runs()) >= MAX_CONCURRENT_PLANNING_RUNS:
            raise HTTPException(
                status_code=409,
                detail=f"Maximum concurrent planning runs ({MAX_CONCURRENT_PLANNING_RUNS}) reached. "
                "Wait for an active run to finish or cancel one.",
            )

        # Load reference run memory if provided (supports 1..3 run IDs or run names)
        requested_refs: list[str] = []
        if isinstance(req.reference_run_id, str) and req.reference_run_id.strip():
            requested_refs.append(req.reference_run_id.strip())
        for raw_ref in req.reference_run_ids or []:
            if isinstance(raw_ref, str) and raw_ref.strip() and raw_ref.strip() not in requested_refs:
                requested_refs.append(raw_ref.strip())
        if len(requested_refs) > 3:
            raise HTTPException(
                status_code=400,
                detail="At most 3 reference runs can be attached to a single analysis run.",
            )

        loaded_refs: list[dict] = []
        resolved_ref_ids: list[str] = []
        for raw_ref in requested_refs:
            mem = _load_reference_memory(raw_ref)
            if mem is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Reference run '{raw_ref}' not found or has no run_memory.json.",
                )
            canonical_ref = (
                mem.get("thread_id")
                or mem.get("run_id")
                or resolve_run_id(DB_PATH, raw_ref)
                or raw_ref
            )
            canonical_ref_str = str(canonical_ref).strip()
            if req.reuse_mode == "followup_derivatives":
                mem = dict(mem)
                try:
                    ref_dir = _resolve_safe_run_dir(canonical_ref_str)
                    deriv_items = await asyncio.to_thread(_list_local_artifacts, ref_dir)
                except Exception:
                    deriv_items = []
                mem["derivative_files"] = [
                    f"/mnt/derivatives/{canonical_ref_str}/{it['path']}"
                    for it in deriv_items
                    if isinstance(it, dict) and it.get("path")
                ]
            if canonical_ref_str and canonical_ref_str not in resolved_ref_ids:
                resolved_ref_ids.append(canonical_ref_str)
                loaded_refs.append(mem)

        # Allow `followup_derivatives` to inherit primary reference's data_path if omitted
        effective_data_rel = (req.data_path or "").strip()
        if not effective_data_rel and req.reuse_mode == "followup_derivatives" and loaded_refs:
            parent_dp = str(loaded_refs[0].get("data_path") or "").strip()
            if parent_dp.startswith("/mnt/data/"):
                effective_data_rel = parent_dp[len("/mnt/data/") :]
            else:
                effective_data_rel = parent_dp
        if not effective_data_rel:
            raise HTTPException(status_code=400, detail="data_path is required.")

        # Security: resolve and ensure data_path stays strictly inside DATA_DIR
        data_path = _resolve_safe_data_path(effective_data_rel)

        if not os.path.exists(data_path):
            raise HTTPException(
                status_code=400,
                detail=f"Path does not exist: {effective_data_rel}",
            )

        # Container-side path mapping (for Docker sandbox)
        container_data_path = to_container_data_path(data_path, data_dir=_get_data_dir())

        # Fast check BIDS status instantly
        is_bids = _detect_is_bids(data_path)

        # Validate optional run name uniqueness
        clean_name = req.name.strip() if isinstance(req.name, str) and req.name.strip() else None
        if clean_name and resolve_run_id(DB_PATH, clean_name):
            raise HTTPException(
                status_code=409,
                detail=f"Run name '{clean_name}' is already in use.",
            )
        clean_study_tag = (
            req.study_tag.strip()
            if isinstance(req.study_tag, str) and req.study_tag.strip()
            else None
        )

        if len(loaded_refs) == 1:
            reference_run_memory: Any = loaded_refs[0]
        elif len(loaded_refs) > 1:
            reference_run_memory = loaded_refs
        else:
            reference_run_memory = None
        primary_ref_id = resolved_ref_ids[0] if resolved_ref_ids else None

        # Generate thread ID
        run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_uuid = str(uuid.uuid4())[:8]
        thread_id = f"run_{run_timestamp}_{run_uuid}"

        # Prepare initial graph state (without metadata initially)
        initial_state = {
            "user_directive": req.directive,
            "data_path": container_data_path,
            "raw_metadata": "",
            "reference_run": reference_run_memory,
            "reuse_mode": req.reuse_mode,
            "analysis_plan": "",
            "execution_logs": [],
            "generated_plots": [],
            "error_count": 0,
            "retry_count": 0,
            "critic_feedback": "",
            "is_approved": False,
            "plan_approved": False,
            "planner_feedback": "",
            "plan_kind": "plan_ready",
            "rag_history": [],
            "executed_code_blocks": [],
        }

        # Register the active run under INGEST phase
        run_iso_timestamp = datetime.now().isoformat()
        run_entry = {
            "run_id": thread_id,
            "name": clean_name,
            "timestamp": run_iso_timestamp,
            "directive": req.directive,
            "data_path": data_path,
            "container_data_path": container_data_path,
            "is_bids": is_bids,
            "reuse_mode": req.reuse_mode,
            "reference_run_id": primary_ref_id,
            "reference_run_ids": resolved_ref_ids,
            "is_template": False,
            "study_tag": clean_study_tag,
            "plan_kind": "plan_ready",
            "initial_state": initial_state,
            "phase": RunPhase.INGEST,
            "graph_app": None,
            "graph_config": None,
            # Background task coordination
            "task": None,
            "event_log": [],
            "event_lock": asyncio.Lock(),
            "event_seq": 0,
            "websockets": set(),
            "hitl_event": asyncio.Event(),
            "hitl_decision": None,
            "cancel_event": threading.Event(),
            "plan_rejected": False,
            "cancelled": False,
            "error": None,
        }
        _register_active_run(thread_id, run_entry)

        # Insert into SQLite database index and launch background task atomically
        try:
            insert_run(
                db_path=DB_PATH,
                run_id=thread_id,
                timestamp=run_iso_timestamp,
                directive=req.directive,
                status=RunPhase.INGEST.value,
                is_approved=None,
                data_path=container_data_path,
                name=clean_name,
                reference_run_id=primary_ref_id,
                reference_run_ids=resolved_ref_ids,
                is_template=False,
                study_tag=clean_study_tag,
            )

            # Spawn background task
            task = asyncio.create_task(run_execution_loop(thread_id))
            run_entry["task"] = task
        except Exception:
            _unregister_active_run(thread_id)
            raise

        logger.info("Created and started run %s in ingest phase for data path: %s", thread_id, req.data_path)

        return CreateRunResponse(
            run_id=thread_id,
            data_path=effective_data_rel,
            container_data_path=container_data_path,
            is_bids=is_bids,
            name=clean_name,
            study_tag=clean_study_tag,
            reuse_mode=req.reuse_mode,
            reference_run_id=primary_ref_id,
            reference_run_ids=resolved_ref_ids,
        )


@app.patch("/api/runs/{run_id}")
async def rename_run(run_id: str, req: UpdateRunRequest):
    """Assign/update a human-readable name and/or protocol-template flag for a run."""
    resolved_id = await asyncio.to_thread(resolve_run_id, DB_PATH, run_id) or run_id
    run_record = await asyncio.to_thread(get_run_by_id, DB_PATH, resolved_id)
    active_entry = _get_active_run(resolved_id)
    is_active = active_entry is not None
    if not run_record and not is_active:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    fields_set = req.model_fields_set
    if "name" not in fields_set and "is_template" not in fields_set and "study_tag" not in fields_set:
        raise HTTPException(status_code=400, detail="Provide 'name', 'is_template', and/or 'study_tag' to update.")

    final_name = (run_record or {}).get("name") if run_record else (active_entry.get("name") if active_entry else None)
    final_is_template = bool(
        (run_record or {}).get("is_template")
        if run_record
        else (active_entry.get("is_template") if active_entry else False)
    )
    final_study_tag = (run_record or {}).get("study_tag") if run_record else (active_entry.get("study_tag") if active_entry else None)
    mem_updates: dict[str, Any] = {}

    if "name" in fields_set:
        clean_name = req.name.strip() if isinstance(req.name, str) and req.name.strip() else None
        try:
            updated = await asyncio.to_thread(update_run_name, DB_PATH, resolved_id, clean_name)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        if not updated and not is_active:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        final_name = clean_name
        mem_updates["name"] = clean_name
        if active_entry is not None:
            active_entry["name"] = clean_name

    if "is_template" in fields_set and req.is_template is not None:
        template_flag = bool(req.is_template)
        updated_tpl = await asyncio.to_thread(update_run_template, DB_PATH, resolved_id, template_flag)
        if not updated_tpl and not is_active:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        final_is_template = template_flag
        mem_updates["is_template"] = template_flag
        if active_entry is not None:
            active_entry["is_template"] = template_flag

    if "study_tag" in fields_set:
        clean_tag = req.study_tag.strip() if isinstance(req.study_tag, str) and req.study_tag.strip() else None
        updated_tag = await asyncio.to_thread(update_run_study_tag, DB_PATH, resolved_id, clean_tag)
        if not updated_tag and not is_active:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        final_study_tag = clean_tag
        mem_updates["study_tag"] = clean_tag
        if active_entry is not None:
            active_entry["study_tag"] = clean_tag

    if mem_updates:
        await asyncio.to_thread(_update_run_memory_fields, resolved_id, mem_updates)
    return JSONResponse(
        content={
            "run_id": resolved_id,
            "name": final_name,
            "is_template": final_is_template,
            "study_tag": final_study_tag,
        }
    )


def _load_fallback_plots_from_memory(resolved_id: str, run_dir: str, memory: dict) -> list[str]:
    """Read confined Base64 plots referenced in `run_memory.json` when checkpoint plots are empty."""
    import base64

    plots: list[str] = []
    artifacts = memory.get("artifacts", {})
    plot_paths = artifacts.get("plots", [])
    real_run_dir = os.path.realpath(os.path.abspath(run_dir))
    real_output_dir = os.path.realpath(os.path.abspath(OUTPUT_DIR))
    for p in plot_paths:
        if not isinstance(p, str) or not p.strip() or os.path.isabs(p):
            logger.warning("Skipping disallowed fallback plot path in %s: %r", resolved_id, p)
            continue
        norm_p = p.replace("\\", "/")
        if norm_p.startswith("output/"):
            candidate = os.path.join(real_output_dir, norm_p[len("output/"):])
        else:
            candidate = os.path.join(real_run_dir, norm_p)
        full_p = os.path.realpath(os.path.abspath(candidate))
        try:
            in_run_dir = os.path.commonpath([real_run_dir, full_p]) == real_run_dir and full_p != real_run_dir
        except ValueError:
            in_run_dir = False
        if not in_run_dir:
            logger.warning("Blocked out-of-bounds fallback plot path in %s: %s", resolved_id, p)
            continue
        if os.path.isfile(full_p):
            try:
                with open(full_p, "rb") as f_img:
                    plots.append(base64.b64encode(f_img.read()).decode("utf-8"))
            except Exception:
                pass
    return plots


def _resolve_reference_run_name(ref_run_id: Optional[str]) -> Optional[str]:
    """Look up a human-readable run name for `ref_run_id`, if indexed."""
    if not ref_run_id:
        return None
    rec = get_run_by_id(DB_PATH, ref_run_id)
    if rec and rec.get("name"):
        return rec["name"]
    try:
        mem_path = os.path.join(_resolve_safe_run_dir(ref_run_id), "run_memory.json")
        if os.path.exists(mem_path):
            with open(mem_path, "r", encoding="utf-8") as f:
                mem = json.load(f)
            if isinstance(mem, dict) and isinstance(mem.get("name"), str) and mem["name"].strip():
                return mem["name"].strip()
    except Exception:
        pass
    return None


def _resolve_reference_run_names(ref_ids: list[str]) -> dict[str, str]:
    """Resolve `{run_id: display_name}` map for any referenced runs that have a name."""
    names: dict[str, str] = {}
    for rid in ref_ids:
        if rid and rid not in names:
            resolved = _resolve_reference_run_name(rid)
            if resolved:
                names[rid] = resolved
    return names


def _hydrate_non_active_run_state(resolved_id: str, run_dir: str) -> Optional[dict]:
    """Hydrate state payload for a completed or failed run synchronously (run in worker thread)."""
    run_record = get_run_by_id(DB_PATH, resolved_id)

    memory_path = os.path.join(run_dir, "run_memory.json")
    if os.path.exists(memory_path):
        with open(memory_path, "r", encoding="utf-8") as f:
            memory = json.load(f)

        state_values = {}
        try:
            graph_app = build_workflow(db_path=DB_PATH)
            config = {"configurable": {"thread_id": resolved_id}}
            state = graph_app.get_state(config)
            if state and state.values:
                state_values = {
                    k: v
                    for k, v in state.values.items()
                    if k not in ("reference_run",)
                }
        except Exception as e:
            logger.error("Failed to retrieve completed run state from DB for run %s: %s", resolved_id, e)

        if state_values and not state_values.get("generated_plots"):
            fallback_plots = _load_fallback_plots_from_memory(resolved_id, run_dir, memory)
            if fallback_plots:
                state_values["generated_plots"] = fallback_plots

        if not state_values:
            plots = _load_fallback_plots_from_memory(resolved_id, run_dir, memory)

            code_blocks = []
            pipeline_path = os.path.join(run_dir, "analysis_pipeline.py")
            if os.path.exists(pipeline_path):
                try:
                    with open(pipeline_path, "r", encoding="utf-8") as f_py:
                        code_blocks.append({
                            "code": f_py.read(),
                            "logs": "Pipeline compiled successfully.",
                            "error": False
                        })
                except Exception:
                    pass

            state_values = {
                "user_directive": memory.get("user_directive", ""),
                "data_path": memory.get("data_path", ""),
                "raw_metadata": json.dumps(memory.get("raw_metadata", {})),
                "analysis_plan": memory.get("analysis_plan", ""),
                "is_approved": memory.get("is_approved", False),
                "critic_feedback": memory.get("critic_feedback", ""),
                "generated_plots": plots,
                "executed_code_blocks": code_blocks,
            }

        run_name = (run_record or {}).get("name") or memory.get("name")
        run_summary = (run_record or {}).get("summary") or memory.get("summary")
        if not run_summary:
            code_count = len([b for b in state_values.get("executed_code_blocks", []) if not b.get("error")])
            plot_count = len(state_values.get("generated_plots", []))
            run_summary = build_fallback_summary(
                directive=memory.get("user_directive", ""),
                data_path=memory.get("data_path", ""),
                is_approved=memory.get("is_approved"),
                code_count=code_count,
                plot_count=plot_count,
                critic_feedback=memory.get("critic_feedback", ""),
            )

        ref_id = (run_record or {}).get("reference_run_id") or memory.get("reference_run_id")
        ref_ids = (run_record or {}).get("reference_run_ids") or memory.get("reference_run_ids") or ([ref_id] if ref_id else [])
        is_template = (
            bool(run_record.get("is_template"))
            if run_record is not None
            else bool(memory.get("is_template", False))
        )
        ref_names = _resolve_reference_run_names(ref_ids)

        return {
            "run_id": resolved_id,
            "name": run_name,
            "timestamp": (run_record or {}).get("timestamp") or memory.get("timestamp"),
            "summary": run_summary,
            "is_template": is_template,
            "study_tag": (run_record or {}).get("study_tag") or memory.get("study_tag"),
            "reference_run_id": ref_id,
            "reference_run_ids": ref_ids,
            "reference_run_name": ref_names.get(ref_id) if ref_id else None,
            "reference_run_names": ref_names,
            "reuse_mode": memory.get("reuse_mode") or state_values.get("reuse_mode") or "adapt_to_dataset",
            "phase": RunPhase.COMPLETED,
            "memory": memory,
            "state": state_values,
        }

    if run_record:
        state_values: dict[str, Any] = {}
        try:
            graph_app = build_workflow(db_path=DB_PATH)
            config = {"configurable": {"thread_id": resolved_id}}
            state = graph_app.get_state(config)
            if state and state.values:
                state_values = {
                    k: v
                    for k, v in state.values.items()
                    if k not in ("reference_run",)
                }
        except Exception as e:
            logger.debug("Failed to hydrate failed run checkpoint for %s: %s", resolved_id, e)

        state_values.setdefault("user_directive", run_record["directive"])
        state_values.setdefault("data_path", run_record["data_path"])
        if not state_values.get("generated_plots"):
            swept_plots = _sweep_local_run_plots(resolved_id, OUTPUT_DIR)
            if swept_plots:
                state_values["generated_plots"] = swept_plots

        if run_record.get("status") == RunPhase.AWAITING_HITL.value and state_values.get("analysis_plan"):
            hitl_ref_id = run_record.get("reference_run_id")
            hitl_ref_ids = run_record.get("reference_run_ids") or ([hitl_ref_id] if hitl_ref_id else [])
            hitl_ref_names = _resolve_reference_run_names(hitl_ref_ids)
            return {
                "run_id": resolved_id,
                "name": run_record.get("name"),
                "timestamp": run_record.get("timestamp"),
                "summary": run_record.get("summary"),
                "is_template": bool(run_record.get("is_template", False)),
                "reference_run_id": hitl_ref_id,
                "reference_run_ids": hitl_ref_ids,
                "reference_run_name": hitl_ref_names.get(hitl_ref_id) if hitl_ref_id else None,
                "reference_run_names": hitl_ref_names,
                "reuse_mode": state_values.get("reuse_mode") or "adapt_to_dataset",
                "plan_kind": state_values.get("plan_kind") or "plan_ready",
                "phase": RunPhase.AWAITING_HITL.value,
                "state": state_values,
                "interrupted": False,
                "plan_rejected": False,
                "cancelled": False,
                "failure_reason": None,
                "error": None,
            }

        failure_reason = run_record.get("failure_reason")
        plan_rejected = (
            failure_reason == "plan_rejected"
            or (
                failure_reason is None
                and run_record.get("is_approved") is False
                and bool(state_values.get("analysis_plan"))
                and not state_values.get("executed_code_blocks")
            )
        )
        cancelled = failure_reason == "cancelled"
        interrupted = (
            failure_reason == "interrupted"
            or (
                failure_reason is None
                and run_record.get("is_approved") is None
                and not plan_rejected
            )
        )
        error_msg = (
            failure_reason[len("error: "):]
            if isinstance(failure_reason, str) and failure_reason.startswith("error: ")
            else None
        )

        run_summary = run_record.get("summary") or build_fallback_summary(
            directive=run_record["directive"],
            data_path=run_record["data_path"],
            is_approved=run_record.get("is_approved"),
            code_count=len([b for b in state_values.get("executed_code_blocks", []) if not b.get("error")]),
            plot_count=len(state_values.get("generated_plots", [])),
            critic_feedback=state_values.get("critic_feedback", ""),
        )
        ref_id = run_record.get("reference_run_id")
        ref_ids = run_record.get("reference_run_ids") or ([ref_id] if ref_id else [])
        ref_names = _resolve_reference_run_names(ref_ids)
        return {
            "run_id": resolved_id,
            "name": run_record.get("name"),
            "timestamp": run_record.get("timestamp"),
            "summary": run_summary,
            "is_template": bool(run_record.get("is_template", False)),
            "reference_run_id": ref_id,
            "reference_run_ids": ref_ids,
            "reference_run_name": ref_names.get(ref_id) if ref_id else None,
            "reference_run_names": ref_names,
            "reuse_mode": state_values.get("reuse_mode") or "adapt_to_dataset",
            "phase": "failed",
            "state": state_values,
            "interrupted": interrupted,
            "plan_rejected": plan_rejected,
            "cancelled": cancelled,
            "failure_reason": failure_reason,
            "error": error_msg,
        }

    return None


@app.get("/api/runs/{run_id}/state")
async def get_run_state(run_id: str):
    """Get the current state of a run (for reconnection after page refresh)."""
    resolved_id = await asyncio.to_thread(resolve_run_id, DB_PATH, run_id) or run_id

    # Check active run first
    active_entry = _get_active_run(resolved_id)
    if active_entry is not None:
        ref_id = active_entry.get("reference_run_id")
        ref_ids = active_entry.get("reference_run_ids") or ([ref_id] if ref_id else [])
        ref_names = await asyncio.to_thread(_resolve_reference_run_names, ref_ids) if ref_ids else {}
        result = {
            "run_id": resolved_id,
            "name": active_entry.get("name"),
            "timestamp": active_entry.get("timestamp"),
            "summary": active_entry.get("summary"),
            "is_template": bool(active_entry.get("is_template", False)),
            "study_tag": active_entry.get("study_tag"),
            "reference_run_id": ref_id,
            "reference_run_ids": ref_ids,
            "reference_run_name": ref_names.get(ref_id) if ref_id else None,
            "reference_run_names": ref_names,
            "reuse_mode": active_entry.get("reuse_mode") or "adapt_to_dataset",
            "plan_kind": active_entry.get("plan_kind") or "plan_ready",
            "privacy_notice": active_entry.get("privacy_notice"),
            "phase": active_entry["phase"],
            "state": {
                "user_directive": active_entry.get("directive", ""),
                "data_path": active_entry.get("container_data_path", ""),
            },
        }
        if active_entry["graph_app"] and active_entry["graph_config"]:
            try:
                state = await asyncio.to_thread(
                    active_entry["graph_app"].get_state, active_entry["graph_config"]
                )
                if state and state.values:
                    result["state"] = {
                        k: v
                        for k, v in state.values.items()
                        if k not in ("reference_run",)  # Skip large fields
                    }
            except Exception:
                pass
        cb = active_entry.get("callback_handler")
        if cb is not None:
            if len(cb.streamed_code_blocks) > len(result["state"].get("executed_code_blocks") or []):
                result["state"]["executed_code_blocks"] = list(cb.streamed_code_blocks)
            active_plots = list(cb.iter_streamed_plots) if cb.iter_streamed_plots else list(cb.streamed_plots)
            if cb.iter_streamed_plots:
                result["state"]["generated_plots"] = active_plots
            elif len(active_plots) > len(result["state"].get("generated_plots") or []):
                result["state"]["generated_plots"] = active_plots
        return JSONResponse(content=result)

    run_dir = _resolve_safe_run_dir(resolved_id)
    payload = await asyncio.to_thread(_hydrate_non_active_run_state, resolved_id, run_dir)
    if payload is not None:
        return JSONResponse(content=payload)

    raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")


def _read_run_memory_preview_sync(resolved_id: str, run_dir: str) -> Optional[dict]:
    """Load sanitized run_memory preview metadata synchronously on a worker thread."""
    run_record = get_run_by_id(DB_PATH, resolved_id)
    memory_path = os.path.join(run_dir, "run_memory.json")
    memory: dict[str, Any] = {}
    if os.path.exists(memory_path):
        try:
            with open(memory_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    memory = loaded
        except Exception as e:
            logger.warning("Failed to read run_memory.json for %s: %s", resolved_id, e)

    if not memory and not run_record:
        return None

    ref_id = (run_record or {}).get("reference_run_id") or memory.get("reference_run_id")
    ref_ids = (run_record or {}).get("reference_run_ids") or memory.get("reference_run_ids") or ([ref_id] if ref_id else [])
    is_approved = (run_record or {}).get("is_approved")
    if is_approved is None:
        is_approved = memory.get("is_approved")
    directive_text = memory.get("user_directive") or (run_record or {}).get("directive")
    is_template = (
        bool(run_record.get("is_template"))
        if run_record is not None
        else bool(memory.get("is_template", False))
    )

    return {
        "run_id": resolved_id,
        "name": (run_record or {}).get("name") or memory.get("name"),
        "timestamp": (run_record or {}).get("timestamp") or memory.get("timestamp"),
        "data_path": memory.get("data_path") or (run_record or {}).get("data_path"),
        "status": (run_record or {}).get("status") or "completed",
        "is_approved": is_approved,
        "is_template": is_template,
        "study_tag": (run_record or {}).get("study_tag") or memory.get("study_tag"),
        "summary": (run_record or {}).get("summary") or memory.get("summary"),
        "directive": directive_text,
        "user_directive": directive_text,
        "reuse_mode": memory.get("reuse_mode") or "adapt_to_dataset",
        "reference_run_id": ref_id,
        "reference_run_ids": ref_ids,
        "methodology": memory.get("methodology"),
        "artifacts": memory.get("artifacts") or {},
    }


@app.get("/api/runs/{run_id}/memory")
async def get_run_memory(run_id: str):
    """Return compact methodology & artifact preview metadata for a run (accepts ID or name)."""
    resolved_id = await asyncio.to_thread(resolve_run_id, DB_PATH, run_id) or run_id
    run_dir = _resolve_safe_run_dir(resolved_id)
    payload = await asyncio.to_thread(_read_run_memory_preview_sync, resolved_id, run_dir)
    if payload is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' memory not found.")
    return JSONResponse(content=payload)


@app.post("/api/runs/{run_id}/summary")
async def regenerate_run_summary(run_id: str):
    """Generate or regenerate a short summary for a completed run."""
    resolved_id = resolve_run_id(DB_PATH, run_id) or run_id
    run_dir = _resolve_safe_run_dir(resolved_id)
    memory_path = os.path.join(run_dir, "run_memory.json")
    if not os.path.exists(memory_path):
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' memory not found.")

    with open(memory_path, "r", encoding="utf-8") as f:
        memory = json.load(f)

    artifacts = memory.get("artifacts", {})
    plot_count = len(artifacts.get("plots", []))
    raw_code_count = memory.get("code_block_count")
    if isinstance(raw_code_count, int):
        code_count = raw_code_count
    else:
        pipeline_path = os.path.join(run_dir, "analysis_pipeline.py")
        if os.path.exists(pipeline_path):
            try:
                with open(pipeline_path, "r", encoding="utf-8") as f_py:
                    code_count = sum(
                        1 for line in f_py if line.startswith("# --- ") and "Code Block" in line
                    )
            except Exception:
                code_count = 1 if artifacts.get("pipeline_script") else 0
        else:
            code_count = 1 if artifacts.get("pipeline_script") else 0

    summary = await asyncio.to_thread(
        generate_run_summary,
        memory.get("user_directive", ""),
        memory.get("data_path", ""),
        memory.get("analysis_plan", ""),
        memory.get("critic_feedback", ""),
        memory.get("is_approved"),
        code_count,
        plot_count,
    )
    update_run_summary(DB_PATH, resolved_id, summary)
    _update_run_memory_fields(resolved_id, {"summary": summary})
    return JSONResponse(content={"run_id": resolved_id, "summary": summary})


def _read_report_sync(resolved_id: str, run_dir: str) -> Optional[dict]:
    """Read and split final_report.md on a worker thread."""
    report_path = os.path.join(run_dir, "final_report.md")
    if not os.path.exists(report_path):
        return None
    with open(report_path, "r", encoding="utf-8") as f:
        content = f.read()
    run_record = get_run_by_id(DB_PATH, resolved_id)
    summary = run_record.get("summary") if run_record else None
    primary_report, audit_details = split_report_sections(content, summary=summary)
    return {
        "report": content,
        "primary_report": primary_report,
        "audit_details": audit_details,
    }


@app.get("/api/runs/{run_id}/report")
async def get_run_report(run_id: str):
    """Return the final_report.md content split into primary report and audit details."""
    resolved_id = await asyncio.to_thread(resolve_run_id, DB_PATH, run_id) or run_id
    run_dir = _resolve_safe_run_dir(resolved_id)
    payload = await asyncio.to_thread(_read_report_sync, resolved_id, run_dir)
    if payload is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return JSONResponse(content=payload)


ALLOWED_PLOT_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


@app.get("/api/runs/{run_id}/plots/{filename}")
async def get_run_plot(run_id: str, filename: str):
    """Serve a saved plot image file for a run."""
    # Security: prevent path traversal and restrict to image files
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    _, ext = os.path.splitext(filename.lower())
    media_type = ALLOWED_PLOT_MEDIA_TYPES.get(ext)
    if not media_type:
        raise HTTPException(
            status_code=400,
            detail="Only image plot files (.png, .jpg, .jpeg, .webp) can be served from this endpoint.",
        )
    resolved_id = resolve_run_id(DB_PATH, run_id) or run_id
    run_dir = _resolve_safe_run_dir(resolved_id)
    filepath = os.path.realpath(os.path.abspath(os.path.join(run_dir, filename)))
    if os.path.commonpath([run_dir, filepath]) != run_dir or filepath == run_dir:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Plot not found.")
    return FileResponse(filepath, media_type=media_type)


_PREVIEWABLE_ARTIFACT_EXTS = {".csv", ".tsv", ".txt", ".md", ".json", ".py", ".ipynb"}
_MAX_ARTIFACT_PREVIEW_BYTES = 65536
_MAX_ARTIFACT_PREVIEW_ROWS = 50


def _infer_artifact_content_type(filename: str) -> str:
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".ipynb":
        return "application/x-ipynb+json; charset=utf-8"
    if ext == ".md":
        return "text/markdown; charset=utf-8"
    if ext == ".csv":
        return "text/csv; charset=utf-8"
    if ext == ".tsv":
        return "text/tab-separated-values; charset=utf-8"
    if ext == ".py":
        return "text/x-python; charset=utf-8"
    if ext == ".json":
        return "application/json; charset=utf-8"
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _classify_artifact_category(filename: str) -> str:
    ext = os.path.splitext(filename.lower())[1]
    if ext in {".csv", ".tsv", ".parquet"}:
        return "table"
    if ext in {".py", ".ipynb"}:
        return "code"
    if ext in {".md", ".json", ".txt"}:
        return "report"
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".svg", ".pdf"}:
        return "plot"
    if ext in {".fif", ".set", ".fdt", ".edf", ".bdf", ".h5", ".hdf5", ".npz", ".npy", ".pkl"}:
        return "eeg_derivative"
    return "other"


def _resolve_safe_artifact_path(run_dir: str, rel_path: str) -> tuple[str, str]:
    """Validate and resolve a relative artifact path strictly inside `run_dir`."""
    if not isinstance(rel_path, str) or "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        raise HTTPException(status_code=400, detail="Invalid artifact path.")
    clean = rel_path.strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Invalid artifact path.")
    parts = clean.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise HTTPException(status_code=400, detail="Invalid artifact path.")
    norm_rel = posixpath.normpath(clean)
    real_run_dir = os.path.realpath(os.path.abspath(run_dir))
    candidate = os.path.join(real_run_dir, *norm_rel.split("/"))
    if os.path.islink(candidate):
        raise HTTPException(status_code=400, detail="Disallowed symlink artifact.")
    real_target = os.path.realpath(os.path.abspath(candidate))
    try:
        contained = os.path.commonpath([real_run_dir, real_target]) == real_run_dir and real_target != real_run_dir
    except ValueError:
        contained = False
    if not contained:
        raise HTTPException(status_code=400, detail="Invalid artifact path.")
    return norm_rel, real_target


def _list_local_artifacts(run_dir: str) -> list[dict[str, Any]]:
    """List non-hidden, non-symlink files inside `run_dir` with category metadata."""
    real_run_dir = os.path.realpath(os.path.abspath(run_dir))
    if not os.path.isdir(real_run_dir):
        return []
    items: list[dict[str, Any]] = []
    for root, dirs, files in os.walk(real_run_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not os.path.islink(os.path.join(root, d)))
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            fpath = os.path.join(root, fname)
            if os.path.islink(fpath) or not os.path.isfile(fpath):
                continue
            real_fpath = os.path.realpath(fpath)
            try:
                if os.path.commonpath([real_run_dir, real_fpath]) != real_run_dir:
                    continue
                stat = os.stat(real_fpath)
            except (OSError, ValueError):
                continue
            rel = os.path.relpath(fpath, real_run_dir).replace(os.sep, "/")
            items.append({
                "path": rel,
                "name": fname,
                "size_bytes": stat.st_size,
                "content_type": _infer_artifact_content_type(fname),
                "category": _classify_artifact_category(fname),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            })
    items.sort(key=lambda item: item["path"])
    return items


@app.get("/api/runs/{run_id}/artifacts")
async def list_run_artifacts(run_id: str):
    """List downloadable artifacts stored locally for a run."""
    resolved_id = await asyncio.to_thread(resolve_run_id, DB_PATH, run_id) or run_id
    run_dir = _resolve_safe_run_dir(resolved_id)
    artifacts = await asyncio.to_thread(_list_local_artifacts, run_dir)
    return JSONResponse(content={"run_id": resolved_id, "artifacts": artifacts})


@app.get("/api/runs/{run_id}/artifacts/{artifact_path:path}")
async def get_run_artifact(
    run_id: str,
    artifact_path: str,
    preview: bool = Query(default=False),
):
    """Serve an inline preview (`?preview=true`) or attachment download for a run artifact."""
    resolved_id = await asyncio.to_thread(resolve_run_id, DB_PATH, run_id) or run_id
    run_dir = _resolve_safe_run_dir(resolved_id)
    clean_rel, safe_path = _resolve_safe_artifact_path(run_dir, artifact_path)
    if not os.path.isfile(safe_path):
        raise HTTPException(status_code=404, detail=f"Artifact '{clean_rel}' not found.")

    ext = posixpath.splitext(clean_rel.lower())[1]
    basename = posixpath.basename(clean_rel)
    content_type = _infer_artifact_content_type(basename)

    if preview:
        if ext not in _PREVIEWABLE_ARTIFACT_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Inline preview is not supported for '{ext or 'binary'}' files.",
            )

        def _read_preview() -> tuple[bytes, int, bool]:
            total = os.path.getsize(safe_path)
            with open(safe_path, "rb") as f_in:
                data = f_in.read(_MAX_ARTIFACT_PREVIEW_BYTES)
            return data, total, total > _MAX_ARTIFACT_PREVIEW_BYTES

        data, total_size, truncated = await asyncio.to_thread(_read_preview)
        text = data.decode("utf-8", errors="replace")
        payload: dict[str, Any] = {
            "path": clean_rel,
            "name": basename,
            "content_type": content_type,
            "size_bytes": total_size,
            "truncated": truncated,
            "text": text,
        }
        if ext in {".csv", ".tsv"}:
            delimiter = "\t" if ext == ".tsv" else ","
            try:
                reader = csv.reader(io.StringIO(text), delimiter=delimiter)
                parsed_rows: list[list[str]] = []
                for idx, row in enumerate(reader):
                    if idx > _MAX_ARTIFACT_PREVIEW_ROWS:
                        break
                    parsed_rows.append(row)
                if parsed_rows:
                    payload["columns"] = parsed_rows[0]
                    payload["rows"] = parsed_rows[1:]
                else:
                    payload["columns"] = []
                    payload["rows"] = []
            except csv.Error:
                payload["columns"] = []
                payload["rows"] = []
        return JSONResponse(content=payload)

    return FileResponse(
        safe_path,
        media_type=content_type,
        filename=basename,
        content_disposition_type="attachment",
    )


def _accept_hitl_decision(run: dict, decision: Any, feedback: Any) -> tuple[bool, int, str]:
    """
    Validate and atomically accept an HITL decision so concurrent REST/WS
    submissions cannot overwrite an already-submitted decision.
    """
    if decision not in ("approve", "reject"):
        return False, 400, f"Invalid HITL decision: {decision!r}."
    if feedback is not None and not isinstance(feedback, str):
        return False, 400, "HITL feedback must be a string or null."
    hitl_ev = run.get("hitl_event")
    if run.get("phase") != RunPhase.AWAITING_HITL or (hitl_ev is not None and hitl_ev.is_set()):
        return False, 409, "Run is not currently awaiting user decision."

    clean_feedback = (feedback or "").strip()
    if (
        decision == "approve"
        and not clean_feedback
        and run.get("plan_kind") == "needs_clarification"
    ):
        return (
            False,
            409,
            "Planner requested clarification before generating a plan. Please answer the questions or submit revision feedback first.",
        )

    if decision == "reject":
        run["phase"] = RunPhase.FAILED
    elif clean_feedback:
        run["phase"] = RunPhase.PLANNING
    else:
        run["phase"] = RunPhase.EXECUTING

    run["hitl_decision"] = {
        "type": "hitl_response",
        "decision": decision,
        "feedback": clean_feedback,
    }
    if hitl_ev is not None:
        hitl_ev.set()
    return True, 200, "accepted"


def _resolve_rehydrated_data_paths(container_data_path: str) -> tuple[str, str]:
    """Map a persisted `/mnt/data/<rel>` path back to `(host_data_path, rel_subpath)`."""
    raw = (container_data_path or "").strip()
    if raw == "/mnt/data":
        rel = ""
    elif raw.startswith("/mnt/data/"):
        rel = raw[len("/mnt/data/") :].lstrip("/")
    else:
        rel = raw.lstrip("/")
    try:
        host_path = _resolve_safe_data_path(rel) if rel else os.path.realpath(_get_data_dir())
    except HTTPException:
        host_path = os.path.realpath(_get_data_dir())
    return host_path, rel.replace("\\", "/")


async def _rehydrate_hitl_run(resolved_id: str) -> Optional[dict]:
    """
    Rehydrate an `awaiting_hitl` run from `runs_index` + LangGraph checkpointer
    after backend restarts.

    Caller must hold `_active_run_lock`.
    """
    existing = _get_active_run(resolved_id)
    if existing is not None:
        return existing

    run_record = await asyncio.to_thread(get_run_by_id, DB_PATH, resolved_id)
    if not run_record or run_record.get("status") != RunPhase.AWAITING_HITL.value:
        return None

    try:
        graph_app = await asyncio.to_thread(build_workflow, db_path=DB_PATH)
        graph_config = {"configurable": {"thread_id": resolved_id}}
        snapshot = await asyncio.to_thread(graph_app.get_state, graph_config)
    except Exception as exc:
        logger.warning("Failed to rehydrate HITL checkpoint for %s: %s", resolved_id, exc)
        return None

    state_values = getattr(snapshot, "values", None) or {}
    plan_text = state_values.get("analysis_plan") or ""
    if not plan_text:
        logger.warning("Cannot rehydrate awaiting_hitl run %s without analysis_plan.", resolved_id)
        return None

    container_data_path = state_values.get("data_path") or run_record.get("data_path") or ""
    host_data_path, rel_data_subpath = _resolve_rehydrated_data_paths(container_data_path)
    ref_ids = list(run_record.get("reference_run_ids") or [])
    primary_ref_id = run_record.get("reference_run_id") or (ref_ids[0] if ref_ids else None)

    rehydrated = {
        "run_id": resolved_id,
        "name": run_record.get("name"),
        "timestamp": run_record.get("timestamp"),
        "directive": state_values.get("user_directive") or run_record.get("directive") or "",
        "data_path": host_data_path,
        "dataset_rel_path": rel_data_subpath,
        "container_data_path": container_data_path,
        "is_bids": False,
        "reference_run_id": primary_ref_id,
        "reference_run_ids": ref_ids,
        "reuse_mode": state_values.get("reuse_mode") or "adapt_to_dataset",
        "plan_kind": state_values.get("plan_kind") or "plan_ready",
        "is_template": bool(run_record.get("is_template", False)),
        "initial_state": dict(state_values),
        "phase": RunPhase.AWAITING_HITL,
        "graph_app": graph_app,
        "graph_config": graph_config,
        "task": None,
        "event_log": [
            {
                "type": "plan_ready",
                "plan": plan_text,
                "plan_kind": state_values.get("plan_kind") or "plan_ready",
                "seq": 1,
            },
            {
                "type": "hitl_required",
                "plan": plan_text,
                "plan_kind": state_values.get("plan_kind") or "plan_ready",
                "seq": 2,
            },
        ],
        "event_lock": asyncio.Lock(),
        "event_seq": 2,
        "websockets": set(),
        "hitl_event": asyncio.Event(),
        "hitl_decision": None,
        "cancel_event": threading.Event(),
        "plan_rejected": False,
        "cancelled": False,
        "error": None,
    }
    _register_active_run(resolved_id, rehydrated)
    try:
        rehydrated["task"] = asyncio.create_task(
            run_execution_loop(resolved_id, resume_from_hitl=True)
        )
    except Exception:
        _unregister_active_run(resolved_id)
        raise
    logger.info("Rehydrated awaiting_hitl run %s from checkpointer.", resolved_id)
    return rehydrated


@app.post("/api/runs/{run_id}/hitl")
async def submit_hitl_decision(run_id: str, req: HitlDecisionRequest):
    """Submit an HITL plan approval, revision feedback, or rejection over REST."""
    resolved_id = await asyncio.to_thread(resolve_run_id, DB_PATH, run_id) or run_id
    target_run = _get_active_run(resolved_id)
    if target_run is None:
        async with _active_run_lock:
            target_run = _get_active_run(resolved_id) or await _rehydrate_hitl_run(resolved_id)
    if target_run is None:
        raise HTTPException(status_code=404, detail="Run not found or not active.")
    ok, status_code, detail = _accept_hitl_decision(target_run, req.decision, req.feedback)
    if not ok:
        raise HTTPException(status_code=status_code, detail=detail)
    return JSONResponse(
        content={"status": "accepted", "run_id": resolved_id, "decision": req.decision}
    )


@app.post("/api/runs/{run_id}/cancel")
async def cancel_run(run_id: str):
    """Cancel the active run (releases the single-session lock and notifies observers)."""
    logger.info("Cancel requested for run: %s", run_id)
    cancelled_id = await _cancel_active_run(run_id, reason="Run cancelled by user.")
    if cancelled_id:
        return JSONResponse(content={"status": "cancelled", "run_id": cancelled_id})
    raise HTTPException(status_code=404, detail="Run not found or not active.")


@app.delete("/api/runs/{run_id}")
async def delete_run(
    run_id: str,
    x_admin_key: Optional[str] = Header(None, alias="X-Admin-Key"),
):
    """Permanently delete a past run (database entry, checkpoints, and output artifacts)."""
    resolved_id = resolve_run_id(DB_PATH, run_id) or run_id
    if _get_active_run(resolved_id) is not None:
        raise HTTPException(
            status_code=409,
            detail="Cannot delete an active run. Cancel it first.",
        )

    admin_key = os.environ.get("ADMIN_API_KEY", "").strip()
    if admin_key:
        if not x_admin_key or not hmac.compare_digest(x_admin_key, admin_key):
            raise HTTPException(status_code=403, detail="Admin key required to delete runs.")

    target_dir = _resolve_safe_run_dir(resolved_id)

    run_record = get_run_by_id(DB_PATH, resolved_id)
    dir_exists = os.path.isdir(target_dir)
    if not run_record and not dir_exists:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    if dir_exists:
        await asyncio.to_thread(shutil.rmtree, target_dir)
    await asyncio.to_thread(delete_run_db, DB_PATH, resolved_id)

    return JSONResponse(content={"status": "deleted", "run_id": resolved_id})


# ---------------------------------------------------------------------------
# WebSocket: Real-time graph execution stream
# ---------------------------------------------------------------------------


@app.websocket("/api/runs/{run_id}/stream")
async def stream_run(websocket: WebSocket, run_id: str, last_seq: int = Query(0, ge=0)):
    """
    WebSocket endpoint that attaches to the active background run and streams events.

    Protocol:
    - Server → Client: JSON events (status, plan_ready, hitl_required, code_block, plot, critic_verdict, completed, rejected, cancelled, error)
    - Client → Server: JSON commands (hitl_response, cancel)
    """
    await websocket.accept()

    resolved_id = resolve_run_id(DB_PATH, run_id) or run_id

    # Validate that this run exists and is active (or rehydrate awaiting_hitl)
    run = _get_active_run(resolved_id)
    if run is None:
        async with _active_run_lock:
            run = _get_active_run(resolved_id) or await _rehydrate_hitl_run(resolved_id)
    if run is None:
        await websocket.send_json(
            {
                "type": "error",
                "code": "run_not_active",
                "message": f"Run '{run_id}' is not active.",
            }
        )
        await websocket.close(code=1008)
        return

    lock = run.setdefault("event_lock", asyncio.Lock())
    websockets_set = run.setdefault("websockets", set())

    # Replay unseen events without holding event_lock across network I/O
    sent_seq = last_seq
    while True:
        async with lock:
            pending = [
                event
                for event in run.get("event_log", [])
                if (event.get("seq") or 0) > sent_seq
            ]
            if not pending:
                websockets_set.add(websocket)
                break
        for event in pending:
            await websocket.send_json(event)
            ev_seq = event.get("seq")
            if isinstance(ev_seq, int) and ev_seq > sent_seq:
                sent_seq = ev_seq

    try:
        while True:
            # If the run has finished and been unregistered, exit the listener loop
            if _get_active_run(resolved_id) is None:
                break

            data = await websocket.receive_text()
            try:
                command = json.loads(data)
            except json.JSONDecodeError:
                await websocket.send_json(
                    {"type": "error", "message": "Invalid JSON in command."}
                )
                continue

            cmd_type = command.get("type")
            if cmd_type == "hitl_response":
                ok, _, detail = _accept_hitl_decision(
                    run, command.get("decision"), command.get("feedback")
                )
                if not ok:
                    await websocket.send_json({"type": "error", "message": detail})
            elif cmd_type == "cancel":
                logger.info("Client requested run cancellation via WebSocket command.")
                await _cancel_active_run(resolved_id, reason="Run cancelled by client.")
                break
            else:
                await websocket.send_json(
                    {"type": "error", "message": f"Unknown command type: {cmd_type}"}
                )
    except (WebSocketDisconnect, RuntimeError):
        logger.info("WebSocket observer disconnected from run %s.", resolved_id)
    finally:
        # Deregister the connection
        websockets_set.discard(websocket)


# ---------------------------------------------------------------------------
# Graph execution helpers (run in thread via asyncio.to_thread)
# ---------------------------------------------------------------------------


def _run_graph_phase_1(graph_app, initial_state: dict | None, config: dict) -> None:
    """
    Run the graph from initial state until it hits the interrupt_before=["approval_gate"].
    This executes the planner node.
    """
    for event in graph_app.stream(initial_state, config=config):
        # The stream yields events for each node. We just consume them;
        # the state is persisted in the checkpointer.
        pass


def _run_graph_phase_2(
    graph_app,
    config: dict,
    on_event=None,
    cancel_event: threading.Event | None = None,
) -> list[tuple[str, dict]]:
    """
    Resume graph execution after HITL approval (stream(None, config)).
    Collects all node events (executor, critic) and optionally forwards each
    node output live to `on_event(node_name, node_data)`.
    """
    events = []
    for event in graph_app.stream(None, config=config):
        if cancel_event is not None and cancel_event.is_set():
            break
        for node_name, node_data in event.items():
            events.append((node_name, node_data))
            if on_event is not None:
                on_event(node_name, node_data)
    return events
