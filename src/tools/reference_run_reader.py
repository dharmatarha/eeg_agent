import os
import json
import logging
from langchain_core.tools import tool
from src.web.db import resolve_run_id, search_runs

logger = logging.getLogger("eeg_agent.tools.reference_run_reader")

MAX_REFERENCE_FILE_CHARS = 24000
MAX_REFERENCE_READ_LIMIT = 64000
MAX_SEARCH_RUNS_LIMIT = 25
DEFAULT_SEARCH_RUNS_LIMIT = 10
MAX_SEARCH_SUMMARY_CHARS = 300


def _get_project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _get_db_path() -> str:
    return os.path.join(_get_project_root(), "logs", "checkpoints.sqlite")


def _get_output_dir() -> str:
    return os.path.join(_get_project_root(), "output")


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... [truncated]"


def format_reference_run_for_prompt(ref_run, max_chars: int = 8000) -> str:
    """
    Serialize `reference_run` in priority order while bounding prompt token growth.

    Prioritizes compact identification, summary, structured `methodology`, and `artifacts`,
    bounds prose (`analysis_plan`, `critic_feedback`), and omits bulky `raw_metadata`
    channel dumps unless `raw_metadata` is the only payload.
    """
    if isinstance(ref_run, dict):
        projected: dict = {}
        priority_keys = (
            "thread_id",
            "name",
            "is_approved",
            "data_path",
            "user_directive",
            "summary",
            "methodology",
            "artifacts",
        )
        for key in priority_keys:
            if key in ref_run and ref_run[key] is not None:
                projected[key] = ref_run[key]

        if "analysis_plan" in ref_run and ref_run["analysis_plan"] is not None:
            projected["analysis_plan"] = _truncate_text(str(ref_run["analysis_plan"]), 2500)
        if "critic_feedback" in ref_run and ref_run["critic_feedback"] is not None:
            projected["critic_feedback"] = _truncate_text(str(ref_run["critic_feedback"]), 1500)

        handled = set(priority_keys) | {"analysis_plan", "critic_feedback", "raw_metadata"}
        for key, val in ref_run.items():
            if key not in handled:
                projected[key] = val

        if not projected and "raw_metadata" in ref_run:
            projected["raw_metadata"] = ref_run["raw_metadata"]

        target_obj = projected
    else:
        target_obj = ref_run

    try:
        ref_str = json.dumps(target_obj, indent=2)
    except TypeError:
        ref_str = str(target_obj)

    if len(ref_str) > max_chars:
        return ref_str[:max_chars] + "\n... [truncated]"
    return ref_str


def load_confined_reference_memory(
    ref_run_id: str,
    output_base_dir: str | None = None,
    db_path: str | None = None,
) -> dict | None:
    """Resolve `ref_run_id` (ID or run name) and safely load its `run_memory.json`."""
    ident = (ref_run_id or "").strip()
    if not ident:
        return None

    active_db = db_path or _get_db_path()
    resolved_id = ident
    try:
        if os.path.exists(active_db):
            resolved_id = resolve_run_id(active_db, ident) or ident
    except Exception as e:
        logger.debug("Could not resolve reference run identifier '%s': %s", ident, e)

    output_dir = os.path.realpath(os.path.abspath(output_base_dir or _get_output_dir()))
    ref_dir = os.path.realpath(os.path.abspath(os.path.join(output_dir, resolved_id)))
    try:
        contained = os.path.commonpath([output_dir, ref_dir]) == output_dir and ref_dir != output_dir
    except ValueError:
        contained = False
    if not contained:
        logger.warning("Blocked out-of-bounds reference run load for %r", ref_run_id)
        return None

    memory_path = os.path.realpath(os.path.abspath(os.path.join(ref_dir, "run_memory.json")))
    try:
        file_contained = os.path.commonpath([ref_dir, memory_path]) == ref_dir
    except ValueError:
        file_contained = False
    if not file_contained or not os.path.exists(memory_path):
        return None

    try:
        with open(memory_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception as e:
        logger.warning("Failed to load reference memory for %s: %s", resolved_id, e)
        return None


def _bound_reference_content(filename: str, full_content: str, max_chars: int) -> tuple[str, bool, int]:
    """Clamp reference file content to prevent LLM context overflow, preferring primary report sections."""
    total_chars = len(full_content)
    try:
        limit = int(max_chars)
    except (TypeError, ValueError):
        limit = MAX_REFERENCE_FILE_CHARS
    if limit <= 0:
        limit = MAX_REFERENCE_FILE_CHARS
    limit = max(1, min(limit, MAX_REFERENCE_READ_LIMIT))

    if total_chars <= limit:
        return full_content, False, total_chars

    text = full_content
    if filename == "final_report.md":
        for marker in ("<!-- AUDIT_APPENDIX_START -->", "\n## Detailed Audit & Provenance"):
            if marker in text:
                primary = text.split(marker, 1)[0].strip()
                if primary:
                    text = primary
                    break

    if len(text) <= limit:
        return text, True, total_chars

    return (
        f"{text[:limit]}\n\n... [truncated; showing {limit} of {total_chars} total chars]",
        True,
        total_chars,
    )


@tool
def search_past_runs(
    query: str = "",
    status: str = "completed",
    approved_only: bool = False,
    limit: int = DEFAULT_SEARCH_RUNS_LIMIT,
) -> str:
    """
    Search indexed past EEG analysis runs by partial name, run ID, dataset path, directive, or summary.
    Use this when a user mentions a previous run or analysis without supplying its exact thread ID.

    Parameters:
      - query (str, optional): Space-separated keywords to match against run name, ID, directive, summary, or dataset path.
      - status (str, optional): Optional status filter (default 'completed'; pass '' for all statuses).
      - approved_only (bool, optional): If True, only return runs approved by the Critic QA reviewer.
      - limit (int, optional): Maximum runs to return (default 10, max 25).
    """
    try:
        capped_limit = int(limit)
    except (TypeError, ValueError):
        capped_limit = DEFAULT_SEARCH_RUNS_LIMIT
    if capped_limit <= 0:
        capped_limit = DEFAULT_SEARCH_RUNS_LIMIT
    capped_limit = min(capped_limit, MAX_SEARCH_RUNS_LIMIT)

    db_path = _get_db_path()
    if not os.path.exists(db_path):
        return json.dumps({
            "query": query,
            "total_matched": 0,
            "returned": 0,
            "runs": [],
        }, indent=2)

    q_clean = (query or "").strip() or None
    status_clean = (status or "").strip() or None
    matches = search_runs(
        db_path,
        q=q_clean,
        status=status_clean,
        approved_only=bool(approved_only),
    )

    items = []
    for row in matches[:capped_limit]:
        summary = (row.get("summary") or row.get("directive") or "").strip()
        if len(summary) > MAX_SEARCH_SUMMARY_CHARS:
            summary = summary[: MAX_SEARCH_SUMMARY_CHARS - 3] + "..."
        items.append({
            "run_id": row.get("run_id"),
            "name": row.get("name"),
            "timestamp": row.get("timestamp"),
            "data_path": row.get("data_path"),
            "status": row.get("status"),
            "is_approved": row.get("is_approved"),
            "summary": summary,
        })

    return json.dumps({
        "query": query,
        "total_matched": len(matches),
        "returned": len(items),
        "runs": items,
    }, indent=2)


@tool
def read_reference_run_file(
    filename: str,
    reference_thread_id: str,
    max_chars: int = MAX_REFERENCE_FILE_CHARS,
) -> str:
    """
    Read the contents of a text file from a previous reference run's output directory.
    Supported files are: 'run_memory.json', 'analysis_pipeline.py', and 'final_report.md'.
    
    Parameters:
      - filename (str): The name of the file to read (e.g., 'analysis_pipeline.py', 'final_report.md', or 'run_memory.json').
      - reference_thread_id (str): The unique thread ID (e.g., 'run_YYYYMMDD_HHMMSS_uuid') or custom run name of the reference run.
      - max_chars (int, optional): Maximum characters to return (default: 24000, max: 64000).
    """
    logger.info("Reading file %s from reference run %s", filename, reference_thread_id)
    if filename not in ["run_memory.json", "analysis_pipeline.py", "final_report.md"]:
        return json.dumps({"error": f"Unsupported file name: {filename}. Only 'run_memory.json', 'analysis_pipeline.py', and 'final_report.md' are supported."})
        
    db_path = _get_db_path()
    resolved_id = reference_thread_id
    try:
        if os.path.exists(db_path):
            resolved_id = resolve_run_id(db_path, reference_thread_id) or reference_thread_id
    except Exception as e:
        logger.debug("Could not resolve reference run identifier '%s': %s", reference_thread_id, e)

    output_dir = os.path.realpath(os.path.abspath(_get_output_dir()))
    file_path = os.path.realpath(os.path.abspath(os.path.join(output_dir, resolved_id, filename)))
    
    # Security check: ensure resolved path stays strictly inside the output directory
    try:
        contained = os.path.commonpath([output_dir, file_path]) == output_dir and file_path != output_dir
    except ValueError:
        contained = False
    if not contained:
        return json.dumps({"error": "Access denied: Path is outside the output directory."})
        
    if not os.path.exists(file_path):
        return json.dumps({"error": f"File not found: {filename} in reference run {reference_thread_id}"})
        
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            raw_content = f.read()
        content, truncated, total_chars = _bound_reference_content(filename, raw_content, max_chars)
        return json.dumps({
            "filename": filename,
            "reference_thread_id": resolved_id,
            "content": content,
            "truncated": truncated,
            "total_chars": total_chars,
        }, indent=2)
    except Exception as e:
        logger.error("Failed to read reference run file: %s", e)
        return json.dumps({"error": f"Error reading file: {str(e)}"})
