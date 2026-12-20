from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage
from src.graph.state import AgentState
from src.agents.planner import get_planner_agent
from src.agents.executor import get_executor_agent
from src.agents.critic import get_critic_agent
from src.tools.reference_run_reader import (
    format_reference_run_for_prompt,
    load_confined_reference_memory,
)
from src.utils.llm_output import (
    classify_planner_output,
    normalize_llm_text,
    parse_critic_verdict,
)
import base64
import json
import logging
import os
import sqlite3
import threading
from langgraph.checkpoint.sqlite import SqliteSaver

logger = logging.getLogger("eeg_agent.workflow")

_CHECKPOINTER_LOCK = threading.Lock()
_DEFAULT_CHECKPOINTER_CACHE: dict[str, tuple[sqlite3.Connection, SqliteSaver]] = {}


def get_default_checkpointer(db_path: str | None = None) -> SqliteSaver:
    """Return a cached, thread-safe SqliteSaver and connection for `db_path`."""
    if db_path is None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        logs_dir = os.path.join(project_root, "logs")
        os.makedirs(logs_dir, exist_ok=True)
        db_path = os.path.join(logs_dir, "checkpoints.sqlite")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)

    norm_path = os.path.abspath(db_path)
    with _CHECKPOINTER_LOCK:
        cached = _DEFAULT_CHECKPOINTER_CACHE.get(norm_path)
        if cached is not None:
            return cached[1]

        conn = sqlite3.connect(norm_path, check_same_thread=False)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
        except sqlite3.OperationalError:
            pass
        saver = SqliteSaver(conn)
        _DEFAULT_CHECKPOINTER_CACHE[norm_path] = (conn, saver)
        return saver


def close_default_checkpointer(db_path: str | None = None) -> None:
    """Close and evict cached SqliteSaver connection(s) safely under saver.lock."""
    def _safe_close(conn: sqlite3.Connection, saver: SqliteSaver) -> None:
        lock = getattr(saver, "lock", None)
        try:
            if lock is not None:
                with lock:
                    conn.close()
            else:
                conn.close()
        except Exception:
            pass

    with _CHECKPOINTER_LOCK:
        if db_path is not None:
            norm_path = os.path.abspath(db_path)
            entry = _DEFAULT_CHECKPOINTER_CACHE.pop(norm_path, None)
            if entry is not None:
                _safe_close(entry[0], entry[1])
            return

        for conn, saver in list(_DEFAULT_CHECKPOINTER_CACHE.values()):
            _safe_close(conn, saver)
        _DEFAULT_CHECKPOINTER_CACHE.clear()

def extract_tool_trace(messages):
    rag_history = []
    executed_code_blocks = []
    
    # Map to hold tool calls by their unique call ID for matching with execution outputs
    tool_calls = {}
    
    for msg in messages:
        if msg.type == "ai" and hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls[tc["id"]] = tc
        elif msg.type == "tool":
            call_id = getattr(msg, "tool_call_id", None)
            tool_call = tool_calls.get(call_id)
            tool_name = getattr(msg, "name", "") or (tool_call["name"] if tool_call else "")
            
            if tool_name == "scientific_rag":
                query = tool_call["args"].get("query", "") if tool_call else "Unknown query"
                paradigm = tool_call["args"].get("paradigm", "") if tool_call else ""
                target = tool_call["args"].get("target", "both") if tool_call else "both"
                rag_history.append({
                    "query": query,
                    "paradigm": paradigm,
                    "target": target,
                    "results": msg.content
                })
            elif tool_name == "stateful_jupyter_exec":
                code = tool_call["args"].get("code_string", "") if tool_call else ""
                try:
                    res = json.loads(msg.content)
                    logs = res.get("logs", "")
                    error = res.get("error", False)
                except Exception:
                    logs = msg.content
                    error = True

                artifact = getattr(msg, "artifact", None)
                if isinstance(artifact, dict) and isinstance(artifact.get("logs"), str):
                    logs = artifact["logs"]
                
                executed_code_blocks.append({
                    "code": code,
                    "logs": logs,
                    "error": error
                })
                
    return rag_history, executed_code_blocks

def normalize_content(content) -> str:
    """Normalize message content to a clean string, stripping reasoning blocks."""
    return normalize_llm_text(content)

def detect_repetition(text: str) -> bool:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return False
    
    # 1. Check for consecutive identical lines (e.g. 3 repeats)
    consecutive_repeats = 0
    for idx in range(len(lines) - 1):
        if lines[idx] == lines[idx + 1] and len(lines[idx]) > 20:
            consecutive_repeats += 1
            if consecutive_repeats >= 3:
                return True
        else:
            consecutive_repeats = 0
            
    # 2. Check for overall frequency of long lines (e.g. repeated 5+ times anywhere)
    from collections import Counter
    line_counts = Counter(lines)
    for line, count in line_counts.items():
        if len(line) > 30 and count >= 5:
            return True
            
    return False

def _should_probe_sandbox_on_plan() -> bool:
    """Return whether Planner should run a live sandbox probe before planning."""
    from src import config as app_config

    val = app_config.get_val("sandbox.probe_on_plan", "SANDBOX_PROBE_ON_PLAN")
    if isinstance(val, str):
        return val.strip().lower() not in {"0", "false", "no", "off"}
    return True if val is None else bool(val)


def _get_sandbox_runtime_info(cache_only: bool = False) -> dict | None:
    """Best-effort live or cached probe of sandbox environment outside unit tests."""
    from src import config as app_config

    if app_config.is_testing:
        return None
    try:
        from src.tools.jupyter_exec import (
            get_cached_sandbox_runtime_info,
            probe_sandbox_environment,
        )

        if cache_only:
            info = get_cached_sandbox_runtime_info()
        else:
            info = probe_sandbox_environment()
        if isinstance(info, dict) and "error" not in info:
            return info
    except Exception as e:
        logger.debug("Skipping sandbox runtime info lookup: %s", e)
    return None


_format_reference_run_for_prompt = format_reference_run_for_prompt


def _extract_discovered_reference_ids(messages) -> list[str]:
    """Collect unique valid `reference_thread_id` values read via `read_reference_run_file`."""
    discovered: list[str] = []
    seen: set[str] = set()
    tool_calls = {}
    for msg in messages or []:
        if getattr(msg, "type", None) == "ai" and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                if tc.get("id"):
                    tool_calls[tc["id"]] = tc
        elif getattr(msg, "type", None) == "tool":
            call_id = getattr(msg, "tool_call_id", None)
            tc = tool_calls.get(call_id)
            tool_name = getattr(msg, "name", "") or (tc.get("name", "") if tc else "")
            if tool_name != "read_reference_run_file":
                continue
            raw_content = getattr(msg, "content", None)
            if isinstance(raw_content, list):
                raw_content = "".join(
                    str(part.get("text", "")) if isinstance(part, dict) else str(part)
                    for part in raw_content
                )
            try:
                parsed = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
            except Exception:
                continue
            if not isinstance(parsed, dict) or parsed.get("error"):
                continue
            ref_id = parsed.get("reference_thread_id")
            if isinstance(ref_id, str) and ref_id.strip() and ref_id.strip() not in seen:
                seen.add(ref_id.strip())
                discovered.append(ref_id.strip())
    return discovered


def planner_node(state: AgentState, config=None):
    logger.info("Planner Node: Starting plan generation...")
    thread_id = config["configurable"].get("thread_id") if config else None
    runtime_info = _get_sandbox_runtime_info() if _should_probe_sandbox_on_plan() else None
    planner = (
        get_planner_agent(thread_id=thread_id, runtime_info=runtime_info)
        if runtime_info is not None
        else get_planner_agent(thread_id=thread_id)
    )
    
    prompt = ""
    reuse_mode = state.get("reuse_mode") or "adapt_to_dataset"
    ref_run = state.get("reference_run")
    if ref_run:
        prompt += (
            f"REFERENCE RUN MEMORY (use for consistency/parameters if compatible):\n"
            f"{_format_reference_run_for_prompt(ref_run)}\n"
            f"REUSE MODE: {reuse_mode}\n\n"
        )
    elif reuse_mode != "adapt_to_dataset":
        prompt += f"REUSE MODE: {reuse_mode}\n\n"

    raw_meta = (state.get("raw_metadata") or "").strip()
    if raw_meta and raw_meta != "{}":
        max_meta_chars = 12000
        if len(raw_meta) > max_meta_chars:
            raw_meta = raw_meta[:max_meta_chars] + "\n... [truncated]"
        prompt += (
            "PRE-EXTRACTED DATASET METADATA (already inspected before planning — avoid redundant "
            "initial inspection calls unless deeper exploration is needed):\n"
            f"{raw_meta}\n\n"
        )

    planner_feedback = state.get("planner_feedback")
    previous_plan = state.get("analysis_plan")
    
    if planner_feedback and previous_plan:
        logger.info("Planner Node: Incorporating user feedback for plan revision.")
        prompt += (
            f"User Directive: {state['user_directive']}\n"
            f"Data Path: {state['data_path']}\n\n"
            f"CURRENT ANALYSIS PLAN:\n{previous_plan}\n\n"
            f"USER FEEDBACK / REQUESTED REVISIONS:\n{planner_feedback}\n\n"
            f"Please revise the current Analysis Plan incorporating the user's feedback."
        )
    else:
        prompt += f"User Directive: {state['user_directive']}\nData Path: {state['data_path']}\n\nPlease generate the Analysis Plan."
    
    max_attempts = 3
    final_message = ""
    result = None
    last_valid = False
    last_finish_reason = ""
    last_plan_len = 0

    for attempt in range(1, max_attempts + 1):
        logger.info("Planner Node: Plan generation attempt %d/%d...", attempt, max_attempts)
        result = planner.invoke({"messages": [HumanMessage(content=prompt)]})
        
        if not result or "messages" not in result or not result["messages"]:
            logger.warning("Planner Node: Attempt %d returned empty messages.", attempt)
            continue
            
        last_msg = result["messages"][-1]
        final_message = last_msg.content
        plan_kind, plan_str = classify_planner_output(final_message)
        last_plan_len = len(plan_str.strip())
        min_plan_len = 60 if plan_kind == "needs_clarification" else 100

        # Check metadata for malformed finish reason
        metadata = getattr(last_msg, "response_metadata", {}) or {}
        finish_reason = metadata.get("finish_reason", "")
        last_finish_reason = finish_reason

        is_malformed = (
            finish_reason == "MALFORMED_FUNCTION_CALL" or
            plan_str.strip() == "}" or
            last_plan_len < min_plan_len or
            last_plan_len > 25000 or
            detect_repetition(plan_str)
        )
        
        if not is_malformed:
            logger.info(
                "Planner Node: Plan generation completed successfully on attempt %d (plan_kind=%s).",
                attempt, plan_kind,
            )
            last_valid = True
            break
        else:
            logger.warning(
                "Planner Node: Attempt %d produced malformed plan (finish_reason: %s, len: %d, kind: %s). Plan snippet: %s",
                attempt, finish_reason, len(plan_str), plan_kind, repr(plan_str[:50])
            )

    if not last_valid:
        logger.error(
            "Planner Node: Exhausted %d attempts without producing a valid analysis plan "
            "(last finish_reason=%r, length=%d).",
            max_attempts, last_finish_reason, last_plan_len,
        )
        raise RuntimeError(
            f"Planner failed to generate a valid analysis plan after {max_attempts} attempts "
            f"(last finish_reason={last_finish_reason!r}, length={last_plan_len})."
        )

    logger.info("Planner Node: Finalizing plan...")
    rag_history = []
    if result and "messages" in result:
        rag_history, _ = extract_tool_trace(result["messages"])

    final_plan_kind, final_plan_text = classify_planner_output(final_message)
    output_state = {
        "analysis_plan": final_plan_text,
        "plan_kind": final_plan_kind,
        "rag_history": rag_history,
        "planner_feedback": ""
    }
    if result and "messages" in result:
        current_ref_id = ref_run.get("thread_id") if isinstance(ref_run, dict) else None
        discovered_ids = [
            did
            for did in _extract_discovered_reference_ids(result["messages"])
            if did != thread_id
        ]
        if not ref_run:
            for discovered_id in discovered_ids:
                discovered_memory = load_confined_reference_memory(discovered_id)
                if discovered_memory:
                    logger.info("Planner Node: Promoted discovered reference run %s into AgentState.", discovered_id)
                    output_state["reference_run"] = discovered_memory
                    break
        elif planner_feedback:
            # Allow HITL revision to switch to a different reference run if explicitly read
            for discovered_id in reversed(discovered_ids):
                if discovered_id != current_ref_id:
                    discovered_memory = load_confined_reference_memory(discovered_id)
                    if discovered_memory:
                        logger.info(
                            "Planner Node: Updated reference run to %s during plan revision.",
                            discovered_id,
                        )
                        output_state["reference_run"] = discovered_memory
                        break

    return output_state


_ALLOWED_SWEPT_PLOT_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _sweep_local_run_plots(thread_id: str, output_base_dir: str | None = None, max_images: int = 8) -> list[str]:
    """Sweep confined `output/<thread_id>` image files as base64 fallback when inline capture is empty."""
    if not isinstance(thread_id, str) or not thread_id.strip() or any(c in thread_id for c in ("/", "\\", "\x00")):
        return []
    if output_base_dir is None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        output_base_dir = os.path.join(project_root, "output")
    real_out_root = os.path.realpath(os.path.abspath(output_base_dir))
    real_run_dir = os.path.realpath(os.path.abspath(os.path.join(real_out_root, thread_id.strip())))
    try:
        contained = os.path.commonpath([real_out_root, real_run_dir]) == real_out_root and real_run_dir != real_out_root
    except ValueError:
        contained = False
    if not contained or not os.path.isdir(real_run_dir):
        return []

    swept: list[str] = []
    for fname in sorted(os.listdir(real_run_dir)):
        if len(swept) >= max_images:
            break
        if os.path.splitext(fname.lower())[1] not in _ALLOWED_SWEPT_PLOT_EXTS:
            continue
        fpath = os.path.join(real_run_dir, fname)
        if os.path.islink(fpath) or not os.path.isfile(fpath):
            continue
        try:
            with open(fpath, "rb") as f:
                raw = f.read(20 * 1024 * 1024 + 1)
            if len(raw) <= 20 * 1024 * 1024:
                swept.append(base64.b64encode(raw).decode("ascii"))
        except OSError:
            continue
    return swept


def executor_node(state: AgentState, config=None):
    logger.info("Executor Node: Starting code generation and execution in Docker Sandbox...")
    thread_id = config["configurable"].get("thread_id") if config else None
    runtime_info = _get_sandbox_runtime_info()
    executor = (
        get_executor_agent(thread_id=thread_id, runtime_info=runtime_info)
        if runtime_info is not None
        else get_executor_agent(thread_id=thread_id)
    )
    
    prompt = ""
    reuse_mode = state.get("reuse_mode") or "adapt_to_dataset"
    ref_run = state.get("reference_run")
    if ref_run:
        prompt += (
            f"REFERENCE RUN MEMORY:\n{_format_reference_run_for_prompt(ref_run)}\n"
            f"REUSE MODE: {reuse_mode}\n\n"
        )
        
    prompt += f"Here is the Analysis Plan to execute:\n{state['analysis_plan']}\n\n"
    if state.get("critic_feedback"):
        logger.info("Executor Node: Incorporating Critic feedback from previous iteration.")
        prompt += f"CRITIC FEEDBACK FROM PREVIOUS RUN: {state['critic_feedback']}\nPlease adjust your code accordingly.\n"
        
    result = executor.invoke({"messages": [HumanMessage(content=prompt)]})
    
    # Extract tool traces and tag blocks with current execution iteration
    rag_history, executed_code_blocks = extract_tool_trace(result["messages"])
    iteration = state.get("retry_count", 0) + 1
    for block in executed_code_blocks:
        block["iteration"] = iteration
    
    logs = []
    images = []
    last_exec_error = None
    infra_errors = []
    non_infra_calls = 0

    for m in result["messages"]:
        if m.type == "tool":
            tool_name = getattr(m, "name", None)
            is_non_jupyter = isinstance(tool_name, str) and tool_name not in ("", "stateful_jupyter_exec")
            if is_non_jupyter:
                continue
            try:
                res = json.loads(m.content)
                if not isinstance(res, dict):
                    continue
                if res.get("infra_error"):
                    infra_errors.append(str(res.get("logs") or "Sandbox infrastructure error"))
                else:
                    non_infra_calls += 1
                artifact = getattr(m, "artifact", None)
                if isinstance(artifact, dict) and isinstance(artifact.get("logs"), str):
                    logs.append(artifact["logs"])
                elif "logs" in res:
                    logs.append(res["logs"])

                if isinstance(artifact, dict) and isinstance(artifact.get("images"), list):
                    images.extend(artifact["images"])
                elif "images" in res:
                    images.extend(res["images"])
                if isinstance(res.get("error"), bool):
                    last_exec_error = res["error"]
            except Exception:
                pass

    if infra_errors and non_infra_calls == 0:
        raise RuntimeError(f"Sandbox execution failed due to infrastructure error: {infra_errors[-1]}")

    if not images and thread_id:
        images = _sweep_local_run_plots(thread_id)

    error_occurred = bool(last_exec_error) if last_exec_error is not None else False

    logger.info(
        "Executor Node: Finished execution. Success=%s. Generated %d plots.",
        not error_occurred,
        len(images)
    )
    current_errors = state.get("error_count", 0)
    from src.utils.sandbox_env import get_static_sandbox_capabilities

    live_env = _get_sandbox_runtime_info(cache_only=True) or get_static_sandbox_capabilities()
    return {
        "execution_logs": logs,
        "generated_plots": images,
        "error_count": current_errors + 1 if error_occurred else current_errors,
        "rag_history": rag_history,
        "executed_code_blocks": executed_code_blocks,
        "runtime_env": live_env,
    }


def critic_node(state: AgentState, config=None):
    logger.info("Critic Node: Invoking QA / review agent...")
    thread_id = config["configurable"].get("thread_id") if config else None
    runtime_info = _get_sandbox_runtime_info(cache_only=True)
    critic = (
        get_critic_agent(thread_id=thread_id, runtime_info=runtime_info)
        if runtime_info is not None
        else get_critic_agent(thread_id=thread_id)
    )
    feedback = normalize_content(critic(state))
    
    is_approved = parse_critic_verdict(feedback)
    current_retries = state.get("retry_count", 0)
    next_retries = current_retries if is_approved else current_retries + 1
    logger.info("Critic Node: QA completed. Approved=%s, retry_count=%d.", is_approved, next_retries)
    return {
        "critic_feedback": feedback,
        "is_approved": is_approved,
        "retry_count": next_retries,
    }

def critic_router(state: AgentState):
    is_approved = state.get("is_approved", False)
    error_count = state.get("error_count", 0)
    retry_count = state.get("retry_count", 0)
    
    logger.info(
        "Critic Router: checking approvals. approved=%s, error_count=%d, retry_count=%d",
        is_approved, error_count, retry_count
    )
    if is_approved:
        logger.info("Critic Router: Approved. Ending workflow.")
        return END
    else:
        # Check recursion limit
        from src import config
        max_retries = int(config.get_val("executor.max_retries"))
        if retry_count >= max_retries or error_count >= max_retries:
            logger.warning("Critic Router: Max retry limit (%d) reached. Ending workflow with unresolved issues.", max_retries)
            return END
        logger.info("Critic Router: Rejected. Routing back to Executor Node.")
        return "executor"

def approval_gate_node(state: AgentState, config=None):
    logger.info("Approval Gate Node: Evaluating plan approval state...")
    return {}

def approval_router(state: AgentState):
    plan_approved = state.get("plan_approved")
    if plan_approved is None:
        plan_approved = state.get("is_approved", False)
    logger.info("Approval Router: checking plan approval. approved=%s", plan_approved)
    if plan_approved:
        return "executor"
    else:
        return "planner"

def build_workflow(checkpointer=None, db_path: str | None = None):
    logger.info("Building StateGraph workflow...")
    workflow = StateGraph(AgentState)
    
    workflow.add_node("planner", planner_node)
    workflow.add_node("approval_gate", approval_gate_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("critic", critic_node)
    
    workflow.set_entry_point("planner")
    
    # Transition to approval_gate, and interrupt before it to get user feedback
    workflow.add_edge("planner", "approval_gate")
    workflow.add_conditional_edges("approval_gate", approval_router, {
        "planner": "planner",
        "executor": "executor"
    })
    
    workflow.add_edge("executor", "critic")
    
    workflow.add_conditional_edges("critic", critic_router, {
        "executor": "executor",
        END: END
    })
    
    if checkpointer is None:
        checkpointer = get_default_checkpointer(db_path=db_path)
        
    return workflow.compile(interrupt_before=["approval_gate"], checkpointer=checkpointer)

