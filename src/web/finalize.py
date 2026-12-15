"""
Shared post-processing logic for completed EEG agent runs.

Extracts the finalization code from main.py into a reusable function
so both the CLI entry point and the web server can generate the same
output artifacts (final report, pipeline script, plots, run memory).
"""

import os
import re
import base64
import hashlib
import json
import logging
from datetime import datetime
from typing import Optional

from src import config as src_config
from src.utils.llm_output import normalize_llm_text

logger = logging.getLogger("eeg_agent.finalize")

AUDIT_APPENDIX_MARKER = "<!-- AUDIT_APPENDIX_START -->"
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*(?:\x07|\x1b\\)")
MAX_REPORT_LOG_CHARS = 20000


def _sanitize_docstring_text(text: str) -> str:
    """Escape backslashes and triple quotes so generated Python docstrings remain valid without warnings."""
    return str(text or "").replace("\\", "\\\\").replace('"""', '\\"\\"\\"')


def _format_fenced_block(content: str, lang: str = "") -> str:
    """Wrap `content` in a Markdown code fence longer than any backtick run inside `content`."""
    runs = re.findall(r"`+", content or "")
    fence_len = max([3, *(len(r) + 1 for r in runs)])
    fence = "`" * fence_len
    return f"{fence}{lang}\n{content}\n{fence}\n"


def _clean_report_logs(logs: str, max_chars: int = MAX_REPORT_LOG_CHARS) -> str:
    """Strip ANSI escape codes and bound verbose block logs written into final_report.md."""
    cleaned = _ANSI_ESCAPE_RE.sub("", logs or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    head_chars = max_chars // 2
    tail_chars = max(0, max_chars - head_chars)
    omitted = len(cleaned) - head_chars - tail_chars
    return (
        f"{cleaned[:head_chars]}\n"
        f"... [truncated {omitted} chars from report log] ...\n"
        f"{cleaned[-tail_chars:]}"
    )


def _clean_html_details(md: str) -> str:
    """Convert raw <details>/<summary> wrappers to clean Markdown subheadings."""
    cleaned = re.sub(
        r"<details>\s*<summary>(.*?)</summary>",
        r"#### \1",
        md,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = re.sub(r"</details>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def split_report_sections(
    report_md: str,
    summary: Optional[str] = None,
) -> tuple[str, str]:
    """
    Split a final_report.md into (primary_report, audit_details).

    Supports both the reader-first format (delimited by AUDIT_APPENDIX_MARKER or
    '## Detailed Audit & Provenance') and legacy reports where sections 1-4
    precede '## 5. Critic Feedback & Quality Assurance'.
    """
    if not report_md:
        return "", ""

    if AUDIT_APPENDIX_MARKER in report_md:
        primary, audit = report_md.split(AUDIT_APPENDIX_MARKER, 1)
        primary = re.sub(r"\n+---\s*$", "", primary.strip()).strip()
        return primary, _clean_html_details(audit)

    appendix_heading = "\n## Detailed Audit & Provenance"
    if appendix_heading in report_md:
        primary, audit_body = report_md.split(appendix_heading, 1)
        primary = re.sub(r"\n+---\s*$", "", primary.strip()).strip()
        audit = "## Detailed Audit & Provenance" + audit_body
        return primary, _clean_html_details(audit)

    legacy_critic_match = re.search(
        r"^## 5\. Critic Feedback.*$", report_md, flags=re.MULTILINE
    )
    if legacy_critic_match:
        before_critic = report_md[: legacy_critic_match.start()].strip()
        from_critic = report_md[legacy_critic_match.start() :].strip()

        title_match = re.match(r"^(# [^\n]+)\n*", before_critic)
        title_line = title_match.group(1).strip() if title_match else ""
        audit_body = (
            before_critic[title_match.end() :].strip() if title_match else before_critic
        )

        primary_parts = []
        if title_line:
            primary_parts.append(title_line)
        if summary and summary.strip():
            primary_parts.append(f"## Executive Summary\n{summary.strip()}")
        primary_parts.append(from_critic)
        primary = "\n\n".join(primary_parts).strip()

        audit = (
            f"## Detailed Audit & Provenance\n\n{_clean_html_details(audit_body)}"
            if audit_body
            else ""
        )
        return primary, audit

    return report_md.strip(), ""


def _normalize_summary_text(content) -> str:
    """Normalize LLM response content to a clean single-paragraph string."""
    return normalize_llm_text(content)


def build_fallback_summary(
    directive: str,
    data_path: str,
    is_approved: Optional[bool],
    code_count: int,
    plot_count: int,
    critic_feedback: str = "",
) -> str:
    """Build a concise deterministic summary when an LLM summary is unavailable."""
    dataset_label = os.path.basename((data_path or "").rstrip("/")) or (data_path or "unknown dataset")
    clean_directive = " ".join((directive or "").split())
    if len(clean_directive) > 160:
        clean_directive = clean_directive[:157] + "..."

    if is_approved is True:
        verdict_phrase = "approved by QA"
    elif is_approved is False:
        verdict_phrase = "not approved by QA"
    else:
        verdict_phrase = "incomplete/interrupted"

    parts = [f"Analysis on {dataset_label}"]
    if clean_directive:
        parts[0] += f" for directive: \"{clean_directive}\"."
    else:
        parts[0] += "."
    parts.append(
        f"Executed {code_count} successful code block(s) and generated {plot_count} plot(s); run status is {verdict_phrase}."
    )
    if critic_feedback and not is_approved:
        snippet = " ".join(critic_feedback.split())[:140]
        if snippet:
            parts.append(f"Latest note: {snippet}")
    return " ".join(parts)


def generate_run_summary(
    directive: str,
    data_path: str,
    analysis_plan: str,
    critic_feedback: str,
    is_approved: Optional[bool],
    code_count: int,
    plot_count: int,
    use_llm: bool = True,
) -> str:
    """Generate a short 2-4 sentence summary for a run, falling back deterministically."""
    if use_llm:
        try:
            from langchain_core.messages import HumanMessage
            from src.agents.llm_factory import get_llm

            llm = get_llm(agent_type="text", temperature=0.0, role="summarizer")
            prompt = (
                "Summarize this EEG analysis run in 2 to 4 concise, plain-text sentences "
                "(no markdown headings or bullet lists). Cover the dataset, methods/steps applied, "
                "and the key outcome or QA verdict.\n\n"
                f"Dataset: {data_path}\n"
                f"User Directive: {directive}\n"
                f"Approved by Critic: {is_approved}\n"
                f"Successful Code Blocks: {code_count}, Generated Plots: {plot_count}\n\n"
                f"Analysis Plan (excerpt):\n{(analysis_plan or '')[:2000]}\n\n"
                f"Critic Feedback (excerpt):\n{(critic_feedback or '')[:2000]}\n"
            )
            response = llm.invoke([HumanMessage(content=prompt)])
            summary = _normalize_summary_text(getattr(response, "content", response))
            if summary:
                return summary
        except Exception as e:
            logger.warning("LLM summary generation failed, using fallback summary: %s", e)

    return build_fallback_summary(
        directive=directive,
        data_path=data_path,
        is_approved=is_approved,
        code_count=code_count,
        plot_count=plot_count,
        critic_feedback=critic_feedback,
    )


def finalize_run(
    app,
    config: dict,
    thread_id: str,
    directive: str,
    output_base_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    use_llm_summary: Optional[bool] = None,
) -> dict:
    """
    Generate all output artifacts for a completed graph run.

    Args:
        app: The compiled LangGraph application (used to read final state).
        config: The LangGraph config dict (with thread_id in configurable).
        thread_id: The unique run identifier (e.g., "run_20260704_123456_abc12345").
        directive: The original user directive string.
        output_base_dir: Base directory for outputs. Defaults to <project_root>/output.

    Returns:
        A dict with:
        - output_dir: Absolute path to the run output directory.
        - report_path: Path to final_report.md.
        - pipeline_path: Path to analysis_pipeline.py (or None).
        - plot_files: List of saved plot filenames.
        - memory_path: Path to run_memory.json.
    """
    if output_base_dir is None:
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        output_base_dir = os.path.join(project_root, "output")

    output_dir = os.path.join(output_base_dir, thread_id)
    os.makedirs(output_dir, exist_ok=True)

    state_data = app.get_state(config).values

    # --- Save Base64 plots to disk ---
    generated_plots = state_data.get("generated_plots", [])
    plot_files = []
    seen_hashes: set[str] = set()
    for idx, img_b64 in enumerate(generated_plots):
        try:
            cleaned_b64 = re.sub(r"^data:image/[^;]+;base64,", "", str(img_b64).strip(), flags=re.IGNORECASE)
            img_data = base64.b64decode(cleaned_b64)
            filename = f"plot_{idx + 1}.png"
            filepath = os.path.join(output_dir, filename)
            with open(filepath, "wb") as f_img:
                f_img.write(img_data)
            plot_files.append(filename)
            seen_hashes.add(hashlib.sha256(img_data).hexdigest())
            logger.info("Saved generated plot: %s", filepath)
        except Exception as e:
            logger.error("Failed to save plot %d: %s", idx, e)

    # Sweep any image files written directly to output_dir (e.g. fig.savefig) not already captured
    allowed_plot_exts = {".png", ".jpg", ".jpeg", ".webp"}
    if os.path.isdir(output_dir):
        for fname in sorted(os.listdir(output_dir)):
            if fname in plot_files:
                continue
            ext = os.path.splitext(fname.lower())[1]
            if ext not in allowed_plot_exts:
                continue
            fpath = os.path.join(output_dir, fname)
            if os.path.islink(fpath) or not os.path.isfile(fpath):
                continue
            try:
                with open(fpath, "rb") as f_existing:
                    digest = hashlib.sha256(f_existing.read()).hexdigest()
                if digest not in seen_hashes:
                    seen_hashes.add(digest)
                    plot_files.append(fname)
                    logger.info("Included disk-saved plot artifact: %s", fpath)
            except OSError as e:
                logger.warning("Could not read disk plot %s: %s", fpath, e)

    # --- Compile successful code blocks into analysis_pipeline.py ---
    executed_code_blocks = state_data.get("executed_code_blocks", [])
    successful_code = []
    prev_code = None

    for idx, block in enumerate(executed_code_blocks):
        if not block.get("error", False):
            code = block.get("code", "").strip()
            if code and code != prev_code:
                prev_code = code
                iteration = block.get("iteration")
                header = (
                    f"# --- Iteration {iteration}, Code Block {idx + 1} ---"
                    if iteration
                    else f"# --- Code Block {idx + 1} ---"
                )
                successful_code.append(f"{header}\n{code}\n")

    pipeline_path = None
    if successful_code:
        pipeline_path = os.path.join(output_dir, "analysis_pipeline.py")
        with open(pipeline_path, "w", encoding="utf-8") as f_py:
            f_py.write("#!/usr/bin/env python\n")
            f_py.write('"""\nGenerated EEG Analysis Pipeline\n')
            f_py.write(f"Session Thread ID: {_sanitize_docstring_text(thread_id)}\n")
            f_py.write(f"User Directive: {_sanitize_docstring_text(directive)}\n")
            if state_data.get("retry_count", 0) > 0:
                f_py.write("Note: Earlier iterations' non-duplicate successful blocks are retained for stateful variable continuity.\n")
            f_py.write('"""\n\n')
            f_py.write("import mne\n")
            f_py.write("mne.set_config('MNE_MEMMAP_MIN_SIZE', '10M')\n\n")
            f_py.write("\n".join(successful_code))
        logger.info("Saved successful analysis pipeline script to %s", pipeline_path)

    clean_name = run_name.strip() if isinstance(run_name, str) and run_name.strip() else None
    should_use_llm = (not src_config.is_testing) if use_llm_summary is None else use_llm_summary
    summary = generate_run_summary(
        directive=directive,
        data_path=state_data.get("data_path", ""),
        analysis_plan=state_data.get("analysis_plan", ""),
        critic_feedback=state_data.get("critic_feedback", ""),
        is_approved=state_data.get("is_approved", False),
        code_count=len(successful_code),
        plot_count=len(plot_files),
        use_llm=should_use_llm,
    )

    # --- Generate final_report.md (primary results first, audit appendix second) ---
    report_path = os.path.join(output_dir, "final_report.md")
    report_title = clean_name if clean_name else f"Session `{thread_id}`"
    rag_history = state_data.get("rag_history", [])
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Final Analysis Report - {report_title}\n\n")
        if clean_name:
            f.write(f"**Session:** `{thread_id}`\n\n")

        f.write("## Executive Summary\n")
        f.write(summary)
        f.write("\n\n")

        f.write("## Methods, Results & Quality Assurance\n")
        f.write(state_data.get("critic_feedback", "No critic feedback registered."))

        if plot_files:
            f.write("\n\n## Visual Artifacts\n")
            for filename in plot_files:
                f.write(f"![{filename}]({filename})\n\n")

        f.write(f"\n---\n\n{AUDIT_APPENDIX_MARKER}\n\n")
        f.write("## Detailed Audit & Provenance\n\n")

        f.write("### 1. User Directive & Raw Metadata\n")
        f.write(f"**Directive:** {directive}\n\n")
        f.write("#### Extracted Metadata:\n")
        f.write(_format_fenced_block(state_data.get("raw_metadata", "{}"), "json"))
        f.write("\n")

        f.write("### 2. Analysis Plan Executed\n")
        f.write(state_data.get("analysis_plan", "No plan generated."))
        f.write("\n\n")

        if rag_history:
            f.write("### 3. RAG Retrieval Audit Log\n")
            f.write(
                "The following scientific findings and API references were "
                "retrieved during the session:\n\n"
            )
            for idx, item in enumerate(rag_history):
                f.write(f"#### Query {idx + 1}: `{item.get('query', '')}`\n")
                f.write(f"- **Paradigm**: {item.get('paradigm', 'N/A')}\n")
                f.write(f"- **Target Collection**: {item.get('target', 'both')}\n\n")
                f.write(
                    "<details>\n<summary>Click to view retrieved reference text"
                    "</summary>\n\n"
                )
                f.write(item.get("results", "No results returned."))
                f.write("\n\n</details>\n\n")

        if executed_code_blocks:
            f.write("### 4. Code Execution Trace\n")
            f.write(
                "Below is the sequence of Python scripts executed inside "
                "the Docker Sandbox:\n\n"
            )
            for idx, block in enumerate(executed_code_blocks):
                status_str = (
                    "❌ Failed" if block.get("error", False) else "✅ Success"
                )
                iteration = block.get("iteration")
                iter_suffix = f" [Iteration {iteration}]" if iteration else ""
                f.write(f"#### Block {idx + 1}{iter_suffix} ({status_str})\n")
                f.write(_format_fenced_block(block.get("code", ""), "python"))
                f.write("##### Output logs:\n")
                cleaned_logs = _clean_report_logs(block.get("logs", "")) or "No output."
                f.write(_format_fenced_block(cleaned_logs))
                f.write("\n")

    logger.info("Report saved to %s", report_path)

    # --- Save structured run memory ---
    memory_path = os.path.join(output_dir, "run_memory.json")
    try:
        try:
            raw_meta_parsed = json.loads(state_data.get("raw_metadata", "{}"))
        except Exception:
            raw_meta_parsed = state_data.get("raw_metadata", "")

        container_data_path = state_data.get("data_path", "")
        run_memory = {
            "thread_id": thread_id,
            "name": clean_name,
            "summary": summary,
            "timestamp": datetime.now().isoformat(),
            "user_directive": directive,
            "data_path": container_data_path,
            "raw_metadata": raw_meta_parsed,
            "analysis_plan": state_data.get("analysis_plan", ""),
            "is_approved": state_data.get("is_approved", False),
            "error_count": state_data.get("error_count", 0),
            "retry_count": state_data.get("retry_count", 0),
            "code_block_count": len(successful_code),
            "critic_feedback": state_data.get("critic_feedback", ""),
            "artifacts": {
                "pipeline_script": (
                    f"output/{thread_id}/analysis_pipeline.py"
                    if successful_code
                    else None
                ),
                "report": f"output/{thread_id}/final_report.md",
                "plots": [f"output/{thread_id}/{fn}" for fn in plot_files],
            },
        }
        with open(memory_path, "w", encoding="utf-8") as f_mem:
            json.dump(run_memory, f_mem, indent=2)
        logger.info("Saved run memory to %s", memory_path)
    except Exception as e:
        logger.error("Failed to save run memory: %s", e)

    return {
        "output_dir": output_dir,
        "report_path": report_path,
        "pipeline_path": pipeline_path,
        "plot_files": plot_files,
        "memory_path": memory_path,
        "name": clean_name,
        "summary": summary,
        "is_approved": state_data.get("is_approved", False),
    }
