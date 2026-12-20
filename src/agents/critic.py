import base64
import io
import logging
import re
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from src import config
from src.agents.llm_factory import get_llm
from src.tools.reference_run_reader import format_reference_run_for_prompt
from src.utils.eeg_linter import format_linter_findings_for_prompt, lint_eeg_pipeline
from src.utils.llm_output import normalize_llm_text
from src.utils.sandbox_env import get_allowed_library_summary, get_sandbox_limits

logger = logging.getLogger("eeg_agent.critic")

MAX_CRITIC_PLAN_CHARS = 16000
MAX_CRITIC_CODE_CHARS = 30000
MAX_CRITIC_LOGS_CHARS = 24000


def _select_stratified_plots(plots: list[str], max_images: int) -> list[tuple[int, str]]:
    """
    Select up to `max_images` plots stratified across the pipeline:
    first 2 diagnostic plots + evenly spaced middle plots + final summary plots.

    Returns 1-based `(original_index, plot_item)` tuples in chronological order.
    """
    total = len(plots)
    if total == 0:
        return []
    if max_images <= 0 or total <= max_images:
        return [(i + 1, p) for i, p in enumerate(plots)]

    selected_indices: set[int] = set()
    head_count = min(2, max_images)
    for i in range(head_count):
        selected_indices.add(i)

    remaining = max_images - len(selected_indices)
    tail_count = min(2, remaining)
    for i in range(total - tail_count, total):
        if i >= 0:
            selected_indices.add(i)

    remaining = max_images - len(selected_indices)
    if remaining > 0:
        mid_pool = [i for i in range(total) if i not in selected_indices]
        if mid_pool:
            if remaining >= len(mid_pool):
                selected_indices.update(mid_pool)
            else:
                step = (len(mid_pool) - 1) / max(1, remaining - 1) if remaining > 1 else 0
                for k in range(remaining):
                    pos = int(round(k * step)) if remaining > 1 else len(mid_pool) // 2
                    selected_indices.add(mid_pool[min(pos, len(mid_pool) - 1)])

    return [(idx + 1, plots[idx]) for idx in sorted(selected_indices)]


def _truncate_head_tail(text: str, max_chars: int, label: str) -> str:
    """Bound oversized Critic prompt fields while keeping opening context and trailing results/errors."""
    if not text or len(text) <= max_chars:
        return text
    head_chars = max_chars // 2
    tail_chars = max(0, max_chars - head_chars)
    omitted = len(text) - head_chars - tail_chars
    return (
        f"{text[:head_chars]}\n"
        f"... [truncated {omitted} chars of {label}] ...\n"
        f"{text[-tail_chars:]}"
    )


def _prepare_critic_image(
    img_b64: str,
    max_bytes: int = 1_500_000,
    max_dim: int = 1600,
) -> Optional[str]:
    """
    Validate and optionally downscale a base64 PNG plot for multimodal VLM review.
    Returns cleaned base64 string, or None if invalid.
    """
    if not isinstance(img_b64, str):
        return None
    cleaned = re.sub(r"^data:image/[^;]+;base64,", "", img_b64.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", "", cleaned)
    if not cleaned:
        return None

    try:
        raw_bytes = base64.b64decode(cleaned, validate=True)
    except Exception as e:
        logger.warning("Skipping invalid base64 plot payload in Critic: %s", e)
        return None

    if len(raw_bytes) > max_bytes:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw_bytes)) as im:
                if max(im.size) > max_dim:
                    im.thumbnail((max_dim, max_dim))
                buf = io.BytesIO()
                im.save(buf, format="PNG", optimize=True)
                cleaned = base64.b64encode(buf.getvalue()).decode("ascii")
                logger.info(
                    "Downscaled oversized Critic plot (%d -> %d bytes).",
                    len(raw_bytes),
                    len(buf.getvalue()),
                )
        except Exception as e:
            logger.warning("Could not downscale oversized plot (%d bytes): %s", len(raw_bytes), e)

    return cleaned


def get_critic_agent(thread_id=None, runtime_info=None):
    """
    Initialize and return the Critic agent function.
    
    The Critic is a Multimodal VLM that reviews execution logs and generated plots
    to either APPROVE the pipeline quality or REJECT it with feedback.
    """
    # The Critic needs to be a Multimodal VLM.
    llm = get_llm(agent_type="multimodal", temperature=0.1, role="critic")
    
    output_path = f"/output/{thread_id}" if thread_id else "/output"
    limits = get_sandbox_limits()
    live_mem = (runtime_info or {}).get("memory_limit")
    mem_str = (
        f"{limits['memory_limit']} configured (live cgroup: {live_mem})"
        if live_mem
        else limits["memory_limit"]
    )
    allowed_libs = get_allowed_library_summary()
    
    system_prompt = f"""You are the Critic (Quality Assurance & Reviewer) for an EEG analysis pipeline.
Your job is to review the user directive, proposed analysis plan, executed Python code, execution logs, and generated Base64 plots.

CRITICAL CHECKS:
1. **Adherence to Plan:** Verify that the executed code actually follows the proposed Analysis Plan and fulfills all steps of the User Goal.
2. **Memory Safety & Sandbox constraints:**
   - The code must respect the `{mem_str}` sandbox RAM limit and `{limits['timeout']}s` per-cell timeout: call `mne.set_config('MNE_MEMMAP_MIN_SIZE', '10M')` (or rely on env config) and use `preload=False` when loading raw data.
   - In multi-subject loops, the code must manage memory aggressively (using `gc.collect()`, `plt.close('all')`, and saving intermediate files to `{output_path}/`), keep figure DPI moderate (100-150), and avoid dumping large raw arrays to stdout.
3. **Library & Dependency Auditing:**
   - Ensure the code only uses Python standard library modules or supported pre-installed sandbox packages ({allowed_libs}).
4. **Signal-to-Noise Ratio (SNR) & Artifacts:**
   - Review execution logs and visual plots (e.g. ERPs, PSD, Topomaps, connectivity matrices) for poor signal quality.
   - Look for persistent ocular (eye-blinks), cardiac, or muscle artifacts, and bad channels that should have been removed or mitigated (e.g., using ICA or SSP). Compare your findings to the user's request and the planned analysis steps.
5. **Reference Consistency Check (optional):**
   - If a REFERENCE RUN MEMORY is provided, compare the executed code and parameters against the reference run's `methodology` and the plan's `Reference Methodology Reuse & Adaptation` table. Flag and reject unexplained methodological drift (such as altered filter bounds, reference schemes, frequency bands, or connectivity metrics when `Verbatim` parity was planned or `strict_replicate` is active), while verifying that any approved dataset adaptations are sound.
6. **Reproducibility & Automated Linter Review:**
   - Verify deterministic seeds (`random_state=42`) on stochastic steps and that preprocessing/epoching pipelines save `{output_path}/qc_summary.csv`.
   - Address every finding listed under `Automated EEG Static Linter Checks` (reject any `ERROR`-severity finding such as MVPA pipeline leakage).

VERDICT RULES:
- If any critical checks fail, or if artifacts/errors persist in the logs or plots, you MUST start your response with the word 'REJECT' followed by detailed, actionable feedback.
- If the pipeline succeeded, the code is memory-safe, and visual quality/SNR are high, you MUST start your response with the word 'APPROVE' followed by a manuscript-ready 'Methods and Results' section that details the exact preprocessing, analysis parameters, and outcomes based on the executed code."""

    def invoke_critic(state):
        # We assume state contains 'execution_logs' and 'generated_plots' (list of base64 images)
        logs = state.get('execution_logs', [])
        plots = state.get('generated_plots', [])
        
        # Handle log lists from state or strings from tests cleanly
        if isinstance(logs, list):
            logs_str = "\n".join(logs)
        else:
            logs_str = str(logs)
            
        # Retrieve extra state fields to make the Critic fully context-aware
        user_directive = state.get('user_directive', '')
        analysis_plan = state.get('analysis_plan', '')
        reference_run = state.get('reference_run')
        executed_code_blocks = state.get('executed_code_blocks', [])

        # Format the executed code block summaries
        code_str = ""
        if executed_code_blocks:
            code_blocks_formatted = []
            for idx, block in enumerate(executed_code_blocks):
                code = block.get("code", "")
                if code:
                    iteration = block.get("iteration")
                    status_label = "FAILED" if block.get("error", False) else "SUCCESS"
                    iter_prefix = f"Iteration {iteration}, " if iteration is not None else ""
                    code_blocks_formatted.append(
                        f"--- {iter_prefix}Code Block {idx + 1} [{status_label}] ---\n{code}"
                    )
            code_str = "\n\n".join(code_blocks_formatted)

        # Build a richer context string (bounded to prevent VLM context overflow)
        context_parts = []
        if user_directive:
            context_parts.append(f"User Goal / Directive:\n{user_directive}")
        if analysis_plan:
            bounded_plan = _truncate_head_tail(analysis_plan, MAX_CRITIC_PLAN_CHARS, "analysis plan")
            context_parts.append(f"Analysis Plan:\n{bounded_plan}")
        if reference_run:
            ref_str = format_reference_run_for_prompt(reference_run, max_chars=6000)
            reuse_mode = state.get("reuse_mode") or "adapt_to_dataset"
            context_parts.append(f"Reference Run Memory:\nReuse Mode: {reuse_mode}\n{ref_str}")
        if code_str:
            bounded_code = _truncate_head_tail(code_str, MAX_CRITIC_CODE_CHARS, "executed code")
            context_parts.append(f"Executed Code:\n{bounded_code}")
        bounded_logs = _truncate_head_tail(logs_str, MAX_CRITIC_LOGS_CHARS, "execution logs")
        context_parts.append(f"Execution Logs:\n{bounded_logs}")

        linter_findings = lint_eeg_pipeline(executed_code_blocks, logs)
        context_parts.append(
            f"## Automated EEG Static Linter Checks\n{format_linter_findings_for_prompt(linter_findings)}"
        )

        prompt_content = "\n\n".join(context_parts)
        prompt_content += "\n\nPlease review the above context alongside the attached plots and provide your assessment."

        max_images = int(config.get_val("critic.max_images") or 8)
        max_bytes = int(config.get_val("critic.max_image_bytes") or 1_500_000)
        max_dim = int(config.get_val("critic.max_image_dim") or 1600)

        total_plots = len(plots)
        sampled_plots = _select_stratified_plots(list(plots), max_images)
        if max_images > 0 and total_plots > max_images:
            omitted = total_plots - len(sampled_plots)
            shown_label = ", ".join(str(idx) for idx, _ in sampled_plots)
            prompt_content += (
                f"\n\nNote: {omitted} intermediate plot(s) were omitted to respect the "
                f"multimodal image cap ({max_images}); reviewing stratified plots [{shown_label}] of {total_plots}."
            )

        content = [{"type": "text", "text": prompt_content}]
        
        # Validate and attach base64 images with explicit stage labels
        for orig_idx, img_b64 in sampled_plots:
            prepared = _prepare_critic_image(img_b64, max_bytes=max_bytes, max_dim=max_dim)
            if prepared:
                content.append({
                    "type": "text",
                    "text": f"Plot {orig_idx} of {total_plots}:",
                })
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{prepared}"}
                })
            
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=content)
        ]
        
        try:
            response = llm.invoke(messages)
        except Exception as e:
            err_lower = str(e).lower()
            if any(tok in err_lower for tok in ("image", "vision", "multimodal", "unsupported")):
                raise RuntimeError(
                    f"Critic multimodal invocation failed ({e}). Ensure the configured "
                    "critic model (`agents.critic` or `CRITIC_LLM_PROVIDER` / `CRITIC_LLM_MODEL`) "
                    "supports vision/image_url inputs."
                ) from e
            raise
        return normalize_llm_text(response.content)

    return invoke_critic
