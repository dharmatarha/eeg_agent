"""
Static EEG domain linter for Critic QA (AST + execution log checks).

Flags common methodological pitfalls deterministically before/alongside VLM review:
  1. `epoch_before_filter`: Calling `.filter()` on an Epochs object instead of continuous raw data.
  2. `unseeded_stochastic`: Missing `random_state=` / `seed=` on stochastic calls (ICA, AutoReject, CV, permutation tests).
  3. `ica_low_highpass`: Fitting ICA after `< 1.0 Hz` high-pass (or `l_freq=None`) without a dedicated >= 1 Hz copy.
  4. `mvpa_pipeline_leakage`: Fitting `StandardScaler` / `PCA` outside `Pipeline` alongside cross-validation.
  5. `excessive_epoch_drop`: Dropping > 50% of epochs reported in MNE execution logs.
"""

from __future__ import annotations

import ast
import re
from typing import Any

_STOCHASTIC_CLASSES = {
    "ICA",
    "AutoReject",
    "KFold",
    "StratifiedKFold",
    "RepeatedStratifiedKFold",
    "RepeatedKFold",
    "ShuffleSplit",
    "StratifiedShuffleSplit",
    "permutation_cluster_test",
    "permutation_cluster_1samp_test",
    "spatio_temporal_cluster_test",
    "spatio_temporal_cluster_1samp_test",
}

_EPOCH_DROP_COUNT_RE = re.compile(
    r"dropped\s+(\d+)\s*(?:/|of|out\s+of)\s*(\d+)\s*epochs?",
    flags=re.IGNORECASE,
)
_EPOCH_DROP_PCT_RE = re.compile(
    r"(\d{1,3}(?:\.\d+)?)\s*%\s*(?:of\s+)?epochs?\s*dropped|dropped[^\n]{0,40}\((\d{1,3}(?:\.\d+)?)\s*%\)",
    flags=re.IGNORECASE,
)


def _get_call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _const_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_number(node.operand)
        return -inner if inner is not None else None
    return None


def _const_is_none(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def lint_eeg_pipeline(
    code_blocks: list[dict[str, Any]],
    execution_logs: list[str] | str | None = None,
) -> list[dict[str, Any]]:
    """
    Analyze executed Python code blocks and execution logs for EEG domain pitfalls.

    Returns a list of finding dicts: `{rule_id, severity, message, block_index}`.
    """
    findings: list[dict[str, Any]] = []
    epochs_vars: set[str] = set()
    saw_ica_fit = False
    raw_highpass_values: list[float | None] = []
    scaler_pca_fit_transform_blocks: list[int] = []
    saw_cv_in_pipeline = False
    saw_sklearn_pipeline = False

    for idx, block in enumerate(code_blocks or []):
        if block.get("error"):
            continue
        code = str(block.get("code") or "").strip()
        if not code:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue

        # Track Epochs variable assignments & Pipeline usage
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                cname = _get_call_name(node.value)
                if cname in {"Epochs", "EpochsArray", "make_fixed_length_epochs"}:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            epochs_vars.add(tgt.id)
                elif cname in {"Pipeline", "make_pipeline"}:
                    saw_sklearn_pipeline = True

        # Inspect all calls
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            cname = _get_call_name(node)

            # Rule 1: epoch_before_filter
            if cname == "filter" and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id in epochs_vars:
                    findings.append(
                        {
                            "rule_id": "epoch_before_filter",
                            "severity": "warning",
                            "message": (
                                f"`.filter()` called on Epochs variable `{node.func.value.id}`. "
                                "Filter continuous raw data BEFORE epoching to avoid edge artifacts."
                            ),
                            "block_index": idx + 1,
                        }
                    )
                else:
                    # Collect l_freq for Rule 3
                    l_freq_node = node.args[0] if node.args else None
                    for kw in node.keywords:
                        if kw.arg == "l_freq":
                            l_freq_node = kw.value
                            break
                    if l_freq_node is not None:
                        if _const_is_none(l_freq_node):
                            raw_highpass_values.append(None)
                        else:
                            num = _const_number(l_freq_node)
                            if num is not None:
                                raw_highpass_values.append(num)

            # Rule 2: unseeded_stochastic
            if cname in _STOCHASTIC_CLASSES:
                kw_names = {kw.arg for kw in node.keywords if kw.arg}
                has_seed = "random_state" in kw_names or "seed" in kw_names
                if not has_seed:
                    findings.append(
                        {
                            "rule_id": "unseeded_stochastic",
                            "severity": "warning",
                            "message": (
                                f"`{cname}(...)` called without an explicit `random_state` or `seed`. "
                                "Pass `random_state=42` for deterministic reproducibility."
                            ),
                            "block_index": idx + 1,
                        }
                    )

            # Rule 3 tracking: ICA fit
            if cname == "fit" and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and "ica" in node.func.value.id.lower():
                    saw_ica_fit = True
                elif isinstance(node.func.value, ast.Call) and _get_call_name(node.func.value) == "ICA":
                    saw_ica_fit = True

            # Rule 4 tracking: MVPA leakage
            if cname in {"cross_val_score", "cross_val_predict", "cross_validate", "StratifiedKFold", "KFold"}:
                saw_cv_in_pipeline = True
            if cname == "fit_transform" and isinstance(node.func, ast.Attribute):
                val = node.func.value
                if (isinstance(val, ast.Name) and any(k in val.id.lower() for k in ("scaler", "pca"))) or (
                    isinstance(val, ast.Call) and _get_call_name(val) in {"StandardScaler", "PCA", "RobustScaler"}
                ):
                    scaler_pca_fit_transform_blocks.append(idx + 1)

    # Rule 3 evaluation: ICA high-pass check
    if saw_ica_fit and raw_highpass_values:
        has_one_hz_or_higher = any(v is not None and v >= 1.0 for v in raw_highpass_values)
        has_low_or_none = any(v is None or v < 1.0 for v in raw_highpass_values)
        if has_low_or_none and not has_one_hz_or_higher:
            findings.append(
                {
                    "rule_id": "ica_low_highpass",
                    "severity": "warning",
                    "message": (
                        "ICA `.fit()` detected with only `< 1.0 Hz` (or `None`) high-pass filtering. "
                        "Consider fitting ICA on a copy high-pass filtered at >= 1.0 Hz to suppress slow drifts."
                    ),
                    "block_index": None,
                }
            )

    # Rule 4 evaluation: MVPA leakage
    if saw_cv_in_pipeline and scaler_pca_fit_transform_blocks and not saw_sklearn_pipeline:
        findings.append(
            {
                "rule_id": "mvpa_pipeline_leakage",
                "severity": "error",
                "message": (
                    "`StandardScaler`/`PCA` `.fit_transform()` detected alongside cross-validation "
                    "without `sklearn.pipeline.Pipeline` / `make_pipeline`. Wrap preprocessing inside CV folds to prevent data leakage."
                ),
                "block_index": scaler_pca_fit_transform_blocks[0],
            }
        )

    # Rule 5: excessive_epoch_drop from execution logs
    if isinstance(execution_logs, list):
        log_text = "\n".join(str(x) for x in execution_logs)
    else:
        log_text = str(execution_logs or "")

    flagged_drop = False
    for match in _EPOCH_DROP_COUNT_RE.finditer(log_text):
        dropped = int(match.group(1))
        total = int(match.group(2))
        if total > 0 and (dropped / total) > 0.50:
            pct = (dropped / total) * 100.0
            findings.append(
                {
                    "rule_id": "excessive_epoch_drop",
                    "severity": "warning",
                    "message": (
                        f"Excessive epoch loss detected: dropped {dropped}/{total} epochs ({pct:.1f}% > 50%). "
                        "Verify rejection thresholds, bad-channel interpolation, and ICA cleaning."
                    ),
                    "block_index": None,
                }
            )
            flagged_drop = True
            break

    if not flagged_drop:
        for match in _EPOCH_DROP_PCT_RE.finditer(log_text):
            raw_pct = match.group(1) or match.group(2)
            if raw_pct and float(raw_pct) > 50.0:
                findings.append(
                    {
                        "rule_id": "excessive_epoch_drop",
                        "severity": "warning",
                        "message": (
                            f"Excessive epoch loss detected: {float(raw_pct):.1f}% dropped (> 50%). "
                            "Verify rejection thresholds, bad-channel interpolation, and ICA cleaning."
                        ),
                        "block_index": None,
                    }
                )
                break

    return findings


def format_linter_findings_for_prompt(findings: list[dict[str, Any]]) -> str:
    """Format static linter findings into a concise Markdown section for the Critic prompt."""
    if not findings:
        return "Automated EEG Static Linter Checks: PASS (0 warnings/errors detected)."
    lines = [f"Automated EEG Static Linter Checks ({len(findings)} finding(s)):"]
    for item in findings:
        sev = str(item.get("severity") or "warning").upper()
        rule = str(item.get("rule_id") or "rule")
        blk = item.get("block_index")
        loc = f" [Block {blk}]" if blk else ""
        lines.append(f"- **[{sev}] `{rule}`**{loc}: {item.get('message', '')}")
    return "\n".join(lines)
