"""Shared helpers for normalizing reasoning/thinking LLM outputs and parsing verdicts."""

import re
from typing import Any, Literal

_THINKING_BLOCK_TYPES = {"thinking", "reasoning", "thought"}

_PLAN_STATUS_SENTINEL_RE = re.compile(
    r"^\s*(?:[#*>\-_`\s]*)?\[\s*PLAN_STATUS\s*:\s*(NEEDS_CLARIFICATION|READY)\s*\](?:[*_`\s]*)?(?:\r?\n|$)",
    flags=re.IGNORECASE,
)

_PLAN_STRUCTURE_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,4}\s*(?:analysis\s+plan|step\s+\d|phase\s+\d|\d+\.)|step\s+\d+\s*[:\-.]|\d+\.\s+(?:load|read|filter|resample|preprocess|epoch|ica|compute|run|plot|save|aggregate|perform|apply|reject|segment))",
    flags=re.IGNORECASE,
)

_CLARIFICATION_CUE_RE = re.compile(
    r"\b(?:please\s+clarify|before\s+i\s+can|could\s+you\s+specify|can\s+you\s+specify|"
    r"which\s+event|what\s+are\s+the|please\s+confirm|please\s+provide|would\s+you\s+like|"
    r"clarifying\s+questions?|needs?\s+clarification|ambiguous|let\s+me\s+know)\b",
    flags=re.IGNORECASE,
)


def classify_planner_output(
    raw_text: Any,
) -> tuple[Literal["needs_clarification", "plan_ready"], str]:
    """
    Classify Planner output as `'needs_clarification'` or `'plan_ready'` and strip
    any leading `[PLAN_STATUS: ...]` sentinel line.
    """
    cleaned = normalize_llm_text(raw_text)
    if not cleaned:
        return "plan_ready", ""

    match = _PLAN_STATUS_SENTINEL_RE.match(cleaned)
    if match:
        status_token = match.group(1).upper()
        body = cleaned[match.end() :].strip()
        kind: Literal["needs_clarification", "plan_ready"] = (
            "needs_clarification" if status_token == "NEEDS_CLARIFICATION" else "plan_ready"
        )
        return kind, body

    has_plan_structure = bool(_PLAN_STRUCTURE_RE.search(cleaned))
    question_count = cleaned.count("?")
    has_cue = bool(_CLARIFICATION_CUE_RE.search(cleaned))
    if not has_plan_structure and ((question_count >= 1 and has_cue) or question_count >= 2):
        return "needs_clarification", cleaned
    return "plan_ready", cleaned


def normalize_llm_text(content: Any) -> str:
    """
    Normalize LLM message content to a clean string.

    - Unwraps list-of-blocks responses while skipping thinking/reasoning blocks.
    - Strips `<think>...</think>` and `<reasoning>...</reasoning>` tags (including
      unclosed trailing tags on truncated generations).
    """
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict):
                part_type = str(part.get("type", "")).lower()
                if part_type in _THINKING_BLOCK_TYPES:
                    continue
                if "text" in part:
                    text_parts.append(str(part["text"]))
        raw = "".join(text_parts)
    else:
        raw = str(content or "")

    # Remove closed thinking/reasoning blocks
    cleaned = re.sub(
        r"<(think|reasoning)>.*?</\1>",
        "",
        raw,
        flags=re.DOTALL | re.IGNORECASE,
    )
    # Remove any unclosed trailing thinking/reasoning block
    cleaned = re.sub(
        r"<(think|reasoning)>.*$",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return cleaned.strip()


def parse_critic_verdict(feedback: Any) -> bool:
    """
    Determine whether Critic feedback approves the run.

    Strips reasoning blocks and leading Markdown formatting, checks the leading
    verdict keyword (`APPROVE` vs `REJECT`) first, and only falls back to body
    matching if neither leads.
    """
    clean = normalize_llm_text(feedback)
    if not clean:
        return False

    lead_match = re.match(
        r"^\s*(?:[#*>\-_`\s]*)?(APPROVE|REJECT)\b",
        clean,
        flags=re.IGNORECASE,
    )
    if lead_match:
        return lead_match.group(1).upper() == "APPROVE"

    upper = clean.upper()
    if "REJECT" in upper and "APPROVE" not in upper:
        return False
    return "APPROVE" in upper
