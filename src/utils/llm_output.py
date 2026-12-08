"""Shared helpers for normalizing reasoning/thinking LLM outputs and parsing verdicts."""

import re
from typing import Any

_THINKING_BLOCK_TYPES = {"thinking", "reasoning", "thought"}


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
