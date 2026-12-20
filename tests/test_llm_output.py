"""Tests for src.utils.llm_output — reasoning block stripping and Critic verdict parsing."""

from src.utils.llm_output import (
    classify_planner_output,
    normalize_llm_text,
    parse_critic_verdict,
)


def test_normalize_llm_text_strips_think_and_reasoning_tags():
    raw = "<think>Let me analyze this step by step.</think>\n\n**APPROVE**\nLooks great."
    assert normalize_llm_text(raw) == "**APPROVE**\nLooks great."

    raw_reasoning = "<reasoning>Internal trace</reasoning>\nFinal answer."
    assert normalize_llm_text(raw_reasoning) == "Final answer."

    raw_unclosed = "Plan text\n<think>unfinished thought truncated"
    assert normalize_llm_text(raw_unclosed) == "Plan text"


def test_normalize_llm_text_skips_thinking_blocks_in_list():
    blocks = [
        {"type": "thinking", "thinking": "secret chain of thought"},
        {"type": "reasoning", "text": "more reasoning"},
        {"type": "text", "text": "Actual response."},
    ]
    assert normalize_llm_text(blocks) == "Actual response."


def test_parse_critic_verdict_handles_markdown_and_false_positives():
    assert parse_critic_verdict("APPROVE: Pipeline looks solid.") is True
    assert parse_critic_verdict("**APPROVE**\n\nMethods and Results") is True
    assert parse_critic_verdict("## REJECT\nArtifacts remain.") is False
    assert parse_critic_verdict("REJECT: cannot APPROVE due to eye-blink artifacts.") is False
    assert parse_critic_verdict("<think>Should I APPROVE?</think>\nREJECT: OOM risk.") is False
    assert parse_critic_verdict("I APPROVE this.") is True
    assert parse_critic_verdict("") is False


def test_classify_planner_output_sentinels_and_fallback():
    kind, body = classify_planner_output(
        "[PLAN_STATUS: NEEDS_CLARIFICATION]\n1. Which event code is target?"
    )
    assert kind == "needs_clarification"
    assert body == "1. Which event code is target?"

    kind2, body2 = classify_planner_output(
        "**[PLAN_STATUS: READY]**\n## Analysis Plan\n1. Load data."
    )
    assert kind2 == "plan_ready"
    assert body2.startswith("## Analysis Plan")

    # Fallback heuristic when sentinel omitted
    kind3, _ = classify_planner_output(
        "Before I can build the pipeline, please clarify: which reference montage should I use? What are the target event codes?"
    )
    assert kind3 == "needs_clarification"

    kind4, _ = classify_planner_output(
        "## Analysis Plan\n1. Load raw EEG.\n2. Filter 0.1-30 Hz.\n3. Should we run ICA?"
    )
    assert kind4 == "plan_ready"
