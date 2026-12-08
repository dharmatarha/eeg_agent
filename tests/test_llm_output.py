"""Tests for src.utils.llm_output — reasoning block stripping and Critic verdict parsing."""

from src.utils.llm_output import normalize_llm_text, parse_critic_verdict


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
