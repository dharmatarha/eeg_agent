import base64
import io
import pytest
from unittest.mock import patch, MagicMock
from src.agents.planner import get_planner_agent
from src.agents.executor import get_executor_agent
from src.agents.critic import get_critic_agent, _prepare_critic_image

@patch("src.agents.planner.create_agent")
@patch("src.agents.planner.get_llm")
def test_get_planner_agent(mock_get_llm, mock_create):
    mock_get_llm.return_value = MagicMock()
    mock_create.return_value = "FakeAgent"
    agent = get_planner_agent(thread_id="run_abc")
    assert agent == "FakeAgent"
    mock_get_llm.assert_called_once_with(agent_type="text", temperature=None, role="planner")
    prompt = mock_create.call_args.kwargs["system_prompt"]
    assert "mne-bids-pipeline" in prompt
    assert "nibabel" in prompt
    assert "pooch" in prompt
    assert "fetch_fsaverage" in prompt
    assert "24g" in prompt
    assert "300s" in prompt

@patch("src.agents.executor.create_agent")
@patch("src.agents.executor.get_llm")
def test_get_executor_agent(mock_get_llm, mock_create):
    mock_get_llm.return_value = MagicMock()
    mock_create.return_value = "FakeAgent"
    agent = get_executor_agent(thread_id="run_abc")
    assert agent == "FakeAgent"
    mock_get_llm.assert_called_once_with(agent_type="text", temperature=0.2, role="executor")
    prompt = mock_create.call_args.kwargs["system_prompt"]
    assert "mne-bids-pipeline" in prompt
    assert "nibabel" in prompt
    assert "pooch" in prompt
    assert "fetch_fsaverage" in prompt
    assert "24g" in prompt
    assert "300s" in prompt

@patch("src.agents.critic.get_llm")
def test_get_critic_agent(mock_get_llm):
    mock_llm = MagicMock()
    mock_get_llm.return_value = mock_llm
    agent_func = get_critic_agent(thread_id="run_abc")
    assert callable(agent_func)
    mock_get_llm.assert_called_once_with(agent_type="multimodal", temperature=0.1, role="critic")
    
    # Test critic execution with valid base64 + thinking tags stripped
    valid_b64 = base64.b64encode(b"fake-png-bytes").decode("ascii")
    mock_llm.invoke.return_value = MagicMock(content="<think>ok</think>\nAPPROVE")
    response = agent_func({"execution_logs": "success", "generated_plots": [valid_b64]})
    assert response == "APPROVE"
    mock_llm.invoke.assert_called_once()
    system_msg = mock_llm.invoke.call_args[0][0][0].content
    assert "mne-bids-pipeline" in system_msg
    assert "nibabel" in system_msg
    assert "24g" in system_msg
    assert "300s" in system_msg


def test_prepare_critic_image_prefix_invalid_and_downscale():
    valid_b64 = base64.b64encode(b"hello-world").decode("ascii")
    assert _prepare_critic_image(f"data:image/png;base64,{valid_b64}") == valid_b64
    assert _prepare_critic_image("not!valid!base64!") is None

    # Generate a real PNG and force downscaling via tiny max_bytes/max_dim
    from PIL import Image

    img = Image.new("RGB", (200, 100), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    orig_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    scaled_b64 = _prepare_critic_image(orig_b64, max_bytes=10, max_dim=50)
    assert scaled_b64 is not None
    with Image.open(io.BytesIO(base64.b64decode(scaled_b64))) as out_img:
        assert max(out_img.size) <= 50


@patch("src.agents.critic.get_llm")
def test_critic_caps_attached_images(mock_get_llm):
    from src import config

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="APPROVE")
    mock_get_llm.return_value = mock_llm

    valid_b64 = base64.b64encode(b"png").decode("ascii")
    with patch.dict(config.config["critic"], {"max_images": 2}):
        critic = get_critic_agent()
        critic({"execution_logs": "ok", "generated_plots": [valid_b64] * 5})

    human_content = mock_llm.invoke.call_args[0][0][1].content
    image_items = [c for c in human_content if c.get("type") == "image_url"]
    assert len(image_items) == 2
    assert "3 intermediate plot(s) were omitted" in human_content[0]["text"]
    assert "stratified plots" in human_content[0]["text"]


@patch("src.agents.critic.get_llm")
def test_critic_formats_code_block_iteration_and_error_status(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="APPROVE")
    mock_get_llm.return_value = mock_llm

    critic = get_critic_agent()
    critic({
        "execution_logs": "ok",
        "generated_plots": [],
        "executed_code_blocks": [
            {"code": "bad_call()", "iteration": 1, "error": True},
            {"code": "good_call()", "iteration": 2, "error": False},
        ],
    })

    human_text = mock_llm.invoke.call_args[0][0][1].content[0]["text"]
    assert "--- Iteration 1, Code Block 1 [FAILED] ---\nbad_call()" in human_text
    assert "--- Iteration 2, Code Block 2 [SUCCESS] ---\ngood_call()" in human_text


@patch("src.agents.critic.get_llm")
@patch("src.agents.executor.create_agent")
@patch("src.agents.executor.get_llm")
@patch("src.agents.planner.create_agent")
@patch("src.agents.planner.get_llm")
def test_agents_incorporate_live_runtime_info(
    mock_planner_llm,
    mock_planner_create,
    mock_exec_llm,
    mock_exec_create,
    mock_critic_llm,
):
    runtime_info = {"memory_limit": "16.0 GiB", "freesurfer_available": True}
    mock_planner_llm.return_value = MagicMock()
    mock_exec_llm.return_value = MagicMock()
    mock_critic = MagicMock()
    mock_critic.invoke.return_value = MagicMock(content="APPROVE")
    mock_critic_llm.return_value = mock_critic

    get_planner_agent(thread_id="run_rt", runtime_info=runtime_info)
    planner_prompt = mock_planner_create.call_args.kwargs["system_prompt"]
    assert "16.0 GiB" in planner_prompt
    assert "Full FreeSurfer (`recon-all`): present." in planner_prompt

    get_executor_agent(thread_id="run_rt", runtime_info=runtime_info)
    exec_prompt = mock_exec_create.call_args.kwargs["system_prompt"]
    assert "16.0 GiB" in exec_prompt
    assert "Full FreeSurfer (`recon-all`): present." in exec_prompt

    critic_fn = get_critic_agent(thread_id="run_rt", runtime_info=runtime_info)
    critic_fn({"execution_logs": "ok", "generated_plots": []})
    critic_sys = mock_critic.invoke.call_args[0][0][0].content
    assert "16.0 GiB" in critic_sys


@patch("src.agents.critic.get_llm")
def test_critic_includes_reference_run_memory(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="APPROVE")
    mock_get_llm.return_value = mock_llm

    critic = get_critic_agent()
    critic({
        "execution_logs": "ok",
        "generated_plots": [],
        "reference_run": {"thread_id": "ref_run_001", "user_directive": "Baseline ERP"},
    })

    human_text = mock_llm.invoke.call_args[0][0][1].content[0]["text"]
    assert "Reference Run Memory:" in human_text
    assert "ref_run_001" in human_text
    assert "Baseline ERP" in human_text


@patch("src.agents.critic.get_llm")
def test_critic_truncates_oversized_logs_and_code(mock_get_llm):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="APPROVE\nOK")
    mock_get_llm.return_value = mock_llm

    from src.agents.critic import get_critic_agent, MAX_CRITIC_CODE_CHARS, MAX_CRITIC_LOGS_CHARS

    critic = get_critic_agent()
    huge_code = "FIRST_CODE\n" + ("x = 1\n" * 10000) + "\nLAST_CODE"
    huge_logs = "FIRST_LOG\n" + ("L" * 40000) + "\nLAST_LOG"
    verdict = critic({
        "execution_logs": [huge_logs],
        "executed_code_blocks": [{"code": huge_code, "logs": "ok", "error": False}],
        "generated_plots": [],
    })
    assert verdict.startswith("APPROVE")
    human_msg = mock_llm.invoke.call_args.args[0][1]
    text = human_msg.content[0]["text"]
    assert "FIRST_CODE" in text and "LAST_CODE" in text
    assert "FIRST_LOG" in text and "LAST_LOG" in text
    assert "truncated" in text
    assert len(text) <= MAX_CRITIC_CODE_CHARS + MAX_CRITIC_LOGS_CHARS + 2000


@patch("src.agents.critic.get_llm")
@patch("src.agents.executor.create_agent")
@patch("src.agents.executor.get_llm")
@patch("src.agents.planner.create_agent")
@patch("src.agents.planner.get_llm")
def test_agents_include_discovery_and_reuse_adaptation_prompts(
    mock_planner_llm,
    mock_planner_create,
    mock_exec_llm,
    mock_exec_create,
    mock_critic_llm,
):
    from src.tools.reference_run_reader import search_past_runs

    mock_planner_llm.return_value = MagicMock()
    mock_exec_llm.return_value = MagicMock()
    mock_critic = MagicMock()
    mock_critic.invoke.return_value = MagicMock(content="APPROVE")
    mock_critic_llm.return_value = mock_critic

    get_planner_agent(thread_id="run_reuse_1")
    planner_tools = mock_planner_create.call_args.args[1]
    assert search_past_runs in planner_tools
    planner_prompt = mock_planner_create.call_args.kwargs["system_prompt"]
    assert "search_past_runs" in planner_prompt
    assert "Reference Methodology Reuse & Adaptation" in planner_prompt
    assert "strict_replicate" in planner_prompt

    get_executor_agent(thread_id="run_reuse_1")
    exec_prompt = mock_exec_create.call_args.kwargs["system_prompt"]
    assert "Reference Methodology Reuse & Adaptation" in exec_prompt
    assert "analysis_pipeline.py" in exec_prompt

    critic_fn = get_critic_agent(thread_id="run_reuse_1")
    critic_fn({
        "execution_logs": "ok",
        "generated_plots": [],
        "reuse_mode": "strict_replicate",
        "reference_run": {
            "thread_id": "ref_abc",
            "name": "alpha-ref",
            "methodology": {"spectral": {"method": "welch"}},
            "raw_metadata": {"huge_secret_channels": ["X" * 10000]},
        },
    })
    critic_sys = mock_critic.invoke.call_args[0][0][0].content
    critic_human = mock_critic.invoke.call_args[0][0][1].content[0]["text"]
    assert "Reference Methodology Reuse & Adaptation" in critic_sys
    assert "Reuse Mode: strict_replicate" in critic_human
    assert "alpha-ref" in critic_human
    assert "huge_secret_channels" not in critic_human


