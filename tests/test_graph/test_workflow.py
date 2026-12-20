import json
import pytest
from unittest.mock import patch, MagicMock
from src.graph.workflow import planner_node, executor_node, critic_node, critic_router
from langgraph.graph import END

@patch("src.graph.workflow.get_planner_agent")
def test_planner_node(mock_get_planner):
    mock_agent = MagicMock()
    mock_get_planner.return_value = mock_agent
    
    mock_message = MagicMock()
    mock_message.content = "Mocked Plan that is long enough to pass validation because it needs to be at least 100 characters to be considered a valid analysis plan by the check."
    mock_agent.invoke.return_value = {"messages": [mock_message]}
    
    state = {"user_directive": "Clean data", "data_path": "/data/test.fif"}
    result = planner_node(state)
    
    assert result == {
        "analysis_plan": mock_message.content,
        "plan_kind": "plan_ready",
        "rag_history": [],
        "planner_feedback": "",
    }
    mock_get_planner.assert_called_with(thread_id=None)
    
    # Test with config containing thread_id
    config = {"configurable": {"thread_id": "test_run_123"}}
    planner_node(state, config=config)
    mock_get_planner.assert_called_with(thread_id="test_run_123")
    
    # Test with reference run
    state_with_ref = {
        "user_directive": "Clean data",
        "data_path": "/data/test.fif",
        "reference_run": {"thread_id": "ref_run_456", "user_directive": "old directive"}
    }
    planner_node(state_with_ref)
    last_call_args = mock_agent.invoke.call_args[0][0]
    assert "REFERENCE RUN MEMORY" in last_call_args["messages"][0].content
    assert "ref_run_456" in last_call_args["messages"][0].content

@patch("src.graph.workflow.get_planner_agent")
def test_planner_node_retry_on_malformed(mock_get_planner):
    mock_agent = MagicMock()
    mock_get_planner.return_value = mock_agent
    
    # First message: response_metadata says MALFORMED_FUNCTION_CALL
    msg1 = MagicMock()
    msg1.content = "}"
    msg1.response_metadata = {"finish_reason": "MALFORMED_FUNCTION_CALL"}
    
    # Second message: too short
    msg2 = MagicMock()
    msg2.content = "short plan"
    msg2.response_metadata = {}
    
    # Third message: valid
    msg3 = MagicMock()
    msg3.content = "This is a valid plan that is long enough to pass the length constraint of 100 characters successfully."
    msg3.response_metadata = {}
    
    mock_agent.invoke.side_effect = [
        {"messages": [msg1]},
        {"messages": [msg2]},
        {"messages": [msg3]},
    ]
    
    state = {"user_directive": "Clean data", "data_path": "/data/test.fif"}
    result = planner_node(state)
    
    assert mock_agent.invoke.call_count == 3
    assert result == {
        "analysis_plan": msg3.content,
        "plan_kind": "plan_ready",
        "rag_history": [],
        "planner_feedback": "",
    }

@patch("src.graph.workflow.get_planner_agent")
def test_planner_node_retry_exhausted(mock_get_planner):
    mock_agent = MagicMock()
    mock_get_planner.return_value = mock_agent
    
    msg = MagicMock()
    msg.content = "}"
    msg.response_metadata = {"finish_reason": "MALFORMED_FUNCTION_CALL"}
    
    mock_agent.invoke.return_value = {"messages": [msg]}
    
    state = {"user_directive": "Clean data", "data_path": "/data/test.fif"}
    with pytest.raises(RuntimeError, match="failed to generate a valid analysis plan"):
        planner_node(state)
    
    assert mock_agent.invoke.call_count == 3


@patch("src.graph.workflow.get_planner_agent")
def test_planner_node_injects_raw_metadata(mock_get_planner):
    mock_agent = MagicMock()
    mock_get_planner.return_value = mock_agent

    valid_msg = MagicMock()
    valid_msg.content = (
        "Valid analysis plan with comprehensive EEG preprocessing steps clearly exceeding one hundred "
        "characters so plan validation passes cleanly."
    )
    valid_msg.response_metadata = {}
    mock_agent.invoke.return_value = {"messages": [valid_msg]}

    # Non-empty metadata should appear in prompt
    planner_node({
        "user_directive": "Run ERP",
        "data_path": "/mnt/data/sample.fif",
        "raw_metadata": '{"n_channels": 64, "sfreq": 500.0}',
    })
    prompt_with_meta = mock_agent.invoke.call_args[0][0]["messages"][0].content
    assert "PRE-EXTRACTED DATASET METADATA" in prompt_with_meta
    assert '"sfreq": 500.0' in prompt_with_meta

    # Empty "{}" metadata should be omitted
    planner_node({
        "user_directive": "Run ERP",
        "data_path": "/mnt/data/sample.fif",
        "raw_metadata": "{}",
    })
    prompt_without_meta = mock_agent.invoke.call_args[0][0]["messages"][0].content
    assert "PRE-EXTRACTED DATASET METADATA" not in prompt_without_meta


@patch("src.graph.workflow.get_executor_agent")
def test_executor_node_tags_code_blocks_with_iteration(mock_get_executor):
    from langchain_core.messages import AIMessage, ToolMessage

    ai_msg = MagicMock(spec=AIMessage)
    ai_msg.type = "ai"
    ai_msg.tool_calls = [{
        "id": "call_iter",
        "name": "stateful_jupyter_exec",
        "args": {"code_string": "print('retry')"},
    }]
    tool_msg = MagicMock(spec=ToolMessage)
    tool_msg.type = "tool"
    tool_msg.name = "stateful_jupyter_exec"
    tool_msg.tool_call_id = "call_iter"
    tool_msg.content = '{"logs": "retry\\n", "images": [], "error": false}'

    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {"messages": [ai_msg, tool_msg]}
    mock_get_executor.return_value = mock_agent

    result = executor_node({"analysis_plan": "Do it", "retry_count": 2})
    assert len(result["executed_code_blocks"]) == 1
    assert result["executed_code_blocks"][0]["iteration"] == 3


def test_build_workflow_reuses_cached_checkpointer_and_closes(tmp_path):
    from src.graph.workflow import build_workflow, close_default_checkpointer, _DEFAULT_CHECKPOINTER_CACHE

    db_path = str(tmp_path / "cached_cp.sqlite")
    try:
        app1 = build_workflow(db_path=db_path)
        app2 = build_workflow(db_path=db_path)
        assert app1.checkpointer is app2.checkpointer
        assert db_path in _DEFAULT_CHECKPOINTER_CACHE
    finally:
        close_default_checkpointer(db_path)
    assert db_path not in _DEFAULT_CHECKPOINTER_CACHE

@patch("src.graph.workflow.get_executor_agent")
def test_executor_node(mock_get_executor):
    mock_agent = MagicMock()
    mock_get_executor.return_value = mock_agent
    
    mock_tool_message = MagicMock()
    mock_tool_message.type = "tool"
    mock_tool_message.content = '{"logs": "Executed print()", "images": ["base64"], "error": false}'
    
    mock_agent.invoke.return_value = {"messages": [mock_tool_message]}
    
    state = {"analysis_plan": "Do something"}
    result = executor_node(state)
    
    assert result["execution_logs"] == ["Executed print()"]
    assert result["generated_plots"] == ["base64"]
    assert result["error_count"] == 0
    assert result["rag_history"] == []
    assert result["executed_code_blocks"] == []
    mock_get_executor.assert_called_with(thread_id=None)
    
    # Test with config containing thread_id
    config = {"configurable": {"thread_id": "test_run_123"}}
    executor_node(state, config=config)
    mock_get_executor.assert_called_with(thread_id="test_run_123")
    
    # Test with reference run
    state_with_ref = {
        "analysis_plan": "Do something",
        "reference_run": {"thread_id": "ref_run_456", "user_directive": "old directive"}
    }
    executor_node(state_with_ref)
    last_call_args = mock_agent.invoke.call_args[0][0]
    assert "REFERENCE RUN MEMORY" in last_call_args["messages"][0].content
    assert "ref_run_456" in last_call_args["messages"][0].content

@patch("src.graph.workflow.get_executor_agent")
def test_executor_node_accumulates_errors(mock_get_executor):
    mock_agent = MagicMock()
    mock_get_executor.return_value = mock_agent
    
    mock_tool_message = MagicMock()
    mock_tool_message.type = "tool"
    mock_tool_message.content = '{"logs": "Error backtrace", "images": [], "error": true}'
    
    mock_agent.invoke.return_value = {"messages": [mock_tool_message]}
    
    state = {"analysis_plan": "Do something", "error_count": 2}
    result = executor_node(state)
    
    assert result["error_count"] == 3

@patch("src.graph.workflow.get_critic_agent")
def test_critic_node_approve(mock_get_critic):
    mock_agent = MagicMock()
    mock_agent.return_value = "I APPROVE this."
    mock_get_critic.return_value = mock_agent
    
    state = {"execution_logs": [], "generated_plots": [], "retry_count": 2}
    result = critic_node(state)
    
    assert result["is_approved"] is True
    assert result["critic_feedback"] == "I APPROVE this."
    assert result["retry_count"] == 2
    mock_get_critic.assert_called_with(thread_id=None)
    
    # Test with config containing thread_id
    config = {"configurable": {"thread_id": "test_run_123"}}
    critic_node(state, config=config)
    mock_get_critic.assert_called_with(thread_id="test_run_123")

@patch("src.graph.workflow.get_critic_agent")
def test_critic_node_reject(mock_get_critic):
    mock_agent = MagicMock()
    mock_agent.return_value = "I REJECT this."
    mock_get_critic.return_value = mock_agent
    
    state = {"execution_logs": [], "generated_plots": []}
    result = critic_node(state)
    
    assert result["is_approved"] is False
    assert result["retry_count"] == 1

def test_critic_router():
    assert critic_router({"is_approved": True}) == END
    assert critic_router({"is_approved": False, "error_count": 5}) == END
    assert critic_router({"is_approved": False, "error_count": 0, "retry_count": 5}) == END
    assert critic_router({"is_approved": False, "error_count": 0, "retry_count": 4}) == "executor"
    assert critic_router({"is_approved": False, "error_count": 0}) == "executor"

@patch("src.config.get_val")
@patch("src.graph.workflow.get_critic_agent")
@patch("src.graph.workflow.get_executor_agent")
@patch("src.graph.workflow.get_planner_agent")
def test_compiled_graph_terminates_on_repeated_non_crashing_rejections(
    mock_get_planner, mock_get_executor, mock_get_critic, mock_get_val
):
    from langgraph.checkpoint.memory import MemorySaver
    from src.graph.workflow import build_workflow

    mock_get_val.side_effect = lambda key, *args, **kwargs: 2 if key == "executor.max_retries" else 0

    planner_msg = MagicMock()
    planner_msg.content = "Valid plan that exceeds one hundred characters so that planner validation succeeds cleanly without retries."
    planner_msg.response_metadata = {}
    planner_agent = MagicMock()
    planner_agent.invoke.return_value = {"messages": [planner_msg]}
    mock_get_planner.return_value = planner_agent

    tool_msg = MagicMock()
    tool_msg.type = "tool"
    tool_msg.content = '{"logs": "ok", "images": [], "error": false}'
    exec_agent = MagicMock()
    exec_agent.invoke.return_value = {"messages": [tool_msg]}
    mock_get_executor.return_value = exec_agent

    critic_agent = MagicMock(return_value="I REJECT this due to insufficient SNR.")
    mock_get_critic.return_value = critic_agent

    app = build_workflow(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "loop_cap_test"}}
    initial_state = {
        "user_directive": "Run ERP",
        "data_path": "/mnt/data/sample.fif",
        "raw_metadata": "{}",
        "reference_run": None,
        "analysis_plan": "",
        "execution_logs": [],
        "generated_plots": [],
        "error_count": 0,
        "retry_count": 0,
        "critic_feedback": "",
        "is_approved": False,
        "planner_feedback": "",
        "rag_history": [],
        "executed_code_blocks": [],
    }
    list(app.stream(initial_state, config=config))
    app.update_state(config, {"is_approved": True, "planner_feedback": ""})
    list(app.stream(None, config=config))

    final = app.get_state(config).values
    assert final["error_count"] == 0
    assert final["retry_count"] == 2
    assert final["is_approved"] is False
    assert exec_agent.invoke.call_count == 2
    assert critic_agent.call_count == 2

def test_detect_repetition():
    from src.graph.workflow import detect_repetition
    
    # Clean text: no repetition
    assert not detect_repetition("Hello world\nThis is a plan\nIt should be good.")
    
    # 3 consecutive repeats of a line > 20 chars
    consecutive = (
        "This is a line that is longer than twenty characters.\n"
        "This is a line that is longer than twenty characters.\n"
        "This is a line that is longer than twenty characters.\n"
        "This is a line that is longer than twenty characters."
    )
    assert detect_repetition(consecutive)
    
    # 5 repeats of a line > 30 chars anywhere
    repeated_anywhere = (
        "This is a very long line that will be repeated many times in the document.\n"
        "Some intermediate text.\n"
        "This is a very long line that will be repeated many times in the document.\n"
        "Another text.\n"
        "This is a very long line that will be repeated many times in the document.\n"
        "More text.\n"
        "This is a very long line that will be repeated many times in the document.\n"
        "Almost done.\n"
        "This is a very long line that will be repeated many times in the document."
    )
    assert detect_repetition(repeated_anywhere)

@patch("src.graph.workflow.get_planner_agent")
def test_planner_node_retry_on_repetition_and_length(mock_get_planner):
    mock_agent = MagicMock()
    mock_get_planner.return_value = mock_agent
    
    # First response: too long (26000 chars)
    msg1 = MagicMock()
    msg1.content = "A" * 26000
    msg1.response_metadata = {}
    
    # Second response: has repetition
    msg2 = MagicMock()
    msg2.content = (
        "Let's check if there are other channels in the raw data that we didn't see.\n"
        "Let's check if there are other channels in the raw data that we didn't see.\n"
        "Let's check if there are other channels in the raw data that we didn't see.\n"
        "Let's check if there are other channels in the raw data that we didn't see."
    )
    msg2.response_metadata = {}
    
    # Third response: valid
    msg3 = MagicMock()
    msg3.content = "This is a valid plan that is long enough to pass the length constraint of 100 characters successfully without any repetition."
    msg3.response_metadata = {}
    
    mock_agent.invoke.side_effect = [
        {"messages": [msg1]},
        {"messages": [msg2]},
        {"messages": [msg3]},
    ]
    
    state = {"user_directive": "Clean data", "data_path": "/data/test.fif"}
    result = planner_node(state)
    
    assert mock_agent.invoke.call_count == 3
    assert result == {
        "analysis_plan": msg3.content,
        "plan_kind": "plan_ready",
        "rag_history": [],
        "planner_feedback": "",
    }

def test_approval_router():
    from src.graph.workflow import approval_router
    assert approval_router({"plan_approved": True, "is_approved": False}) == "executor"
    assert approval_router({"plan_approved": False, "is_approved": True}) == "planner"
    # Legacy fallback when plan_approved is absent
    assert approval_router({"is_approved": True}) == "executor"
    assert approval_router({"is_approved": False}) == "planner"
    assert approval_router({}) == "planner"

@patch("src.graph.workflow.get_planner_agent")
def test_planner_node_with_feedback(mock_get_planner):
    mock_agent = MagicMock()
    mock_get_planner.return_value = mock_agent
    
    mock_message = MagicMock()
    mock_message.content = (
        "This is a completely revised analysis plan that satisfies the user comments and cleanly exceeds "
        "one hundred characters in length."
    )
    mock_agent.invoke.return_value = {"messages": [mock_message]}
    
    state = {
        "user_directive": "Clean data",
        "data_path": "/data/test.fif",
        "analysis_plan": "Original Plan that we want to revise",
        "planner_feedback": "Please use a highpass filter of 1Hz"
    }
    
    result = planner_node(state)
    assert result["analysis_plan"] == mock_message.content
    assert result["planner_feedback"] == "" # Cleared
    
    # Check that invocation prompt contains feedback
    called_prompt = mock_agent.invoke.call_args[0][0]["messages"][0].content
    assert "CURRENT ANALYSIS PLAN:" in called_prompt
    assert "USER FEEDBACK / REQUESTED REVISIONS:" in called_prompt
    assert "Please use a highpass filter of 1Hz" in called_prompt


@patch("src.graph.workflow.get_critic_agent")
@patch("src.graph.workflow.get_executor_agent")
@patch("src.graph.workflow.get_planner_agent")
@patch("src.graph.workflow._get_sandbox_runtime_info")
def test_nodes_forward_probed_sandbox_runtime_info(
    mock_probe, mock_get_planner, mock_get_executor, mock_get_critic
):
    runtime_info = {"memory_limit": "12.0 GiB", "freesurfer_available": False}
    mock_probe.return_value = runtime_info

    plan_msg = MagicMock()
    plan_msg.content = "Valid EEG analysis plan with detailed preprocessing and epoching steps cleanly exceeding one hundred characters."
    plan_msg.response_metadata = {}
    planner_agent = MagicMock()
    planner_agent.invoke.return_value = {"messages": [plan_msg]}
    mock_get_planner.return_value = planner_agent

    exec_agent = MagicMock()
    exec_agent.invoke.return_value = {"messages": []}
    mock_get_executor.return_value = exec_agent

    critic_agent = MagicMock(return_value="APPROVE: good.")
    mock_get_critic.return_value = critic_agent

    cfg = {"configurable": {"thread_id": "run_rt_1"}}
    planner_node({"user_directive": "Run", "data_path": "/mnt/data/a.fif"}, config=cfg)
    executor_node({"analysis_plan": "Plan"}, config=cfg)
    critic_node({"execution_logs": [], "generated_plots": []}, config=cfg)

    mock_get_planner.assert_called_once_with(thread_id="run_rt_1", runtime_info=runtime_info)
    mock_get_executor.assert_called_once_with(thread_id="run_rt_1", runtime_info=runtime_info)
    mock_get_critic.assert_called_once_with(thread_id="run_rt_1", runtime_info=runtime_info)


@patch("src.graph.workflow.get_planner_agent")
@patch("src.graph.workflow._get_sandbox_runtime_info")
def test_planner_skips_sandbox_probe_when_disabled(mock_probe, mock_get_planner, monkeypatch):
    monkeypatch.setenv("SANDBOX_PROBE_ON_PLAN", "false")
    plan_msg = MagicMock()
    plan_msg.content = "Valid EEG analysis plan with detailed preprocessing and epoching steps cleanly exceeding one hundred characters."
    plan_msg.response_metadata = {}
    planner_agent = MagicMock()
    planner_agent.invoke.return_value = {"messages": [plan_msg]}
    mock_get_planner.return_value = planner_agent

    planner_node({"user_directive": "Run", "data_path": "/mnt/data/a.fif"})
    mock_probe.assert_not_called()
    mock_get_planner.assert_called_once_with(thread_id=None)


@patch("src.graph.workflow.get_executor_agent")
def test_executor_node_ignores_self_corrected_and_non_jupyter_errors(mock_get_executor):
    from langchain_core.messages import ToolMessage

    rag_err = MagicMock(spec=ToolMessage)
    rag_err.type = "tool"
    rag_err.name = "scientific_rag"
    rag_err.content = '{"error": "non-jupyter string error"}'

    first_fail = MagicMock(spec=ToolMessage)
    first_fail.type = "tool"
    first_fail.name = "stateful_jupyter_exec"
    first_fail.content = '{"logs": "NameError", "images": [], "error": true}'

    recovered = MagicMock(spec=ToolMessage)
    recovered.type = "tool"
    recovered.name = "stateful_jupyter_exec"
    recovered.content = '{"logs": "Fixed!", "images": ["plot_b64"], "error": false}'

    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {"messages": [rag_err, first_fail, recovered]}
    mock_get_executor.return_value = mock_agent

    result = executor_node({"analysis_plan": "Run", "error_count": 1})
    assert result["error_count"] == 1
    assert result["generated_plots"] == ["plot_b64"]


@patch("src.graph.workflow.get_critic_agent")
@patch("src.graph.workflow._get_sandbox_runtime_info")
def test_critic_node_requests_cache_only_runtime_info(mock_probe, mock_get_critic):
    mock_probe.return_value = None
    mock_get_critic.return_value = MagicMock(return_value="APPROVE: clean.")
    critic_node({"execution_logs": [], "generated_plots": []})
    mock_probe.assert_called_once_with(cache_only=True)


@patch("src.graph.workflow.get_executor_agent")
def test_executor_node_fails_fast_on_sandbox_infra_error(mock_get_executor):
    from langchain_core.messages import ToolMessage
    from src.graph.workflow import executor_node

    infra_msg = MagicMock(spec=ToolMessage)
    infra_msg.type = "tool"
    infra_msg.name = "stateful_jupyter_exec"
    infra_msg.content = json.dumps({
        "logs": "INFRASTRUCTURE ERROR: HTTP Error 403: Forbidden",
        "images": [],
        "error": True,
        "infra_error": True,
    })

    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {"messages": [infra_msg]}
    mock_get_executor.return_value = mock_agent

    with pytest.raises(RuntimeError, match="infrastructure error"):
        executor_node({"analysis_plan": "Run"})


@patch("src.graph.workflow.get_executor_agent")
def test_executor_node_sweeps_local_run_plots_when_inline_images_empty(mock_get_executor, tmp_path):
    from langchain_core.messages import ToolMessage
    from src.graph.workflow import executor_node, _sweep_local_run_plots

    run_id = "run_20261215_sweep"
    run_out = tmp_path / run_id
    run_out.mkdir()
    (run_out / "sub-001_psd.png").write_bytes(b"\x89PNGdiskplot")

    swept = _sweep_local_run_plots(run_id, output_base_dir=str(tmp_path))
    assert len(swept) == 1
    assert swept[0] != ""

    ok_msg = MagicMock(spec=ToolMessage)
    ok_msg.type = "tool"
    ok_msg.name = "stateful_jupyter_exec"
    ok_msg.content = json.dumps({"logs": "saved", "images": [], "error": False})

    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {"messages": [ok_msg]}
    mock_get_executor.return_value = mock_agent

    with patch("src.graph.workflow._sweep_local_run_plots", return_value=swept) as mock_sweep:
        res = executor_node({"analysis_plan": "Run"}, config={"configurable": {"thread_id": run_id}})
    mock_sweep.assert_called_once_with(run_id)
    assert res["generated_plots"] == swept


@patch("src.graph.workflow.get_executor_agent")
def test_executor_node_and_extract_tool_trace_read_artifact_images_and_logs(mock_get_executor):
    from langchain_core.messages import AIMessage, ToolMessage
    from src.graph.workflow import executor_node, extract_tool_trace

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "stateful_jupyter_exec", "args": {"code_string": "plot()"}, "id": "tc_art", "type": "tool_call"}],
    )
    tool_msg = ToolMessage(
        content=json.dumps({"logs": "truncated...", "error": False, "image_count": 2}),
        artifact={"images": ["art_img_1", "art_img_2"], "logs": "full complete log"},
        name="stateful_jupyter_exec",
        tool_call_id="tc_art",
    )

    _, blocks = extract_tool_trace([ai_msg, tool_msg])
    assert len(blocks) == 1
    assert blocks[0]["logs"] == "full complete log"

    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {"messages": [ai_msg, tool_msg]}
    mock_get_executor.return_value = mock_agent

    res = executor_node({"analysis_plan": "Run"})
    assert res["generated_plots"] == ["art_img_1", "art_img_2"]
    assert res["execution_logs"] == ["full complete log"]
    assert res["executed_code_blocks"][0]["logs"] == "full complete log"


@patch("src.graph.workflow.get_executor_agent")
@patch("src.graph.workflow.get_planner_agent")
def test_planner_and_executor_truncate_oversized_reference_run(mock_get_planner, mock_get_executor):
    from langchain_core.messages import AIMessage
    from src.graph.workflow import planner_node, executor_node

    mock_planner = MagicMock()
    mock_planner.invoke.return_value = {
        "messages": [AIMessage(content="### 1. Plan\n" + ("Detailed valid analysis plan step description. " * 3))]
    }
    mock_get_planner.return_value = mock_planner

    mock_exec = MagicMock()
    mock_exec.invoke.return_value = {"messages": []}
    mock_get_executor.return_value = mock_exec

    huge_ref = {"huge_field": "Z" * 20000}
    planner_node({"user_directive": "Run", "data_path": "/mnt/data/ds004408", "raw_metadata": "{}", "reference_run": huge_ref})
    planner_prompt = mock_planner.invoke.call_args.args[0]["messages"][0].content
    assert "... [truncated]" in planner_prompt
    assert len(planner_prompt) < 10000

    executor_node({"analysis_plan": "Plan", "reference_run": huge_ref})
    exec_prompt = mock_exec.invoke.call_args.args[0]["messages"][0].content
    assert "... [truncated]" in exec_prompt
    assert len(exec_prompt) < 10000


@patch("src.graph.workflow.load_confined_reference_memory")
@patch("src.graph.workflow.get_executor_agent")
@patch("src.graph.workflow.get_planner_agent")
def test_planner_node_promotes_discovered_reference_run_and_forwards_reuse_mode(
    mock_get_planner, mock_get_executor, mock_load_ref
):
    from langchain_core.messages import AIMessage, ToolMessage
    from src.graph.workflow import planner_node, executor_node

    discovered_mem = {
        "thread_id": "run_20261215_prev",
        "name": "ds004408-alpha-v1",
        "methodology": {"paradigm": "connectivity"},
    }
    mock_load_ref.return_value = discovered_mem

    ai_tool_call = AIMessage(
        content="",
        tool_calls=[{
            "name": "read_reference_run_file",
            "args": {"filename": "analysis_pipeline.py", "reference_thread_id": "ds004408-alpha-v1"},
            "id": "tc_ref_1",
            "type": "tool_call",
        }],
    )
    tool_resp = ToolMessage(
        content=json.dumps({
            "filename": "analysis_pipeline.py",
            "reference_thread_id": "run_20261215_prev",
            "content": "import mne",
        }),
        name="read_reference_run_file",
        tool_call_id="tc_ref_1",
    )
    plan_msg = AIMessage(content="## Reference Methodology Reuse & Adaptation\n" + ("Plan detail step. " * 10))

    mock_planner = MagicMock()
    mock_planner.invoke.return_value = {"messages": [ai_tool_call, tool_resp, plan_msg]}
    mock_get_planner.return_value = mock_planner

    out = planner_node({
        "user_directive": "Follow ds004408-alpha-v1",
        "data_path": "/mnt/data/ds004408",
        "raw_metadata": "{}",
        "reuse_mode": "strict_replicate",
    })
    mock_load_ref.assert_called_once_with("run_20261215_prev")
    assert out["reference_run"] == discovered_mem

    mock_exec = MagicMock()
    mock_exec.invoke.return_value = {"messages": []}
    mock_get_executor.return_value = mock_exec
    executor_node({
        "analysis_plan": out["analysis_plan"],
        "reference_run": out["reference_run"],
        "reuse_mode": "strict_replicate",
    })
    exec_prompt = mock_exec.invoke.call_args.args[0]["messages"][0].content
    assert "REUSE MODE: strict_replicate" in exec_prompt
    assert "ds004408-alpha-v1" in exec_prompt


@patch("src.graph.workflow.load_confined_reference_memory")
@patch("src.graph.workflow.get_planner_agent")
def test_planner_node_guards_self_ref_forwards_strict_mode_without_ref_and_switches_on_revision(
    mock_get_planner, mock_load_ref
):
    from langchain_core.messages import AIMessage, ToolMessage
    from src.graph.workflow import planner_node

    plan_text = "## Reference Methodology Reuse & Adaptation\n" + ("Detailed valid analysis plan step description. " * 4)

    # 1. Self-reference is ignored; strict_replicate mode forwarded even when ref starts None
    self_resp = ToolMessage(
        content=json.dumps({"filename": "analysis_pipeline.py", "reference_thread_id": "run_self", "content": "x"}),
        name="read_reference_run_file",
        tool_call_id="tc_self",
    )
    mock_planner = MagicMock()
    mock_planner.invoke.return_value = {"messages": [self_resp, AIMessage(content=plan_text)]}
    mock_get_planner.return_value = mock_planner

    out1 = planner_node(
        {
            "user_directive": "Run strictly",
            "data_path": "/mnt/data/ds004408",
            "raw_metadata": "{}",
            "reuse_mode": "strict_replicate",
        },
        config={"configurable": {"thread_id": "run_self"}},
    )
    mock_load_ref.assert_not_called()
    assert "reference_run" not in out1
    assert "REUSE MODE: strict_replicate" in mock_planner.invoke.call_args.args[0]["messages"][0].content

    # 2. During HITL revision, switching to another reference run updates output_state['reference_run']
    new_mem = {"thread_id": "run_new_ref", "name": "new-ref", "methodology": {"paradigm": "spectral"}}
    mock_load_ref.return_value = new_mem
    switch_resp = ToolMessage(
        content=[{"type": "text", "text": json.dumps({"reference_thread_id": "run_new_ref", "content": "y"})}],
        name="read_reference_run_file",
        tool_call_id="tc_switch",
    )
    mock_planner.invoke.return_value = {"messages": [switch_resp, AIMessage(content=plan_text)]}

    out2 = planner_node(
        {
            "user_directive": "Run",
            "data_path": "/mnt/data/ds004408",
            "raw_metadata": "{}",
            "reference_run": {"thread_id": "run_old_ref", "name": "old-ref"},
            "analysis_plan": "Old plan",
            "planner_feedback": "Switch to new-ref instead",
        },
        config={"configurable": {"thread_id": "run_self"}},
    )
    mock_load_ref.assert_called_once_with("run_new_ref")
    assert out2["reference_run"] == new_mem





