import json
import pytest
from unittest.mock import patch, MagicMock
import websocket
import src.tools.jupyter_exec as jupyter_exec_mod
from src.tools.jupyter_exec import get_or_create_kernel, stateful_jupyter_exec, probe_sandbox_environment
import urllib.error


@pytest.fixture(autouse=True)
def reset_cached_kernel():
    jupyter_exec_mod._reset_cached_kernel()
    yield
    jupyter_exec_mod._reset_cached_kernel()

@patch("urllib.request.urlopen")
def test_get_or_create_kernel_existing(mock_urlopen):
    mock_response = MagicMock()
    mock_response.read.return_value = json.dumps([{"id": "test-kernel-123"}]).encode('utf-8')
    mock_response.__enter__.return_value = mock_response
    mock_urlopen.return_value = mock_response
    
    kid = get_or_create_kernel()
    assert kid == "test-kernel-123"

@patch("urllib.request.urlopen")
def test_get_or_create_kernel_new(mock_urlopen):
    # First call (GET) raises URLError simulating no kernels
    # Second call (POST) returns new kernel
    def side_effect(req, *args, **kwargs):
        if req.get_method() == "GET":
            raise urllib.error.URLError("Not found")
        
        mock_response = MagicMock()
        mock_response.read.return_value = json.dumps({"id": "new-kernel-456"}).encode('utf-8')
        mock_response.__enter__.return_value = mock_response
        return mock_response
        
    mock_urlopen.side_effect = side_effect
    
    kid = get_or_create_kernel()
    assert kid == "new-kernel-456"

@patch("src.tools.jupyter_exec.get_or_create_kernel")
@patch("websocket.create_connection")
def test_stateful_jupyter_exec_success(mock_create_connection, mock_get_kernel):
    mock_get_kernel.return_value = "fake-kernel-id"
    
    mock_ws = MagicMock()
    mock_create_connection.return_value = mock_ws
    
    # We need a predictable msg_id to test matching parent_id
    # We patch uuid to return a specific ID
    with patch("uuid.uuid4") as mock_uuid:
        mock_uuid.return_value.hex = "test-msg-id"
        
        # Simulate stream, display_data, execute_reply, and iopub idle
        mock_ws.recv.side_effect = [
            json.dumps({
                "header": {"msg_type": "stream"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"text": "hello\n"}
            }),
            json.dumps({
                "header": {"msg_type": "display_data"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"data": {"image/png": "base64data"}}
            }),
            json.dumps({
                "header": {"msg_type": "execute_reply"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"status": "ok"}
            }),
            json.dumps({
                "header": {"msg_type": "status"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"execution_state": "idle"}
            }),
        ]
        
        tool_msg = stateful_jupyter_exec.invoke({
            "name": "stateful_jupyter_exec",
            "args": {"code_string": "print('hello')"},
            "id": "tc-success",
            "type": "tool_call",
        })
        result = json.loads(tool_msg.content)

        assert result["logs"] == "hello\n"
        assert result["error"] is False
        assert result["image_count"] == 1
        assert "images" not in result
        assert tool_msg.artifact == {"images": ["base64data"], "logs": "hello\n"}
        mock_ws.send.assert_called_once()
        mock_ws.close.assert_called_once()

@patch("src.tools.jupyter_exec.get_or_create_kernel")
@patch("websocket.create_connection")
def test_stateful_jupyter_exec_error(mock_create_connection, mock_get_kernel):
    mock_get_kernel.return_value = "fake-kernel-id"
    
    mock_ws = MagicMock()
    mock_create_connection.return_value = mock_ws
    
    with patch("uuid.uuid4") as mock_uuid:
        mock_uuid.return_value.hex = "test-msg-id"
        
        mock_ws.recv.side_effect = [
            json.dumps({
                "header": {"msg_type": "error"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"traceback": ["Traceback line 1", "Traceback line 2"]}
            }),
            json.dumps({
                "header": {"msg_type": "execute_reply"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"status": "error"}
            }),
            json.dumps({
                "header": {"msg_type": "status"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"execution_state": "idle"}
            }),
        ]
        
        result_json = stateful_jupyter_exec.invoke("1/0")
        result = json.loads(result_json)
        
        assert "Traceback line 1\nTraceback line 2" in result["logs"]
        assert result["error"] is True

@patch("src.tools.jupyter_exec.get_or_create_kernel")
@patch("websocket.create_connection")
@patch("src.config.get_val")
def test_stateful_jupyter_exec_timeout(mock_get_config, mock_create_connection, mock_get_kernel):
    mock_get_kernel.return_value = "fake-kernel-id"
    mock_get_config.side_effect = lambda key, default=None: 0.01 if key == "sandbox.timeout" else default
    
    mock_ws = MagicMock()
    mock_create_connection.return_value = mock_ws
    
    with patch("uuid.uuid4") as mock_uuid:
        mock_uuid.return_value.hex = "test-msg-id"
        
        # Simulate websocket timeout exception
        mock_ws.recv.side_effect = websocket.WebSocketTimeoutException("Timeout")
        
        result_json = stateful_jupyter_exec.invoke("print('slow')")
        result = json.loads(result_json)
        
        assert "timed out" in result["logs"]
        assert result["error"] is True


@patch("urllib.request.urlopen")
def test_get_or_create_kernel_reuses_cached_when_list_forbidden(mock_urlopen):
    jupyter_exec_mod.kernel_id = "cached-kernel-789"

    def side_effect(req, *args, **kwargs):
        url = req.full_url
        if url.endswith("/api/kernels/cached-kernel-789"):
            resp = MagicMock()
            resp.read.return_value = json.dumps({"id": "cached-kernel-789"}).encode("utf-8")
            resp.__enter__.return_value = resp
            return resp
        raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

    mock_urlopen.side_effect = side_effect

    kid = get_or_create_kernel()
    assert kid == "cached-kernel-789"
    assert mock_urlopen.call_count == 1


@patch("urllib.request.urlopen")
def test_get_or_create_kernel_resets_dead_cached_kernel(mock_urlopen):
    jupyter_exec_mod.kernel_id = "dead-kernel-000"

    def side_effect(req, *args, **kwargs):
        url = req.full_url
        if url.endswith("/api/kernels/dead-kernel-000"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if req.get_method() == "GET" and url.endswith("/api/kernels"):
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        resp = MagicMock()
        resp.read.return_value = json.dumps({"id": "fresh-kernel-111"}).encode("utf-8")
        resp.__enter__.return_value = resp
        return resp

    mock_urlopen.side_effect = side_effect

    kid = get_or_create_kernel()
    assert kid == "fresh-kernel-111"
    assert jupyter_exec_mod.kernel_id == "fresh-kernel-111"


@patch("src.tools.jupyter_exec.get_or_create_kernel")
@patch("websocket.create_connection")
def test_stateful_jupyter_exec_resets_kernel_on_ws_failure(mock_create_connection, mock_get_kernel):
    jupyter_exec_mod.kernel_id = "stale-kernel-id"
    mock_get_kernel.return_value = "stale-kernel-id"
    mock_create_connection.side_effect = RuntimeError("Connection refused")

    result = json.loads(stateful_jupyter_exec.invoke("print(1)"))
    assert result["error"] is True
    assert "WebSocket connection failed" in result["logs"]
    assert jupyter_exec_mod.kernel_id is None


@patch("src.tools.jupyter_exec.stateful_jupyter_exec")
def test_probe_sandbox_environment_caches_per_kernel(mock_exec):
    jupyter_exec_mod.kernel_id = "probe-kernel-1"
    probe_payload = {
        "packages": {"mne": "1.8.0", "pooch": "1.8.2"},
        "mne_data": "/opt/mne_data",
        "fsaverage_cached": True,
        "freesurfer_available": False,
        "cpu_count": 16,
        "memory_limit": "24.0 GiB",
        "mpl_backend": "Agg",
    }
    mock_exec.invoke.return_value = json.dumps({
        "logs": json.dumps(probe_payload) + "\n",
        "error": False,
        "images": [],
    })

    info1 = probe_sandbox_environment()
    info2 = probe_sandbox_environment()
    assert info1 == probe_payload
    assert info2 == probe_payload
    mock_exec.invoke.assert_called_once()

    jupyter_exec_mod._reset_cached_kernel()
    assert "probe-kernel-1" not in jupyter_exec_mod._sandbox_env_cache


@patch("src.tools.jupyter_exec.get_or_create_kernel")
@patch("websocket.create_connection")
def test_stateful_jupyter_exec_captures_trailing_outputs_after_execute_reply(
    mock_create_connection, mock_get_kernel
):
    mock_get_kernel.return_value = "fake-kernel-id"
    mock_ws = MagicMock()
    mock_create_connection.return_value = mock_ws

    with patch("uuid.uuid4") as mock_uuid:
        mock_uuid.return_value.hex = "test-msg-id"
        # execute_reply arrives BEFORE late iopub stream + display_data + idle
        mock_ws.recv.side_effect = [
            json.dumps({
                "header": {"msg_type": "execute_reply"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"status": "ok"},
            }),
            json.dumps({
                "header": {"msg_type": "stream"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"text": "late log\n"},
            }),
            json.dumps({
                "header": {"msg_type": "display_data"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"data": {"image/png": "late_png_b64"}},
            }),
            json.dumps({
                "header": {"msg_type": "status"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"execution_state": "idle"},
            }),
        ]

        tool_msg = stateful_jupyter_exec.invoke({
            "name": "stateful_jupyter_exec",
            "args": {"code_string": "plot()"},
            "id": "tc-trailing",
            "type": "tool_call",
        })
        result = json.loads(tool_msg.content)
        assert result["error"] is False
        assert result["logs"] == "late log\n"
        assert result["image_count"] == 1
        assert "images" not in result
        assert tool_msg.artifact["images"] == ["late_png_b64"]


@patch("src.tools.jupyter_exec.get_or_create_kernel")
@patch("websocket.create_connection")
def test_stateful_jupyter_exec_waits_for_execute_reply_after_idle(
    mock_create_connection, mock_get_kernel
):
    mock_get_kernel.return_value = "fake-kernel-id"
    mock_ws = MagicMock()
    mock_create_connection.return_value = mock_ws

    with patch("uuid.uuid4") as mock_uuid:
        mock_uuid.return_value.hex = "test-msg-id"
        mock_ws.recv.side_effect = [
            json.dumps({
                "header": {"msg_type": "stream"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"text": "step 1\n"},
            }),
            json.dumps({
                "header": {"msg_type": "status"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"execution_state": "idle"},
            }),
            json.dumps({
                "header": {"msg_type": "execute_reply"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"status": "error"},
            }),
        ]

        result = json.loads(stateful_jupyter_exec.invoke("fail()"))
        assert result["logs"] == "step 1\n"
        assert result["error"] is True


@patch("src.tools.jupyter_exec.get_or_create_kernel")
@patch("websocket.create_connection")
def test_stateful_jupyter_exec_drains_cleanly_if_idle_missing(
    mock_create_connection, mock_get_kernel
):
    mock_get_kernel.return_value = "fake-kernel-id"
    mock_ws = MagicMock()
    mock_create_connection.return_value = mock_ws

    times = iter([0.0, 0.1, 0.2, 0.25, 3.0])
    with patch("uuid.uuid4") as mock_uuid, patch(
        "src.tools.jupyter_exec.time.time", side_effect=lambda: next(times, 3.0)
    ):
        mock_uuid.return_value.hex = "test-msg-id"
        mock_ws.recv.side_effect = [
            json.dumps({
                "header": {"msg_type": "stream"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"text": "output\n"},
            }),
            json.dumps({
                "header": {"msg_type": "execute_reply"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"status": "ok"},
            }),
            websocket.WebSocketTimeoutException("timeout"),
        ]

        result = json.loads(stateful_jupyter_exec.invoke("print('output')"))
        assert result["logs"] == "output\n"
        assert result["error"] is False


@patch("urllib.request.urlopen")
def test_get_or_create_kernel_passes_http_timeout_and_reads_dynamic_config(mock_urlopen, monkeypatch):
    monkeypatch.setenv("GATEWAY_URL", "http://custom-sandbox:9999/")
    monkeypatch.setenv("JUPYTER_TOKEN", "dyn-secret")
    monkeypatch.setenv("SANDBOX_HTTP_TIMEOUT", "12.5")

    mock_response = MagicMock()
    mock_response.read.return_value = json.dumps([{"id": "dyn-kernel-1"}]).encode("utf-8")
    mock_response.__enter__.return_value = mock_response
    mock_urlopen.return_value = mock_response

    kid = get_or_create_kernel()
    assert kid == "dyn-kernel-1"
    mock_urlopen.assert_called_once()
    req = mock_urlopen.call_args.args[0]
    assert req.full_url == "http://custom-sandbox:9999/api/kernels"
    assert req.get_header("Authorization") == "token dyn-secret"
    assert mock_urlopen.call_args.kwargs["timeout"] == 12.5


@patch("src.tools.jupyter_exec.get_or_create_kernel")
@patch("websocket.create_connection")
def test_stateful_jupyter_exec_closes_ws_on_send_error(mock_create_connection, mock_get_kernel):
    jupyter_exec_mod.kernel_id = "k1"
    mock_get_kernel.return_value = "k1"
    mock_ws = MagicMock()
    mock_ws.send.side_effect = RuntimeError("broken pipe")
    mock_create_connection.return_value = mock_ws

    result = json.loads(stateful_jupyter_exec.invoke("print(1)"))
    assert result["error"] is True
    assert "broken pipe" in result["logs"]
    mock_ws.close.assert_called_once()
    assert jupyter_exec_mod.kernel_id is None


@patch("urllib.request.urlopen")
def test_interrupt_delete_and_reset_run_kernel(mock_urlopen):
    resp = MagicMock()
    resp.__enter__.return_value = resp
    mock_urlopen.return_value = resp

    jupyter_exec_mod.kernel_id = "k-run-1"
    assert jupyter_exec_mod.interrupt_kernel() is True
    assert mock_urlopen.call_args.args[0].full_url.endswith("/api/kernels/k-run-1/interrupt")
    assert mock_urlopen.call_args.args[0].get_method() == "POST"

    jupyter_exec_mod.reset_run_kernel()
    assert mock_urlopen.call_args.args[0].full_url.endswith("/api/kernels/k-run-1")
    assert mock_urlopen.call_args.args[0].get_method() == "DELETE"
    assert jupyter_exec_mod.kernel_id is None


@patch("src.tools.jupyter_exec.interrupt_kernel")
@patch("src.tools.jupyter_exec.get_or_create_kernel")
@patch("websocket.create_connection")
@patch("src.config.get_val")
def test_stateful_jupyter_exec_interrupts_kernel_on_timeout(
    mock_get_config, mock_create_connection, mock_get_kernel, mock_interrupt
):
    mock_get_kernel.return_value = "timeout-kernel"
    mock_get_config.side_effect = lambda key, default=None: 0.01 if key == "sandbox.timeout" else default
    mock_ws = MagicMock()
    mock_ws.recv.side_effect = websocket.WebSocketTimeoutException("Timeout")
    mock_create_connection.return_value = mock_ws

    res = json.loads(stateful_jupyter_exec.invoke("while True: pass"))
    assert res["error"] is True
    mock_interrupt.assert_called_once_with("timeout-kernel")


@patch("urllib.request.urlopen")
def test_reset_run_kernel_cleans_leftover_gateway_kernels_when_uncached(mock_urlopen):
    jupyter_exec_mod._reset_cached_kernel()
    calls = []

    def side_effect(req, *args, **kwargs):
        calls.append((req.get_method(), req.full_url))
        resp = MagicMock()
        if req.get_method() == "GET":
            resp.read.return_value = json.dumps([{"id": "stale-1"}, {"id": "stale-2"}]).encode("utf-8")
        else:
            resp.read.return_value = b""
        resp.__enter__.return_value = resp
        return resp

    mock_urlopen.side_effect = side_effect
    jupyter_exec_mod.reset_run_kernel()

    assert calls == [
        ("GET", "http://localhost:8888/api/kernels"),
        ("DELETE", "http://localhost:8888/api/kernels/stale-1"),
        ("DELETE", "http://localhost:8888/api/kernels/stale-2"),
    ]
    assert jupyter_exec_mod.kernel_id is None


def test_get_jupyter_token_falls_back_to_kg_auth_token(monkeypatch):
    monkeypatch.delenv("JUPYTER_TOKEN", raising=False)
    monkeypatch.setenv("KG_AUTH_TOKEN", "kg-secret-token")
    assert jupyter_exec_mod._get_jupyter_token() == "kg-secret-token"


@patch("src.tools.jupyter_exec.stateful_jupyter_exec")
def test_get_cached_sandbox_runtime_info_never_spawns_kernel(mock_exec):
    jupyter_exec_mod._reset_cached_kernel()
    assert jupyter_exec_mod.get_cached_sandbox_runtime_info() is None
    mock_exec.invoke.assert_not_called()

    jupyter_exec_mod.kernel_id = "cached-k"
    jupyter_exec_mod._sandbox_env_cache["cached-k"] = {"cpu_count": 8}
    assert jupyter_exec_mod.get_cached_sandbox_runtime_info() == {"cpu_count": 8}
    mock_exec.invoke.assert_not_called()


@patch("src.tools.jupyter_exec.get_or_create_kernel")
@patch("websocket.create_connection")
def test_stateful_jupyter_exec_strips_ansi_truncates_llm_logs_and_drops_error_plots(
    mock_create_connection, mock_get_kernel
):
    mock_get_kernel.return_value = "fake-kernel-id"
    mock_ws = MagicMock()
    mock_create_connection.return_value = mock_ws

    long_output = "\x1b[32mHEADER\x1b[0m " + ("A" * 20000) + "\n\x1b[31mValueError: bad\x1b[0m"
    with patch("uuid.uuid4") as mock_uuid:
        mock_uuid.return_value.hex = "test-msg-id"
        mock_ws.recv.side_effect = [
            json.dumps({
                "header": {"msg_type": "stream"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"text": long_output},
            }),
            json.dumps({
                "header": {"msg_type": "display_data"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"data": {"image/png": "partial_blank_b64"}},
            }),
            json.dumps({
                "header": {"msg_type": "execute_reply"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"status": "error"},
            }),
            json.dumps({
                "header": {"msg_type": "status"},
                "parent_header": {"msg_id": "test-msg-id"},
                "content": {"execution_state": "idle"},
            }),
        ]

        tool_msg = stateful_jupyter_exec.invoke({
            "name": "stateful_jupyter_exec",
            "args": {"code_string": "bad_plot()"},
            "id": "tc-err-ansi",
            "type": "tool_call",
        })
        content = json.loads(tool_msg.content)
        assert content["error"] is True
        assert content["image_count"] == 0
        assert "images" not in content
        assert "\x1b" not in content["logs"]
        assert "HEADER" in content["logs"]
        assert "ValueError: bad" in content["logs"]
        assert "truncated" in content["logs"]
        assert len(content["logs"]) < 17000
        # Full ANSI-stripped log preserved in artifact, partial error plot discarded
        assert tool_msg.artifact["images"] == []
        assert "\x1b" not in tool_msg.artifact["logs"]
        assert len(tool_msg.artifact["logs"]) > 20000


def test_should_bypass_proxy_for_local_gateway_when_proxy_env_set(monkeypatch):
    from src import config as app_config

    monkeypatch.setattr(app_config, "is_testing", False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:41785")
    assert jupyter_exec_mod._should_bypass_proxy("http://127.0.0.1:8888/api/kernels") is True
    assert jupyter_exec_mod._should_bypass_proxy("ws://localhost:8888/api/kernels/1/channels") is True
    assert jupyter_exec_mod._should_bypass_proxy("http://sandbox:8888/api/kernels") is True
    assert jupyter_exec_mod._should_bypass_proxy("https://api.example.com/v1") is False


@patch("src.tools.jupyter_exec.get_or_create_kernel", return_value="probe-kernel-cb")
@patch("websocket.create_connection")
def test_probe_sandbox_environment_suppresses_parent_callbacks(mock_create_connection, _mock_kernel):
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.runnables import RunnableLambda

    probe_payload = {
        "packages": {"mne": "1.8.0"},
        "mne_data": "/opt/mne_data",
        "fsaverage_cached": True,
        "freesurfer_available": False,
        "cpu_count": 4,
        "memory_limit": "24.0 GiB",
        "mpl_backend": "Agg",
    }

    mock_ws = MagicMock()
    mock_create_connection.return_value = mock_ws
    with patch("uuid.uuid4") as mock_uuid:
        mock_uuid.return_value.hex = "probe-msg-id"
        mock_ws.recv.side_effect = [
            json.dumps({
                "header": {"msg_type": "stream"},
                "parent_header": {"msg_id": "probe-msg-id"},
                "content": {"text": json.dumps(probe_payload) + "\n"},
            }),
            json.dumps({
                "header": {"msg_type": "execute_reply"},
                "parent_header": {"msg_id": "probe-msg-id"},
                "content": {"status": "ok"},
            }),
            json.dumps({
                "header": {"msg_type": "status"},
                "parent_header": {"msg_id": "probe-msg-id"},
                "content": {"execution_state": "idle"},
            }),
        ]

        seen = []

        class _RecordingCB(BaseCallbackHandler):
            def on_tool_start(self, serialized, input_str, **kwargs):
                seen.append(("start", (serialized or {}).get("name")))

            def on_tool_end(self, output, **kwargs):
                seen.append(("end", str(output)))

        info = RunnableLambda(lambda _: probe_sandbox_environment(force=True)).invoke(
            {}, config={"callbacks": [_RecordingCB()]}
        )

    assert info == probe_payload
    assert seen == []


@patch("urllib.request.urlopen")
def test_per_run_kernel_isolation(mock_urlopen):
    created = []

    def side_effect(req, *args, **kwargs):
        resp = MagicMock()
        resp.__enter__.return_value = resp
        if req.get_method() == "POST":
            kid = f"kernel-{len(created) + 1}"
            created.append(kid)
            resp.read.return_value = json.dumps({"id": kid}).encode("utf-8")
            return resp
        if req.get_method() == "DELETE":
            resp.read.return_value = b""
            return resp
        resp.read.return_value = json.dumps({"id": req.full_url.rsplit("/", 1)[-1]}).encode("utf-8")
        return resp

    mock_urlopen.side_effect = side_effect

    k1 = get_or_create_kernel(run_id="run_a")
    k2 = get_or_create_kernel(run_id="run_b")
    assert k1 == "kernel-1"
    assert k2 == "kernel-2"
    assert k1 != k2
    assert get_or_create_kernel(run_id="run_a") == "kernel-1"
    assert get_or_create_kernel(run_id="run_b") == "kernel-2"

    # Deleting run_a's kernel must leave run_b's mapping intact
    assert jupyter_exec_mod.delete_kernel(run_id="run_a") is True
    assert "run_a" not in jupyter_exec_mod._kernels_by_run
    assert jupyter_exec_mod._kernels_by_run["run_b"] == "kernel-2"

