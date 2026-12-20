import contextvars
import json
import ipaddress
import urllib.parse
import urllib.request
import urllib.error
import websocket
import uuid
import os
import logging
import re
import threading
import time
from langchain_core.tools import tool

logger = logging.getLogger("eeg_agent.tools.jupyter_exec")

from src import config

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*(?:\x07|\x1b\\)")
MAX_LLM_LOG_CHARS = 16000


def _strip_ansi(text: str) -> str:
    """Strip ANSI/VT100 terminal escape sequences from sandbox output logs."""
    return _ANSI_ESCAPE_RE.sub("", text)


def _truncate_llm_logs(logs: str, max_chars: int = MAX_LLM_LOG_CHARS) -> str:
    """Bound logs sent to the Executor LLM while preserving head output and trailing tracebacks."""
    if len(logs) <= max_chars:
        return logs
    head_chars = min(6000, max_chars // 2)
    tail_chars = max(0, max_chars - head_chars)
    omitted = len(logs) - head_chars - tail_chars
    return (
        f"{logs[:head_chars]}\n"
        f"... [truncated {omitted} chars; full output retained in logs/artifacts] ...\n"
        f"{logs[-tail_chars:]}"
    )

# Gateway configuration defaults (read dynamically via helpers below)
GATEWAY_URL = config.get_val("sandbox.gateway_url", "GATEWAY_URL")
WS_GATEWAY_URL = config.get_val("sandbox.ws_gateway_url", "WS_GATEWAY_URL")
TOKEN = config.get_val("sandbox.jupyter_token", "JUPYTER_TOKEN")


def _should_bypass_proxy(url: str) -> bool:
    """Bypass host HTTP(S)_PROXY env vars when talking to local/internal sandbox gateways."""
    if config.is_testing:
        return False
    if not any(
        os.environ.get(k)
        for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
    ):
        return False
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    if not host:
        return False
    if host in {"localhost", "sandbox"} or host.endswith(".local") or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def _urlopen_gateway(req: urllib.request.Request, timeout: float):
    """Open gateway HTTP requests while bypassing system proxies for local sandbox hosts."""
    if _should_bypass_proxy(req.full_url):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _get_gateway_url() -> str:
    val = config.get_val("sandbox.gateway_url", "GATEWAY_URL")
    if not isinstance(val, str) or not val.strip():
        return "http://localhost:8888"
    return val.strip().rstrip("/")


def _get_ws_gateway_url() -> str:
    val = config.get_val("sandbox.ws_gateway_url", "WS_GATEWAY_URL")
    if not isinstance(val, str) or not val.strip():
        return "ws://localhost:8888"
    return val.strip().rstrip("/")


def _get_jupyter_token() -> str:
    val = config.get_val("sandbox.jupyter_token", "JUPYTER_TOKEN")
    if isinstance(val, str) and val.strip():
        env_jup = os.environ.get("JUPYTER_TOKEN", "").strip()
        if env_jup:
            return env_jup
    env_kg = os.environ.get("KG_AUTH_TOKEN", "").strip()
    if env_kg:
        return env_kg
    return val.strip() if isinstance(val, str) else ""


def _get_http_timeout() -> float:
    raw = config.get_val("sandbox.http_timeout", "SANDBOX_HTTP_TIMEOUT")
    if raw is None:
        return 30.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 30.0


kernel_id = None
CURRENT_RUN_ID: contextvars.ContextVar[str] = contextvars.ContextVar(
    "eeg_current_run_id", default="default"
)
_kernels_by_run: dict[str, str] = {}
_sandbox_env_cache: dict[str, dict] = {}
_KERNEL_LOCK = threading.RLock()


def _reset_cached_kernel(run_id: str | None = None) -> None:
    """Clear the cached kernel ID (for one run or all runs) and its probed environment info."""
    global kernel_id
    with _KERNEL_LOCK:
        if run_id is not None:
            rid = run_id.strip() or "default"
            removed = _kernels_by_run.pop(rid, None)
            if removed:
                _sandbox_env_cache.pop(removed, None)
            if removed and removed == kernel_id:
                kernel_id = next(iter(_kernels_by_run.values()), None)
            return
        if kernel_id:
            _sandbox_env_cache.pop(kernel_id, None)
        for existing in list(_kernels_by_run.values()):
            _sandbox_env_cache.pop(existing, None)
        _kernels_by_run.clear()
        kernel_id = None


def get_cached_sandbox_runtime_info(run_id: str | None = None) -> dict | None:
    """Return cached probe info for the active kernel without spawning or executing."""
    rid = (run_id or CURRENT_RUN_ID.get() or "default").strip() or "default"
    with _KERNEL_LOCK:
        active_kid = _kernels_by_run.get(rid) or kernel_id
        if not active_kid:
            return None
        return _sandbox_env_cache.get(active_kid)


def interrupt_kernel(kid: str | None = None, run_id: str | None = None) -> bool:
    """Best-effort interrupt of an active Jupyter kernel (e.g. on timeout or run cancel)."""
    rid = (run_id or CURRENT_RUN_ID.get() or "default").strip() or "default"
    with _KERNEL_LOCK:
        target_kid = kid or _kernels_by_run.get(rid) or kernel_id
    if not target_kid:
        return False
    try:
        gateway_url = _get_gateway_url()
        token = _get_jupyter_token()
        http_timeout = _get_http_timeout()
        headers = {"Authorization": f"token {token}"} if token else {}
        req = urllib.request.Request(
            f"{gateway_url}/api/kernels/{target_kid}/interrupt",
            headers=headers,
            method="POST",
        )
        with _urlopen_gateway(req, timeout=http_timeout):
            logger.info("Sent interrupt to Jupyter kernel: %s", target_kid)
            return True
    except Exception as e:
        logger.warning("Failed to interrupt Jupyter kernel %s: %s", target_kid, e)
        return False


def delete_kernel(kid: str | None = None, run_id: str | None = None) -> bool:
    """Best-effort deletion of a Jupyter kernel so RAM state never leaks across runs."""
    global kernel_id
    rid = (run_id or CURRENT_RUN_ID.get() or "default").strip() or "default"
    with _KERNEL_LOCK:
        target_kid = kid or _kernels_by_run.get(rid) or kernel_id
    if not target_kid:
        return False
    try:
        gateway_url = _get_gateway_url()
        token = _get_jupyter_token()
        http_timeout = _get_http_timeout()
        headers = {"Authorization": f"token {token}"} if token else {}
        req = urllib.request.Request(
            f"{gateway_url}/api/kernels/{target_kid}",
            headers=headers,
            method="DELETE",
        )
        with _urlopen_gateway(req, timeout=http_timeout):
            logger.info("Deleted Jupyter kernel: %s", target_kid)
        return True
    except Exception as e:
        logger.warning("Failed to delete Jupyter kernel %s: %s", target_kid, e)
        return False
    finally:
        with _KERNEL_LOCK:
            for k_run, k_val in list(_kernels_by_run.items()):
                if k_val == target_kid:
                    _kernels_by_run.pop(k_run, None)
            _sandbox_env_cache.pop(target_kid, None)
            if target_kid == kernel_id:
                kernel_id = next(iter(_kernels_by_run.values()), None)


def reset_run_kernel(run_id: str | None = None) -> None:
    """Delete cached or leftover gateway kernels before starting a new run's execution phase."""
    rid = (run_id or CURRENT_RUN_ID.get() or "default").strip() or "default"
    with _KERNEL_LOCK:
        current_kid = _kernels_by_run.get(rid) or (kernel_id if run_id is None else None)
    if current_kid:
        delete_kernel(current_kid, run_id=rid)
        return

    _reset_cached_kernel(run_id=rid if run_id is not None else None)
    try:
        gateway_url = _get_gateway_url()
        token = _get_jupyter_token()
        http_timeout = _get_http_timeout()
        headers = {"Authorization": f"token {token}"} if token else {}
        req = urllib.request.Request(f"{gateway_url}/api/kernels", headers=headers)
        with _urlopen_gateway(req, timeout=http_timeout) as response:
            kernels = json.loads(response.read().decode())
        if isinstance(kernels, list):
            for entry in kernels:
                stale_id = entry.get("id") if isinstance(entry, dict) else None
                if stale_id:
                    delete_kernel(stale_id)
    except Exception as e:
        logger.debug("Skipping leftover gateway kernel cleanup: %s", e)


def get_or_create_kernel(run_id: str | None = None):
    global kernel_id
    rid = (run_id or CURRENT_RUN_ID.get() or "default").strip() or "default"
    gateway_url = _get_gateway_url()
    token = _get_jupyter_token()
    http_timeout = _get_http_timeout()
    headers = {"Authorization": f"token {token}"} if token else {}

    with _KERNEL_LOCK:
        cached_kid = _kernels_by_run.get(rid) or (kernel_id if run_id is None else None)
        # 1. Verify cached kernel_id directly (works even when listing kernels is disabled)
        if cached_kid:
            logger.debug("Verifying cached Jupyter kernel %s at %s...", cached_kid, gateway_url)
            try:
                req = urllib.request.Request(f"{gateway_url}/api/kernels/{cached_kid}", headers=headers)
                with _urlopen_gateway(req, timeout=http_timeout) as response:
                    json.loads(response.read().decode())
                    _kernels_by_run[rid] = cached_kid
                    kernel_id = cached_kid
                    logger.info("Reusing existing Jupyter kernel: %s", cached_kid)
                    return cached_kid
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                logger.warning("Cached Jupyter kernel %s is no longer available (%s); resetting.", cached_kid, e)
                _reset_cached_kernel(run_id=rid)

        logger.debug("Checking for active Jupyter kernels at %s...", gateway_url)
        # 2. Try to list existing kernels (only reuse when no explicit run_id isolation requested)
        if run_id is None and not _kernels_by_run:
            try:
                req = urllib.request.Request(f"{gateway_url}/api/kernels", headers=headers)
                with _urlopen_gateway(req, timeout=http_timeout) as response:
                    kernels = json.loads(response.read().decode())
                    if kernels:
                        kernel_id = kernels[0]['id']
                        _kernels_by_run[rid] = kernel_id
                        logger.info("Reusing existing Jupyter kernel: %s", kernel_id)
                        return kernel_id
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                logger.debug("Could not list Jupyter kernels (%s); will create a new kernel.", e)

        logger.info("Creating a new Jupyter kernel for run '%s'...", rid)
        # 3. Create new kernel if none exist
        req = urllib.request.Request(f"{gateway_url}/api/kernels", headers=headers, method="POST")
        try:
            with _urlopen_gateway(req, timeout=http_timeout) as response:
                kernel_info = json.loads(response.read().decode())
                new_kid = kernel_info['id']
                _kernels_by_run[rid] = new_kid
                kernel_id = new_kid
                logger.info("Successfully created new Jupyter kernel: %s (run=%s)", new_kid, rid)
                return new_kid
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            logger.error("Failed to connect to Jupyter Kernel Gateway: %s", e)
            raise ConnectionError(f"Failed to connect to Jupyter Kernel Gateway: {e}")

@tool(response_format="content_and_artifact")
def stateful_jupyter_exec(code_string: str) -> tuple[str, dict]:
    """
    Execute Python code in the stateful Docker container.
    Use this to run MNE-Python commands.
    Data loaded in previous turns remains in memory.
    Returns a ToolMessage JSON summary containing 'logs', boolean 'error', and 'image_count'
    while storing generated plot images and full logs in the message artifact for the UI and Critic.
    """
    logger.info("Received request to execute code in stateful Jupyter sandbox.")
    try:
        kid = get_or_create_kernel()
    except Exception as e:
        logger.error("Kernel lookup/creation failed: %s", e)
        err_logs = f"INFRASTRUCTURE ERROR (sandbox unavailable; do not retry code execution): {e}"
        return (
            json.dumps({
                "logs": err_logs,
                "error": True,
                "infra_error": True,
                "image_count": 0,
            }),
            {"images": [], "logs": err_logs},
        )
        
    ws_gateway_url = _get_ws_gateway_url()
    token = _get_jupyter_token()
    ws_url = f"{ws_gateway_url}/api/kernels/{kid}/channels"
    if token:
        ws_url += f"?token={token}"
        
    logger.debug("Connecting to WebSocket gateway at %s...", ws_gateway_url)
    try:
        # Set socket connection timeout to 60 seconds
        ws_kwargs = {"http_no_proxy": ["*"]} if _should_bypass_proxy(ws_url) else {}
        ws = websocket.create_connection(ws_url, timeout=60, **ws_kwargs)
    except Exception as e:
        logger.error("WebSocket connection failed: %s", e)
        _reset_cached_kernel()
        err_logs = f"INFRASTRUCTURE ERROR (sandbox WebSocket unavailable): WebSocket connection failed: {e}"
        return (
            json.dumps({
                "logs": err_logs,
                "error": True,
                "infra_error": True,
                "image_count": 0,
            }),
            {"images": [], "logs": err_logs},
        )
    
    outputs = []
    images = []
    error_occurred = False
    try:
        # Configure total execution timeout
        execution_timeout = config.get_val("sandbox.timeout", "SANDBOX_TIMEOUT")
        if execution_timeout is None:
            execution_timeout = 300.0
        else:
            try:
                execution_timeout = float(execution_timeout)
            except (TypeError, ValueError):
                execution_timeout = 300.0
                
        # Set short read timeout to prevent blocking indefinitely when receiving heartbeats/status messages
        ws.settimeout(5.0)
        
        msg_id = uuid.uuid4().hex
        msg = {
            "header": {
                "msg_id": msg_id,
                "username": "eeg_agent",
                "session": uuid.uuid4().hex,
                "msg_type": "execute_request",
                "version": "5.0"
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code_string,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False
            }
        }
        
        logger.debug("Sending execute request message (id: %s)...", msg_id)
        try:
            ws.send(json.dumps(msg))
        except Exception as e:
            logger.error("Jupyter sandbox send error: %s", e)
            _reset_cached_kernel()
            outputs.append(f"\nWebSocket Error: {e}")
            error_occurred = True
        
        got_execute_reply = False
        got_idle = False
        reply_received_at = None
        drain_timeout = 2.0

        if not error_occurred:
            logger.debug("Awaiting execution reply and outputs from kernel...")
            start_time = time.time()
            while True:
                try:
                    # Check if total execution time limit is exceeded
                    elapsed = time.time() - start_time
                    if elapsed > execution_timeout:
                        logger.error("Jupyter sandbox execution exceeded total timeout limit of %ss.", execution_timeout)
                        interrupt_kernel(kid)
                        outputs.append(f"\nExecution timed out (exceeded total limit of {execution_timeout}s).")
                        error_occurred = True
                        break

                    try:
                        rsp_raw = ws.recv()
                        rsp = json.loads(rsp_raw)
                    except websocket.WebSocketTimeoutException:
                        # If we already received execute_reply, only drain briefly for trailing iopub msgs
                        if got_execute_reply and reply_received_at is not None and (time.time() - reply_received_at) >= drain_timeout:
                            logger.warning("Timed out waiting for iopub idle after execute_reply; returning collected outputs.")
                            break
                        # Socket timed out but total execution limit not reached yet.
                        # Continue loop to check elapsed time and wait again.
                        continue

                    msg_type = rsp["header"]["msg_type"]
                    parent_id = rsp["parent_header"].get("msg_id")

                    if parent_id == msg_id:
                        if msg_type == "stream":
                            outputs.append(rsp["content"]["text"])
                        elif msg_type in ("display_data", "execute_result"):
                            data = rsp["content"]["data"]
                            if "text/plain" in data:
                                outputs.append(data["text/plain"])
                            if "image/png" in data:
                                images.append(data["image/png"])
                                logger.info("Received base64-encoded plot from sandbox.")
                        elif msg_type == "error":
                            traceback = "\n".join(rsp["content"]["traceback"])
                            outputs.append(traceback)
                            error_occurred = True
                            logger.warning("Code execution error received from Jupyter sandbox.")
                        elif msg_type == "status":
                            if rsp.get("content", {}).get("execution_state") == "idle":
                                got_idle = True
                        elif msg_type == "execute_reply":
                            if rsp["content"]["status"] == "error":
                                error_occurred = True
                            got_execute_reply = True
                            if reply_received_at is None:
                                reply_received_at = time.time()
                                if not got_idle:
                                    remaining = max(0.1, execution_timeout - (time.time() - start_time))
                                    ws.settimeout(min(drain_timeout, remaining))

                    if got_execute_reply and got_idle:
                        break

                    if got_execute_reply and reply_received_at is not None and (time.time() - reply_received_at) >= drain_timeout:
                        logger.warning("Timed out waiting for iopub idle after execute_reply; returning collected outputs.")
                        break
                except Exception as e:
                    logger.error("Jupyter sandbox communication error: %s", e)
                    outputs.append(f"\nWebSocket Error: {e}")
                    error_occurred = True
                    break
    finally:
        try:
            ws.close()
        except Exception:
            pass
    logger.info("Jupyter sandbox execution complete. Success=%s.", not error_occurred)

    clean_logs = _strip_ansi("".join(outputs))
    # Discard partial/blank inline figures emitted by failed execution cells
    kept_images = [] if error_occurred else images
    llm_logs = _truncate_llm_logs(clean_logs)

    response_obj = {
        "logs": llm_logs,
        "error": error_occurred,
        "image_count": len(kept_images),
    }
    artifact_obj = {
        "images": kept_images,
        "logs": clean_logs,
    }

    return json.dumps(response_obj), artifact_obj


def probe_sandbox_environment(force: bool = False) -> dict:
    """
    Probe the live Jupyter sandbox kernel once for installed package versions,
    MNE_DATA/fsaverage availability, FreeSurfer presence, CPU count, and cgroup RAM limit.
    Results are cached per active kernel_id.
    """
    global kernel_id
    with _KERNEL_LOCK:
        if not force and kernel_id and kernel_id in _sandbox_env_cache:
            return _sandbox_env_cache[kernel_id]

    from src.utils.sandbox_env import SANDBOX_PACKAGES

    pkg_list = list(SANDBOX_PACKAGES.keys())
    probe_code = (
        "import importlib.metadata, json, os\n"
        f"pkgs = {pkg_list!r}\n"
        "versions = {}\n"
        "for p in pkgs:\n"
        "    try:\n"
        "        versions[p] = importlib.metadata.version(p)\n"
        "    except Exception:\n"
        "        versions[p] = None\n"
        "mne_data = os.environ.get('MNE_DATA') or os.path.expanduser('~/mne_data')\n"
        "fsavg_dir = os.path.join(mne_data, 'MNE-fsaverage-data', 'fsaverage')\n"
        "mem_limit = None\n"
        "for path in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):\n"
        "    if os.path.exists(path):\n"
        "        try:\n"
        "            val = open(path).read().strip()\n"
        "            if val != 'max':\n"
        "                b = int(val)\n"
        "                if b < (1 << 50):\n"
        "                    mem_limit = f'{b / (1024**3):.1f} GiB'\n"
        "            break\n"
        "        except Exception:\n"
        "            pass\n"
        "print(json.dumps({\n"
        "    'packages': versions,\n"
        "    'mne_data': mne_data,\n"
        "    'fsaverage_cached': os.path.isdir(fsavg_dir),\n"
        "    'freesurfer_available': bool(os.environ.get('FREESURFER_HOME') and os.path.isdir(os.environ['FREESURFER_HOME'])),\n"
        "    'cpu_count': os.cpu_count(),\n"
        "    'memory_limit': mem_limit,\n"
        "    'mpl_backend': os.environ.get('MPLBACKEND'),\n"
        "}))\n"
    )

    try:
        raw = stateful_jupyter_exec.invoke(probe_code, config={"callbacks": []})
        res = json.loads(raw)
        if res.get("error"):
            return {"error": res.get("logs", "Probe execution failed")}
        info = json.loads(res.get("logs", "").strip().splitlines()[-1])
        with _KERNEL_LOCK:
            if kernel_id:
                _sandbox_env_cache[kernel_id] = info
        return info
    except Exception as e:
        logger.warning("Sandbox environment probe failed: %s", e)
        return {"error": str(e)}
