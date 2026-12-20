"""
Sandbox Verification Utility for EEG-ADK Multi-Agent System

This script verifies connection to the stateful Docker Jupyter Sandbox.
It executes a test snippet inside the container, imports the installed
EEG-related libraries (MNE-Python, MNE-Bids), and verifies
that host GPU acceleration is available inside the container via nvidia-smi.
"""

import sys
import os
import json

# Add the workspace root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv(override=True)

from src.tools.jupyter_exec import stateful_jupyter_exec, probe_sandbox_environment

def main():
    """
    Main execution routine for sandbox verification.

    Connects to the Jupyter kernel gateway, probes installed packages, MNE template
    caches, and container resource limits, and checks GPU availability via nvidia-smi.
    """
    print("Testing connection to Docker Jupyter Sandbox...")
    env_info = probe_sandbox_environment(force=True)
    if "error" in env_info:
        print("\n❌ Sandbox environment probe failed!")
        print(env_info["error"])
        sys.exit(1)

    print("\n--- Sandbox Environment Summary ---")
    print("CPU count:", env_info.get("cpu_count"))
    print("Cgroup memory limit:", env_info.get("memory_limit") or "unlimited / host")
    print("MNE_DATA:", env_info.get("mne_data"), "| fsaverage cached:", env_info.get("fsaverage_cached"))
    print("FreeSurfer mounted:", env_info.get("freesurfer_available"))
    print("MPLBACKEND:", env_info.get("mpl_backend"))
    print("Installed packages:")
    missing_required = []
    required_core = (
        "mne",
        "mne-bids",
        "mne-connectivity",
        "mne-icalabel",
        "onnxruntime",
        "autoreject",
        "pyprep",
        "specparam",
        "pingouin",
        "statsmodels",
        "pyxdf",
        "scipy",
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
    )
    pkg_map = env_info.get("packages") or {}
    for pkg, ver in pkg_map.items():
        print(f"  - {pkg}: {ver or 'MISSING'}")
    for req_pkg in required_core:
        alt_key = req_pkg.replace("-", "_")
        if not (pkg_map.get(req_pkg) or pkg_map.get(alt_key)):
            missing_required.append(req_pkg)
    if missing_required:
        print(f"\n⚠️ Missing required sandbox packages: {', '.join(missing_required)}")
        sys.exit(1)

    code = """
import sys
import mne

print("Python version:", sys.version)
print("MNE version:", mne.__version__)

# Verify GPU availability using nvidia-smi command inside container
import subprocess
try:
    smi_output = subprocess.check_output(['nvidia-smi']).decode()
    print("\\n--- nvidia-smi output ---")
    print(smi_output.strip())
    print("-------------------------\\n")
    print("GPU verification: SUCCESS")
except Exception as e:
    print("nvidia-smi not available:", str(e))
    print("GPU availability: not detected (CPU-only sandbox)")
"""
    result_str = stateful_jupyter_exec.invoke(code)
    try:
        result = json.loads(result_str)
        if result.get("error"):
            print("\n❌ Execution failed inside the container!")
            print("Logs:")
            print(result.get("logs"))
            sys.exit(1)
        else:
            print("\n✅ Sandbox verification succeeded!")
            print("Logs:")
            print(result.get("logs"))
            sys.exit(0)
    except Exception as e:
        print("\n❌ Failed to parse response from sandbox:", e)
        print("Raw response:", result_str)
        sys.exit(1)

if __name__ == "__main__":
    main()
