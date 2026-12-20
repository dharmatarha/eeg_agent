"""
Single-source-of-truth manifest for the Docker Jupyter sandbox capabilities,
pre-installed neuroimaging libraries, filesystem mounts, and resource limits.

Shared across Planner, Executor, Critic, and sandbox verification scripts to
prevent prompt/image drift.
"""

from typing import Optional
from src import config


SANDBOX_PACKAGES: dict[str, str] = {
    "mne": "core EEG/MEG preprocessing, epoching, time-frequency, and source estimation",
    "mne-bids": "BIDS paths, sidecars, and dataset reading (`mne_bids`)",
    "mne-connectivity": "spectral and time-domain connectivity (`mne_connectivity`)",
    "mne-bids-pipeline": "standardized BIDS batch processing pipelines (`mne_bids_pipeline`)",
    "mne-icalabel": "automated ICA component classification (`mne_icalabel`, backed by `onnxruntime`)",
    "onnxruntime": "CPU ONNX inference backend required by `mne-icalabel`",
    "autoreject": "automated epoch-level artifact repair and rejection thresholds (`autoreject`)",
    "pyprep": "PREP noisy-channel detection and robust average referencing (`pyprep`)",
    "specparam": "aperiodic (1/f) and periodic PSD parameterization (`specparam`)",
    "pingouin": "statistical tests including RM-ANOVA, effect sizes, and FDR (`pingouin`)",
    "statsmodels": "linear mixed models (LMM), OLS, and multiple-comparison corrections (`statsmodels`)",
    "pyxdf": "Lab Streaming Layer `.xdf` recording import (`pyxdf`)",
    "pyriemann": "Riemannian geometry covariance decoding/classification (`pyriemann`)",
    "nibabel": "neuroimaging MRI/surface NIfTI & GIFTI I/O",
    "pooch": "dataset & template fetching (required by `mne.datasets.fetch_fsaverage`)",
    "h5io": "HDF5 serialization for MNE objects",
    "h5py": "HDF5 dataset reading/writing",
    "pymatreader": "MATLAB v7.3/EEGLAB `.set` file import",
    "pyedflib": "EDF/BDF/EDF+ reading and writing",
    "edfio": "fast EDF/EDF+ reading and writing",
    "nilearn": "2D glass-brain / statistical brain visualization (`nilearn.plotting`)",
    "openpyxl": "Excel `.xlsx` table export",
    "scipy": "signal processing, filtering, and statistical testing",
    "numpy": "array computation",
    "pandas": "tabular data & summary statistics",
    "scikit-learn": "decoding, MVPA, and cross-validation (`sklearn`)",
    "matplotlib": "headless 2D plotting (`MPLBACKEND=Agg`)",
    "seaborn": "statistical 2D plotting built on Matplotlib",
}


def get_static_sandbox_capabilities() -> dict:
    """Return a static provenance manifest when live sandbox probing is disabled."""
    limits = get_sandbox_limits()
    return {
        "source": "static_manifest",
        "memory_limit": limits["memory_limit"],
        "timeout": limits["timeout"],
        "mne_data": limits["mne_data_dir"],
        "mpl_backend": "Agg",
        "packages": {pkg: "pinned_manifest" for pkg in SANDBOX_PACKAGES},
    }


def get_sandbox_limits() -> dict:
    """Return sandbox and backend resource limits from config / environment."""
    raw_timeout = config.get_val("sandbox.timeout", "SANDBOX_TIMEOUT")
    try:
        timeout = int(float(raw_timeout)) if raw_timeout is not None else 300
    except (TypeError, ValueError):
        timeout = 300

    memory_limit = str(
        config.get_val("sandbox.memory_limit", "SANDBOX_MEMORY_LIMIT") or "24g"
    )
    backend_memory_limit = str(
        config.get_val("sandbox.backend_memory_limit", "BACKEND_MEMORY_LIMIT") or "8g"
    )
    return {
        "memory_limit": memory_limit,
        "timeout": timeout,
        "backend_memory_limit": backend_memory_limit,
        "mne_data_dir": "/opt/mne_data",
    }


def get_allowed_library_summary() -> str:
    """Return a comma-separated list of pre-installed sandbox libraries."""
    return ", ".join(SANDBOX_PACKAGES.keys())


def build_sandbox_capabilities_prompt(
    role: str,
    thread_id: Optional[str] = None,
    runtime_info: Optional[dict] = None,
) -> str:
    """
    Build a consistent sandbox capabilities, filesystem, plotting, and resource-limit
    prompt block for the Planner or Executor agent.
    """
    limits = get_sandbox_limits()
    output_path = f"/output/{thread_id}" if thread_id else "/output"

    live_mem = (runtime_info or {}).get("memory_limit")
    mem_str = (
        f"{limits['memory_limit']} configured (live cgroup: {live_mem})"
        if live_mem
        else limits["memory_limit"]
    )
    fs_status = (
        "present"
        if (runtime_info or {}).get("freesurfer_available")
        else "NOT installed by default (unless mounted via docker-compose.freesurfer.yml)"
    )

    pkg_lines = "\n".join(
        f"  * `{pkg}` — {desc}" for pkg, desc in SANDBOX_PACKAGES.items()
    )

    if role == "planner":
        role_header = "SANDBOX ENVIRONMENT & RESOURCE CONSTRAINTS (PLANNER):"
        workflow_note = (
            "- Design the plan around ONLY the pre-installed packages and mounts below.\n"
            f"- Because each sandbox execution cell has a hard {limits['timeout']}s timeout, "
            "structure large multi-subject or source-space plans so they process/save subjects "
            f"incrementally to `{output_path}/` across manageable steps rather than one giant cell."
        )
    else:
        role_header = "SANDBOX ENVIRONMENT, TOOLS & RESOURCE CONSTRAINTS:"
        workflow_note = (
            f"- Each `stateful_jupyter_exec` call has a hard {limits['timeout']}s execution timeout: "
            "for multi-subject or source-space loops, split work across multiple cells (or batch "
            f"subjects) and save intermediate `.fif`/`.npz`/`.csv` outputs to `{output_path}/` so "
            "progress is preserved and variables are freed between iterations."
        )

    return f"""{role_header}
- Pre-installed Python Packages:
{pkg_lines}
- Source-Space & FreeSurfer Support:
  * Template brain (`fsaverage` BEM, `ico-5` source space, labels, `fsaverage` trans) is pre-cached at `MNE_DATA={limits['mne_data_dir']}` and accessed via `mne.datasets.fetch_fsaverage()` without requiring FreeSurfer binaries.
  * Full FreeSurfer (`recon-all`): {fs_status}. Do NOT assume `recon-all` is available unless individual T1 MRIs and an external FreeSurfer mount are explicitly confirmed.
- Container Filesystem Mounts:
  * `/mnt/data/` — read-only raw EEG / BIDS datasets.
  * `/mnt/derivatives/<ref_run_id>/` — read-only outputs from parent reference runs (populated during `followup_derivatives` runs).
  * `{output_path}/` — read-write output directory for plots, CSVs (including `qc_summary.csv`), and intermediate `.fif`/`.npz` files.
- Headless Plotting & Backend Safety:
  * `MPLBACKEND=Agg` is active (no X11/Qt/VTK GUI display). Use 2D Matplotlib or `nilearn.plotting` projections and call `plt.show()` (at moderate DPI, e.g. 100-150) rather than interactive 3D Qt/PyVista windows (`stc.plot(...)`).
  * Keep `stdout` concise (print shapes, summary stats, and statuses; never dump raw arrays or full matrices), because full logs and Base64 plots are stored in the `{limits['backend_memory_limit']}` backend and SQLite checkpoints.
- Memory & Timeout Limits:
  * Sandbox container RAM ceiling: `{mem_str}` (enforced with `MNE_MEMMAP_MIN_SIZE=10M` and `preload=False`).
  * Per-cell execution timeout: `{limits['timeout']}s`.
{workflow_note}"""
