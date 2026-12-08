"""Tests for src.utils.sandbox_env — shared sandbox capabilities & limits manifest."""

from src.utils.sandbox_env import (
    SANDBOX_PACKAGES,
    build_sandbox_capabilities_prompt,
    get_allowed_library_summary,
    get_sandbox_limits,
)


def test_sandbox_packages_include_source_space_and_bids_stack():
    expected = {
        "mne",
        "mne-bids",
        "mne-connectivity",
        "mne-bids-pipeline",
        "nibabel",
        "pooch",
        "h5io",
        "edfio",
        "nilearn",
        "scipy",
        "scikit-learn",
        "pandas",
        "numpy",
        "matplotlib",
    }
    assert expected.issubset(set(SANDBOX_PACKAGES.keys()))
    summary = get_allowed_library_summary()
    for pkg in expected:
        assert pkg in summary


def test_get_sandbox_limits_defaults_and_env_overrides(monkeypatch):
    defaults = get_sandbox_limits()
    assert defaults["memory_limit"] == "24g"
    assert defaults["timeout"] == 300
    assert defaults["backend_memory_limit"] == "8g"

    monkeypatch.setenv("SANDBOX_MEMORY_LIMIT", "32g")
    monkeypatch.setenv("SANDBOX_TIMEOUT", "600")
    monkeypatch.setenv("BACKEND_MEMORY_LIMIT", "12g")
    overridden = get_sandbox_limits()
    assert overridden["memory_limit"] == "32g"
    assert overridden["timeout"] == 600
    assert overridden["backend_memory_limit"] == "12g"


def test_build_sandbox_capabilities_prompt_contents():
    prompt = build_sandbox_capabilities_prompt(
        role="executor",
        thread_id="run_test_123",
        runtime_info={"memory_limit": "24.0 GiB", "freesurfer_available": False},
    )
    assert "mne-bids-pipeline" in prompt
    assert "pooch" in prompt
    assert "nibabel" in prompt
    assert "fetch_fsaverage" in prompt
    assert "MPLBACKEND=Agg" in prompt
    assert "100-150" in prompt
    assert "24g configured (live cgroup: 24.0 GiB)" in prompt
    assert "300s" in prompt
    assert "/output/run_test_123/" in prompt
