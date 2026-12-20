"""
Tests for src.web.finalize — the shared post-processing / output generation logic.
"""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.web.finalize import (
    AUDIT_APPENDIX_MARKER,
    finalize_run,
    generate_run_summary,
    build_fallback_summary,
    split_report_sections,
)


@pytest.fixture
def mock_app_and_state():
    """Create a mock graph app with realistic state data."""
    state_values = {
        "user_directive": "Perform ERP analysis on auditory oddball data",
        "data_path": "/mnt/data/sample.fif",
        "raw_metadata": json.dumps({"n_channels": 64, "sfreq": 256}),
        "analysis_plan": "## Plan\n1. Load data\n2. Filter\n3. Epoch\n4. Average",
        "execution_logs": ["Loaded data successfully", "Applied bandpass filter"],
        "generated_plots": [],  # No plots by default
        "error_count": 0,
        "critic_feedback": "APPROVE: Analysis looks correct. Methods section follows.",
        "is_approved": True,
        "rag_history": [
            {
                "query": "N400 ERP filter settings",
                "paradigm": "ERP",
                "target": "methods",
                "results": "Use 0.1-30 Hz bandpass filter.",
            }
        ],
        "executed_code_blocks": [
            {
                "code": "import mne\nraw = mne.io.read_raw_fif('/mnt/data/sample.fif', preload=False)",
                "logs": "Reading raw data...\nReady.",
                "error": False,
            },
            {
                "code": "raw.filter(0.1, 30)",
                "logs": "Filtering...\nDone.",
                "error": False,
            },
        ],
    }

    mock_state = MagicMock()
    mock_state.values = state_values

    mock_app = MagicMock()
    mock_app.get_state.return_value = mock_state

    return mock_app, state_values


class TestFinalizeRun:
    """Tests for the finalize_run function."""

    def test_creates_output_directory(self, mock_app_and_state, tmp_path):
        """finalize_run creates the output directory structure."""
        app, _ = mock_app_and_state
        config = {"configurable": {"thread_id": "test_run_001"}}

        result = finalize_run(
            app, config, "test_run_001", "Test directive", output_base_dir=str(tmp_path)
        )

        assert os.path.isdir(result["output_dir"])
        assert result["output_dir"] == str(tmp_path / "test_run_001")

    def test_generates_report(self, mock_app_and_state, tmp_path):
        """finalize_run generates a final_report.md with all sections."""
        app, _ = mock_app_and_state
        config = {"configurable": {"thread_id": "test_run_002"}}

        result = finalize_run(
            app, config, "test_run_002", "ERP analysis", output_base_dir=str(tmp_path)
        )

        assert os.path.exists(result["report_path"])

        with open(result["report_path"], "r") as f:
            content = f.read()

        # Check reader-first report sections
        assert "# Final Analysis Report - Session `test_run_002`" in content
        assert "## Executive Summary" in content
        assert "## Methods, Results & Quality Assurance" in content
        assert "APPROVE" in content
        assert AUDIT_APPENDIX_MARKER in content
        assert "## Detailed Audit & Provenance" in content
        assert "ERP analysis" in content  # directive
        assert "### 2. Analysis Plan Executed" in content
        assert "### 3. RAG Retrieval Audit Log" in content
        assert "N400 ERP filter settings" in content  # RAG query
        assert "### 4. Code Execution Trace" in content
        assert "import mne" in content  # code block

        # Primary summary/results must appear before the audit appendix
        assert content.index("## Executive Summary") < content.index(AUDIT_APPENDIX_MARKER)
        assert content.index("## Methods, Results & Quality Assurance") < content.index(
            AUDIT_APPENDIX_MARKER
        )

    def test_generates_pipeline_script(self, mock_app_and_state, tmp_path):
        """finalize_run compiles successful code blocks into analysis_pipeline.py."""
        app, _ = mock_app_and_state
        config = {"configurable": {"thread_id": "test_run_003"}}

        result = finalize_run(
            app, config, "test_run_003", "Test", output_base_dir=str(tmp_path)
        )

        assert result["pipeline_path"] is not None
        assert os.path.exists(result["pipeline_path"])

        with open(result["pipeline_path"], "r") as f:
            content = f.read()

        assert "#!/usr/bin/env python" in content
        assert "import mne" in content
        assert "MNE_MEMMAP_MIN_SIZE" in content
        assert "Code Block 1" in content
        assert "Code Block 2" in content

    def test_skips_failed_code_blocks_in_pipeline(self, mock_app_and_state, tmp_path):
        """Failed code blocks are NOT included in analysis_pipeline.py."""
        app, state = mock_app_and_state
        state["executed_code_blocks"].append(
            {"code": "broken_code()", "logs": "NameError", "error": True}
        )
        config = {"configurable": {"thread_id": "test_run_004"}}

        result = finalize_run(
            app, config, "test_run_004", "Test", output_base_dir=str(tmp_path)
        )

        with open(result["pipeline_path"], "r") as f:
            content = f.read()

        assert "broken_code()" not in content

    def test_no_pipeline_when_no_successful_code(self, mock_app_and_state, tmp_path):
        """If all code blocks failed, no pipeline script is generated."""
        app, state = mock_app_and_state
        state["executed_code_blocks"] = [
            {"code": "fail()", "logs": "Error", "error": True}
        ]
        config = {"configurable": {"thread_id": "test_run_005"}}

        result = finalize_run(
            app, config, "test_run_005", "Test", output_base_dir=str(tmp_path)
        )

        assert result["pipeline_path"] is None

    def test_generates_run_memory(self, mock_app_and_state, tmp_path):
        """finalize_run saves a valid run_memory.json."""
        app, _ = mock_app_and_state
        config = {"configurable": {"thread_id": "test_run_006"}}

        result = finalize_run(
            app, config, "test_run_006", "Memory test", output_base_dir=str(tmp_path)
        )

        assert os.path.exists(result["memory_path"])

        with open(result["memory_path"], "r") as f:
            memory = json.load(f)

        assert memory["thread_id"] == "test_run_006"
        assert memory["user_directive"] == "Memory test"
        assert memory["is_approved"] is True
        assert memory["error_count"] == 0
        assert "report" in memory["artifacts"]
        assert memory["artifacts"]["pipeline_script"] is not None

    def test_saves_plots_to_disk(self, mock_app_and_state, tmp_path):
        """finalize_run decodes and saves base64 plot images."""
        import base64

        app, state = mock_app_and_state
        # Create a minimal valid PNG (1x1 pixel)
        # This is the smallest valid PNG file
        tiny_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
            b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00"
            b"\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00"
            b"\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        state["generated_plots"] = [base64.b64encode(tiny_png).decode()]
        config = {"configurable": {"thread_id": "test_run_007"}}

        result = finalize_run(
            app, config, "test_run_007", "Plot test", output_base_dir=str(tmp_path)
        )

        assert len(result["plot_files"]) == 1
        assert result["plot_files"][0] == "plot_1.png"
        assert os.path.exists(os.path.join(result["output_dir"], "plot_1.png"))

    def test_report_includes_plot_references(self, mock_app_and_state, tmp_path):
        """When plots exist, the report includes image references."""
        import base64

        app, state = mock_app_and_state
        tiny_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50  # Not a real PNG but will decode
        state["generated_plots"] = [base64.b64encode(tiny_png).decode()]
        config = {"configurable": {"thread_id": "test_run_008"}}

        result = finalize_run(
            app, config, "test_run_008", "Test", output_base_dir=str(tmp_path)
        )

        with open(result["report_path"], "r") as f:
            content = f.read()

        assert "## Visual Artifacts" in content
        assert "![plot_1.png]" in content
        assert content.index("## Visual Artifacts") < content.index(AUDIT_APPENDIX_MARKER)

    def test_handles_empty_state(self, tmp_path):
        """finalize_run handles a minimal/empty state without crashing."""
        state_values = {
            "raw_metadata": "{}",
            "analysis_plan": "",
            "execution_logs": [],
            "generated_plots": [],
            "error_count": 0,
            "critic_feedback": "",
            "is_approved": False,
            "rag_history": [],
            "executed_code_blocks": [],
            "data_path": "/mnt/data/test",
        }

        mock_state = MagicMock()
        mock_state.values = state_values
        mock_app = MagicMock()
        mock_app.get_state.return_value = mock_state
        config = {"configurable": {"thread_id": "test_run_009"}}

        result = finalize_run(
            mock_app, config, "test_run_009", "", output_base_dir=str(tmp_path)
        )

        assert os.path.exists(result["report_path"])
        assert result["pipeline_path"] is None
        assert result["plot_files"] == []

    def test_persists_name_and_fallback_summary(self, mock_app_and_state, tmp_path):
        """finalize_run saves name and auto-generated summary into run_memory.json."""
        app, _ = mock_app_and_state
        config = {"configurable": {"thread_id": "test_run_010"}}

        result = finalize_run(
            app,
            config,
            "test_run_010",
            "ERP analysis",
            output_base_dir=str(tmp_path),
            run_name="erp-n400-run",
        )

        assert result["name"] == "erp-n400-run"
        assert "sample.fif" in result["summary"]
        with open(result["memory_path"], "r") as f:
            memory = json.load(f)
        assert memory["name"] == "erp-n400-run"
        assert memory["summary"] == result["summary"]

    def test_generate_run_summary_with_mock_llm_and_fallback(self):
        """generate_run_summary uses LLM output when available and falls back on error."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content="Concise LLM summary of ERP run.")
        with patch("src.agents.llm_factory.get_llm", return_value=mock_llm):
            res = generate_run_summary(
                "ERP", "/mnt/data/a.fif", "Plan", "APPROVE", True, 2, 1, use_llm=True
            )
        assert res == "Concise LLM summary of ERP run."

        with patch("src.agents.llm_factory.get_llm", side_effect=RuntimeError("API down")):
            fallback = generate_run_summary(
                "ERP", "/mnt/data/a.fif", "Plan", "APPROVE", True, 2, 1, use_llm=True
            )
        assert fallback == build_fallback_summary("ERP", "/mnt/data/a.fif", True, 2, 1, "APPROVE")

    def test_split_report_sections_new_legacy_and_plain(self, mock_app_and_state, tmp_path):
        """split_report_sections handles reader-first, legacy, and plain markdown."""
        app, _ = mock_app_and_state
        config = {"configurable": {"thread_id": "test_run_011"}}
        result = finalize_run(
            app, config, "test_run_011", "Split test", output_base_dir=str(tmp_path)
        )
        with open(result["report_path"], "r") as f:
            new_md = f.read()

        primary, audit = split_report_sections(new_md)
        assert "## Executive Summary" in primary
        assert "## Methods, Results & Quality Assurance" in primary
        assert "RAG Retrieval Audit Log" not in primary
        assert "## Detailed Audit & Provenance" in audit
        assert "N400 ERP filter settings" in audit
        assert "<details>" not in audit

        legacy_md = (
            "# Final Analysis Report - Session `legacy_1`\n\n"
            "## 1. User Directive & Raw Metadata\nDirective: Test\n\n"
            "## 2. Plan Executed\nStep 1\n\n"
            "## 3. RAG Retrieval Audit Log\n<details>\n<summary>Ref</summary>\nChunk A\n</details>\n\n"
            "## 4. Code Execution Trace\n`print(1)`\n\n"
            "## 5. Critic Feedback & Quality Assurance\nAPPROVE\n\n"
            "## 6. Visual Artifacts\n![plot_1.png](plot_1.png)\n"
        )
        leg_primary, leg_audit = split_report_sections(legacy_md, summary="Short summary.")
        assert "## Executive Summary\nShort summary." in leg_primary
        assert "## 5. Critic Feedback & Quality Assurance" in leg_primary
        assert "![plot_1.png](plot_1.png)" in leg_primary
        assert "Directive: Test" not in leg_primary
        assert "## Detailed Audit & Provenance" in leg_audit
        assert "Chunk A" in leg_audit
        assert "<details>" not in leg_audit

        plain_primary, plain_audit = split_report_sections("# Plain Report\nJust text.")
        assert plain_primary == "# Plain Report\nJust text."
        assert plain_audit == ""

    def test_persists_iteration_tags_and_retry_count(self, mock_app_and_state, tmp_path):
        """finalize_run records retry_count in run_memory and iteration labels in script/report."""
        app, state = mock_app_and_state
        state["retry_count"] = 1
        state["executed_code_blocks"][0]["iteration"] = 1
        state["executed_code_blocks"][1]["iteration"] = 2
        config = {"configurable": {"thread_id": "test_run_012"}}

        result = finalize_run(
            app, config, "test_run_012", "Retry trace", output_base_dir=str(tmp_path)
        )
        with open(result["pipeline_path"], "r") as f:
            pipeline_txt = f.read()
        with open(result["report_path"], "r") as f:
            report_txt = f.read()
        with open(result["memory_path"], "r") as f:
            memory = json.load(f)

        assert "# --- Iteration 1, Code Block 1 ---" in pipeline_txt
        assert "# --- Iteration 2, Code Block 2 ---" in pipeline_txt
        assert "#### Block 1 [Iteration 1]" in report_txt
        assert "#### Block 2 [Iteration 2]" in report_txt
        assert memory["retry_count"] == 1
        assert memory["code_block_count"] == 2

    def test_dedupes_consecutive_identical_code_and_strips_plot_prefix(self, mock_app_and_state, tmp_path):
        """Consecutive identical blocks are deduplicated and data-URI plot prefixes are stripped."""
        import base64

        app, state = mock_app_and_state
        tiny_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
            b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00"
            b"\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00"
            b"\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        state["generated_plots"] = ["data:image/png;base64," + base64.b64encode(tiny_png).decode()]
        state["executed_code_blocks"] = [
            {"code": "x = 1", "logs": "ok", "error": False, "iteration": 1},
            {"code": "x = 1", "logs": "ok", "error": False, "iteration": 2},
        ]
        config = {"configurable": {"thread_id": "test_run_013"}}

        result = finalize_run(
            app, config, "test_run_013", "Dedupe test", output_base_dir=str(tmp_path)
        )
        with open(result["pipeline_path"], "r", encoding="utf-8") as f:
            pipeline_txt = f.read()
        with open(result["memory_path"], "r", encoding="utf-8") as f:
            memory = json.load(f)

        assert pipeline_txt.count("x = 1") == 1
        assert memory["code_block_count"] == 1
        assert result["plot_files"] == ["plot_1.png"]
        assert os.path.getsize(os.path.join(result["output_dir"], "plot_1.png")) == len(tiny_png)

    def test_sweeps_disk_saved_plots_when_generated_plots_empty(self, mock_app_and_state, tmp_path):
        """Disk-saved PNGs in output/<run_id>/ are included in plot_files and run_memory.json."""
        app, state = mock_app_and_state
        state["generated_plots"] = []
        run_id = "test_run_sweep_014"
        run_out = tmp_path / run_id
        run_out.mkdir()
        (run_out / "sub-001_psd.png").write_bytes(b"\x89PNGpsd")
        (run_out / "sub-001_wpli.png").write_bytes(b"\x89PNGwpli")

        result = finalize_run(
            app,
            {"configurable": {"thread_id": run_id}},
            run_id,
            "Disk plot sweep test",
            output_base_dir=str(tmp_path),
        )
        with open(result["memory_path"], "r", encoding="utf-8") as f:
            mem = json.load(f)

        assert result["plot_files"] == ["sub-001_psd.png", "sub-001_wpli.png"]
        assert mem["artifacts"]["plots"] == [
            f"output/{run_id}/sub-001_psd.png",
            f"output/{run_id}/sub-001_wpli.png",
        ]

    def test_build_fallback_summary_contains_no_markdown_backticks(self):
        """Fallback summary stays plain text without literal markdown backticks."""
        summary = build_fallback_summary("PSD", "/mnt/data/ds004408", None, 3, 2)
        assert "`" not in summary
        assert "Analysis on ds004408" in summary

    def test_finalize_escapes_docstring_and_markdown_fences_and_strips_ansi(self, mock_app_and_state, tmp_path):
        """Generated script compiles even with triple quotes in directive, and report fences/ANSI are clean."""
        app, state = mock_app_and_state
        state["executed_code_blocks"] = [
            {
                "code": 'md = """\n```python\nprint(1)\n```\n"""',
                "logs": "\x1b[31mError line\x1b[0m\n```fence```\n",
                "error": False,
                "iteration": 1,
            }
        ]
        result = finalize_run(
            app,
            {"configurable": {"thread_id": "test_run_escape_015"}},
            "test_run_escape_015",
            'Analyze """triple quotes""" safely\\',
            output_base_dir=str(tmp_path),
        )
        with open(result["pipeline_path"], "r", encoding="utf-8") as f_py:
            pipeline_src = f_py.read()
        compile(pipeline_src, result["pipeline_path"], "exec")

        with open(result["report_path"], "r", encoding="utf-8") as f_rep:
            report_md = f_rep.read()
        assert "\x1b" not in report_md
        assert "````" in report_md

    def test_extract_methodology_metadata_heuristic_and_llm_merge(self):
        """Heuristic extraction captures MNE parameters and merges non-null LLM refinements cleanly."""
        from src.web.finalize import extract_methodology_metadata

        code = [
            "import mne\nimport mne_bids\nimport mne_connectivity\nimport numpy as np\n"
            "raw.resample(250)\n"
            "raw.filter(l_freq=0.5, h_freq=40.0, fir_design='firwin')\n"
            "raw.notch_filter([50.0, 60.0])\n"
            "raw.set_montage('biosemi128')\n"
            "raw.interpolate_bads(reset_bads=True)\n"
            "raw.set_eeg_reference('average', projection=False)\n"
            "spec = raw.compute_psd(method='welch', fmin=0.5, fmax=40.0, n_fft=1024)\n"
            "epochs = mne.make_fixed_length_epochs(raw, duration=5.0, preload=True)\n"
            "con = mne_connectivity.spectral_connectivity_epochs(epochs, method='imcoh', mode='multitaper', fmin=8.0, fmax=12.0, faverage=True)\n"
        ]
        heur = extract_methodology_metadata("Compute alpha connectivity", code, use_llm=False)
        assert heur["schema_version"] == 2
        assert heur["paradigm"] == "connectivity"
        assert heur["preprocessing"]["resample_hz"] == 250.0
        assert heur["preprocessing"]["bandpass_hz"] == [0.5, 40.0]
        assert heur["preprocessing"]["fir_design"] == "firwin"
        assert heur["preprocessing"]["notch_hz"] == [50.0, 60.0]
        assert heur["preprocessing"]["montage"] == "biosemi128"
        assert heur["preprocessing"]["reference"] == "average"
        assert heur["preprocessing"]["bad_channels_handling"] == "interpolate_bads"
        assert heur["epoching"]["mode"] == "fixed_length"
        assert heur["epoching"]["duration_sec"] == 5.0
        assert heur["spectral"] == {"method": "welch", "fmin_hz": 0.5, "fmax_hz": 40.0, "n_fft": 1024, "bands_hz": None}
        assert heur["connectivity"] == {"method": "imcoh", "mode": "multitaper", "fmin_hz": 8.0, "fmax_hz": 12.0, "faverage": True}
        assert set(["mne", "mne-bids", "mne-connectivity", "numpy"]).issubset(set(heur["libraries"]))

        # LLM refinement merges non-null fields without wiping heuristic values on null fields
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(
            content='```json\n{"schema_version": 99, "preprocessing": {"bandpass_hz": null, "ica": {"enabled": false}}, "notes": "Alpha imcoh pipeline"}\n```'
        )
        with patch("src.agents.llm_factory.get_llm", return_value=mock_llm):
            merged = extract_methodology_metadata("Plan", code, use_llm=True)
        assert merged["schema_version"] == 2
        assert merged["preprocessing"]["bandpass_hz"] == [0.5, 40.0]
        assert merged["notes"] == "Alpha imcoh pipeline"

        # Invalid/failed LLM output falls back cleanly to heuristic baseline
        with patch("src.agents.llm_factory.get_llm", side_effect=RuntimeError("offline")):
            fallback = extract_methodology_metadata("Plan", code, use_llm=True)
        assert fallback == heur

    def test_finalize_persists_structured_methodology_and_reuse_mode(self, mock_app_and_state, tmp_path):
        """finalize_run writes structured methodology and reuse_mode into run_memory.json."""
        from src.web.finalize import extract_methodology_metadata

        app, state = mock_app_and_state
        state["reuse_mode"] = "strict_replicate"
        state["executed_code_blocks"] = [
            {"code": "import mne\nraw.filter(1.0, 30.0)", "logs": "ok", "error": False, "iteration": 1}
        ]
        result = finalize_run(
            app,
            {"configurable": {"thread_id": "test_run_method_016"}},
            "test_run_method_016",
            "Replicate filter",
            output_base_dir=str(tmp_path),
        )
        with open(result["memory_path"], "r", encoding="utf-8") as f:
            mem = json.load(f)
        assert mem["reuse_mode"] == "strict_replicate"
        assert mem["methodology"]["preprocessing"]["bandpass_hz"] == [1.0, 30.0]
        assert result["methodology"]["preprocessing"]["bandpass_hz"] == [1.0, 30.0]

        # Verify variable-based set_montage, psd_array_welch, and list fmin/fmax edge cases
        edge_code = [
            "montage = mne.channels.make_standard_montage('standard_1020')\n"
            "raw.set_montage(montage, on_missing='ignore')\n"
            "psds, freqs = mne.time_frequency.psd_array_welch(data, sfreq=250.0, fmin=1.0, fmax=35.0, n_fft=512)\n"
            "con = mne_connectivity.spectral_connectivity_epochs(epochs, method='wpli', fmin=[8.0], fmax=[12.0])\n"
        ]
        edge_method = extract_methodology_metadata("Edge case check", edge_code, use_llm=False)
        assert edge_method["preprocessing"]["montage"] == "standard_1020"
        assert edge_method["spectral"] == {"method": "welch", "fmin_hz": 1.0, "fmax_hz": 35.0, "n_fft": 512, "bands_hz": None}
        assert edge_method["connectivity"]["method"] == "wpli"
        assert edge_method["connectivity"]["fmin_hz"] == 8.0
        assert edge_method["connectivity"]["fmax_hz"] == 12.0

    def test_extract_methodology_ignores_comments_parses_multi_imports_and_resists_llm_corruption(self):
        """Commented calls don't pollute params, multi-imports work, and prose/empty LLM outputs preserve baseline."""
        from src.web.finalize import extract_methodology_metadata

        code = [
            "import numpy as np, pandas as pd\n"
            "from mne.preprocessing import ICA\n"
            "# don't run raw.filter(1.0, 100.0) or raw.set_montage('bad_montage')\n"
            "raw.filter(0.5, 30.0)\n"
            "raw.set_montage('easycap-M1')\n"
            "raw.set_eeg_reference()\n"
            "epochs = mne.Epochs(raw, events, tmin=-0.2, tmax=0.8, baseline=(None, 0), reject=dict(eeg=150e-6))\n"
            "ica = ICA(n_components=20, method='fastica')\n"
        ]
        heur = extract_methodology_metadata("ERP analysis", code, use_llm=False)
        assert heur["preprocessing"]["bandpass_hz"] == [0.5, 30.0]
        assert heur["preprocessing"]["montage"] == "easycap-M1"
        assert heur["preprocessing"]["reference"] == "average"
        assert heur["preprocessing"]["ica"]["enabled"] is True
        assert heur["preprocessing"]["ica"]["n_components"] == 20
        assert heur["epoching"]["mode"] == "event_locked"
        assert heur["epoching"]["tmin_sec"] == -0.2
        assert heur["epoching"]["tmax_sec"] == 0.8
        assert heur["epoching"]["baseline"] == [None, 0]
        assert heur["epoching"]["reject_criteria"] == "dict(eeg=150e-6)"
        assert set(["mne", "numpy", "pandas"]).issubset(set(heur["libraries"]))

        # LLM prose-wrapped JSON with hallucinated key, empty montage string, empty libraries, bands_hz, and false ica.enabled
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(
            content=(
                "Here is the extracted JSON:\n"
                '{"unexpected_key": 123, "preprocessing": {"montage": "  ", "ica": {"enabled": false}}, '
                '"spectral": {"bands_hz": {"alpha": [8.0, 12.0]}}, "libraries": [], "notes": "ERP pipeline"}'
            )
        )
        with patch("src.agents.llm_factory.get_llm", return_value=mock_llm):
            merged = extract_methodology_metadata("ERP", code, use_llm=True)
        assert "unexpected_key" not in merged
        assert merged["preprocessing"]["montage"] == "easycap-M1"
        assert merged["preprocessing"]["ica"]["enabled"] is True
        assert merged["spectral"]["bands_hz"] == {"alpha": [8.0, 12.0]}
        assert set(["mne", "numpy", "pandas"]).issubset(set(merged["libraries"]))
        assert merged["notes"] == "ERP pipeline"

    def test_finalize_persists_reference_lineage_and_preserves_template(self, mock_app_and_state, tmp_path):
        """finalize_run extracts reference_run_id/reference_run_ids and preserves existing is_template."""
        app, state = mock_app_and_state
        run_id = "test_run_lineage_017"
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        (run_dir / "run_memory.json").write_text(json.dumps({"is_template": True}))
        state["reference_run"] = [
            {"thread_id": "ref_1", "name": "sop-1"},
            {"thread_id": "ref_2", "name": "sop-2"},
        ]

        res = finalize_run(app, {"configurable": {"thread_id": run_id}}, run_id, "Lineage test", output_base_dir=str(tmp_path))
        with open(res["memory_path"], "r", encoding="utf-8") as f:
            mem = json.load(f)
        assert res["reference_run_id"] == "ref_1"
        assert res["reference_run_ids"] == ["ref_1", "ref_2"]
        assert mem["reference_run_id"] == "ref_1"
        assert mem["reference_run_ids"] == ["ref_1", "ref_2"]
        assert mem["is_template"] is True

    def test_finalize_writes_valid_nbformat_45_notebook(self, mock_app_and_state, tmp_path):
        """finalize_run writes a valid nbformat 4.5 analysis_notebook.ipynb and indexes it."""
        app, _ = mock_app_and_state
        run_id = "test_run_nb_018"
        res = finalize_run(
            app,
            {"configurable": {"thread_id": run_id}},
            run_id,
            "Notebook export test",
            output_base_dir=str(tmp_path),
        )
        assert res["notebook_path"] is not None
        assert os.path.isfile(res["notebook_path"])
        with open(res["notebook_path"], "r", encoding="utf-8") as f:
            nb = json.load(f)
        assert nb["nbformat"] == 4
        assert nb["nbformat_minor"] == 5
        assert nb["metadata"]["eeg_adk"]["run_id"] == run_id
        assert nb["cells"][0]["cell_type"] == "markdown"
        assert any(c["cell_type"] == "code" for c in nb["cells"])

        with open(res["memory_path"], "r", encoding="utf-8") as f:
            mem = json.load(f)
        assert mem["artifacts"]["notebook"] == f"output/{run_id}/analysis_notebook.ipynb"

    def test_finalize_records_runtime_env_qc_artifact_and_appendix_section_5(self, mock_app_and_state, tmp_path):
        app, state = mock_app_and_state
        run_id = "test_run_prov_019"
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        (run_dir / "qc_summary.csv").write_text("subject,pct_dropped\nsub-01,2.0\n", encoding="utf-8")
        state["runtime_env"] = {
            "source": "static_manifest",
            "memory_limit": "24g",
            "mpl_backend": "Agg",
            "packages": {"mne": "1.9.0", "autoreject": "0.4.3"},
        }
        res = finalize_run(
            app,
            {"configurable": {"thread_id": run_id}},
            run_id,
            "Provenance test",
            output_base_dir=str(tmp_path),
        )
        with open(res["memory_path"], "r", encoding="utf-8") as f:
            mem = json.load(f)
        assert mem["methodology"]["schema_version"] == 2
        assert mem["methodology"]["qc_artifact_file"] == "qc_summary.csv"
        assert mem["runtime_env"]["packages"]["mne"] == "1.9.0"

        with open(res["report_path"], "r", encoding="utf-8") as f:
            report = f.read()
        assert "### 5. Reproducibility & Runtime Environment" in report
        assert "`mne==1.9.0`" in report
        assert "`qc_summary.csv`" in report

    def test_canonical_ast_pruning_drops_superseded_iteration_and_keeps_shared_helper(
        self, mock_app_and_state, tmp_path
    ):
        app, state = mock_app_and_state
        run_id = "test_run_ast_prune_020"
        state["retry_count"] = 1
        state["executed_code_blocks"] = [
            {"code": "HELPER_SCALE = 1e6", "logs": "", "error": False, "iteration": 1},
            {"code": "raw = mne.io.read_raw_fif('/mnt/data/old.fif')\nprint('old_branch')", "logs": "", "error": False, "iteration": 1},
            {"code": "broken(", "logs": "SyntaxError", "error": True, "iteration": 1},
            {"code": "raw = mne.io.read_raw_fif('/mnt/data/new.fif')\nprint(raw.info['sfreq'] * HELPER_SCALE)", "logs": "ok", "error": False, "iteration": 2},
        ]
        res = finalize_run(
            app,
            {"configurable": {"thread_id": run_id}},
            run_id,
            "AST prune test",
            output_base_dir=str(tmp_path),
        )
        pipeline_code = open(res["pipeline_path"], "r", encoding="utf-8").read()
        assert "HELPER_SCALE = 1e6" in pipeline_code
        assert "new.fif" in pipeline_code
        assert "old_branch" not in pipeline_code
        assert "broken(" not in pipeline_code

        nb = json.load(open(res["notebook_path"], "r", encoding="utf-8"))
        nb_code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        assert "HELPER_SCALE = 1e6" in nb_code
        assert "new.fif" in nb_code
        assert "old_branch" not in nb_code

        # Full execution trace remains in final_report.md
        report_text = open(res["report_path"], "r", encoding="utf-8").read()
        assert "old_branch" in report_text





