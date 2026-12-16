import pytest
import os
import json
from unittest.mock import patch, mock_open
from src.tools.reference_run_reader import read_reference_run_file

def test_read_reference_run_file_unsupported():
    result_str = read_reference_run_file.invoke({
        "filename": "unsupported.txt",
        "reference_thread_id": "run_123"
    })
    result = json.loads(result_str)
    assert "error" in result
    assert "Unsupported file name" in result["error"]

@patch("os.path.exists")
def test_read_reference_run_file_not_found(mock_exists):
    mock_exists.return_value = False
    
    result_str = read_reference_run_file.invoke({
        "filename": "analysis_pipeline.py",
        "reference_thread_id": "run_123"
    })
    result = json.loads(result_str)
    assert "error" in result
    assert "File not found" in result["error"]

def test_read_reference_run_file_security_check():
    result_str = read_reference_run_file.invoke({
        "filename": "analysis_pipeline.py",
        "reference_thread_id": "../../../etc/passwd"
    })
    result = json.loads(result_str)
    assert "error" in result
    assert "Access denied" in result["error"]

@patch("os.path.exists")
def test_read_reference_run_file_success(mock_exists):
    mock_exists.return_value = True
    file_content = "import mne\nprint('success')"
    
    with patch("builtins.open", mock_open(read_data=file_content)):
        result_str = read_reference_run_file.invoke({
            "filename": "analysis_pipeline.py",
            "reference_thread_id": "run_123"
        })
        
    result = json.loads(result_str)
    assert result["filename"] == "analysis_pipeline.py"
    assert result["reference_thread_id"] == "run_123"
    assert result["content"] == file_content

@patch("os.path.exists")
def test_read_reference_run_file_exception(mock_exists):
    mock_exists.return_value = True
    
    with patch("builtins.open", mock_open()) as mock_file:
        mock_file.side_effect = IOError("Permission denied")
        result_str = read_reference_run_file.invoke({
            "filename": "analysis_pipeline.py",
            "reference_thread_id": "run_123"
        })
        
    result = json.loads(result_str)
    assert "error" in result
    assert "Permission denied" in result["error"]


@patch("src.tools.reference_run_reader.resolve_run_id", return_value="run_20260715_resolved")
@patch("os.path.exists", return_value=True)
def test_read_reference_run_file_resolves_name(mock_exists, mock_resolve):
    file_content = "# resolved pipeline"
    with patch("builtins.open", mock_open(read_data=file_content)):
        result_str = read_reference_run_file.invoke({
            "filename": "analysis_pipeline.py",
            "reference_thread_id": "my-named-run",
        })

    result = json.loads(result_str)
    assert result["reference_thread_id"] == "run_20260715_resolved"
    assert result["content"] == file_content


def test_read_reference_run_file_blocks_symlink_escape(tmp_path):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    output_dir = os.path.realpath(os.path.join(project_root, "output"))
    outside_dir = tmp_path / "outside_run"
    outside_dir.mkdir()
    (outside_dir / "analysis_pipeline.py").write_text("# secret")

    symlink_name = f"tmp_symlink_escape_{os.getpid()}"
    symlink_run_dir = os.path.join(output_dir, symlink_name)
    created_output_dir = not os.path.exists(output_dir)
    if created_output_dir:
        os.makedirs(output_dir, exist_ok=True)
    os.symlink(outside_dir, symlink_run_dir)
    try:
        with patch("src.tools.reference_run_reader.resolve_run_id", return_value=symlink_name):
            result_str = read_reference_run_file.invoke({
                "filename": "analysis_pipeline.py",
                "reference_thread_id": symlink_name,
            })
        result = json.loads(result_str)
        assert "error" in result
        assert "Access denied" in result["error"]
    finally:
        if os.path.islink(symlink_run_dir):
            os.unlink(symlink_run_dir)
        if created_output_dir and os.path.isdir(output_dir) and not os.listdir(output_dir):
            os.rmdir(output_dir)


@patch("os.path.exists", return_value=True)
def test_reference_run_reader_truncates_oversized_files(mock_exists):
    big_report = (
        "# Final Analysis Report\nPrimary findings here.\n\n"
        "<!-- AUDIT_APPENDIX_START -->\n## Detailed Audit & Provenance\n"
        + ("A" * 40000)
    )
    with patch("builtins.open", mock_open(read_data=big_report)):
        res = json.loads(read_reference_run_file.invoke({
            "filename": "final_report.md",
            "reference_thread_id": "run_123",
            "max_chars": 100,
        }))
    assert res["truncated"] is True
    assert res["total_chars"] == len(big_report)
    assert "Primary findings" in res["content"]
    assert "Detailed Audit & Provenance" not in res["content"]


def test_search_past_runs_missing_db_returns_empty(tmp_path):
    from src.tools.reference_run_reader import search_past_runs

    missing_db = str(tmp_path / "does_not_exist.sqlite")
    with patch("src.tools.reference_run_reader._get_db_path", return_value=missing_db):
        res = json.loads(search_past_runs.invoke({"query": "alpha"}))
    assert res["total_matched"] == 0
    assert res["returned"] == 0
    assert res["runs"] == []


def test_search_past_runs_queries_filters_and_bounds_limit(tmp_path):
    from src.tools.reference_run_reader import (
        MAX_SEARCH_RUNS_LIMIT,
        MAX_SEARCH_SUMMARY_CHARS,
        search_past_runs,
    )
    from src.web.db import init_db, insert_run

    db_path = str(tmp_path / "checkpoints.sqlite")
    init_db(db_path)
    for idx in range(30):
        insert_run(
            db_path=db_path,
            run_id=f"run_20261215_0000{idx:02d}_abcd",
            timestamp=f"2026-12-15T10:{idx:02d}:00",
            directive="Alpha connectivity analysis",
            status="completed" if idx % 2 == 0 else "failed",
            is_approved=(idx == 28),
            data_path="/mnt/data/ds004408",
            name=f"alpha-run-{idx}",
            summary="S" * 500 if idx == 28 else f"Summary {idx}",
        )

    with patch("src.tools.reference_run_reader._get_db_path", return_value=db_path):
        # Clamp limit to MAX_SEARCH_RUNS_LIMIT
        all_completed = json.loads(search_past_runs.invoke({
            "query": "alpha",
            "status": "completed",
            "limit": 100,
        }))
        assert all_completed["total_matched"] == 15
        assert all_completed["returned"] == 15

        # Approved-only filtering + summary truncation
        approved = json.loads(search_past_runs.invoke({
            "query": "alpha",
            "status": "completed",
            "approved_only": True,
            "limit": 5,
        }))
        assert approved["returned"] == 1
        assert approved["runs"][0]["name"] == "alpha-run-28"
        assert len(approved["runs"][0]["summary"]) <= MAX_SEARCH_SUMMARY_CHARS

        # Create 30 matching runs to verify MAX_SEARCH_RUNS_LIMIT enforcement
        all_any_status = json.loads(search_past_runs.invoke({
            "query": "alpha",
            "status": "",
            "limit": 999,
        }))
        assert all_any_status["total_matched"] == 30
        assert all_any_status["returned"] == MAX_SEARCH_RUNS_LIMIT


def test_format_reference_run_for_prompt_prioritizes_methodology_and_omits_raw_metadata():
    from src.tools.reference_run_reader import format_reference_run_for_prompt

    ref = {
        "raw_metadata": {"ch_names": ["C" + str(i) for i in range(500)], "huge_blob": "X" * 15000},
        "analysis_plan": "Plan details " * 500,
        "critic_feedback": "APPROVE " * 400,
        "thread_id": "run_ref_1",
        "name": "ds004408-alpha-v1",
        "is_approved": True,
        "summary": "Computed PSD and alpha imcoh.",
        "methodology": {"paradigm": "connectivity", "spectral": {"method": "welch", "n_fft": 1024}},
        "artifacts": {"pipeline_script": "output/run_ref_1/analysis_pipeline.py"},
    }
    formatted = format_reference_run_for_prompt(ref, max_chars=8000)
    assert len(formatted) <= 8020
    assert '"thread_id": "run_ref_1"' in formatted
    assert '"ds004408-alpha-v1"' in formatted
    assert '"methodology"' in formatted
    assert '"n_fft": 1024' in formatted
    assert '"raw_metadata"' not in formatted
    assert "huge_blob" not in formatted


def test_load_confined_reference_memory_resolves_name_and_blocks_escape(tmp_path):
    from src.tools.reference_run_reader import load_confined_reference_memory
    from src.web.db import init_db, insert_run

    db_path = str(tmp_path / "checkpoints.sqlite")
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    run_id = "run_20261215_named_1"
    (out_dir / run_id).mkdir()
    (out_dir / run_id / "run_memory.json").write_text(json.dumps({
        "thread_id": run_id,
        "name": "my-erp-baseline",
        "methodology": {"paradigm": "ERP"},
    }))

    init_db(db_path)
    insert_run(db_path, run_id, "2026-12-15T12:00:00", "ERP", "completed", True, "/mnt/data/a.fif", name="my-erp-baseline")

    loaded = load_confined_reference_memory("my-erp-baseline", output_base_dir=str(out_dir), db_path=db_path)
    assert loaded is not None
    assert loaded["thread_id"] == run_id
    assert loaded["methodology"]["paradigm"] == "ERP"

    assert load_confined_reference_memory("../secret", output_base_dir=str(out_dir), db_path=db_path) is None
    assert load_confined_reference_memory("nested/subrun", output_base_dir=str(out_dir), db_path=db_path) is None


def test_search_past_runs_null_args_and_reader_rejects_nested_subpath(tmp_path):
    from src.tools.reference_run_reader import (
        format_reference_run_for_prompt,
        read_reference_run_file,
        search_past_runs,
    )

    missing_db = str(tmp_path / "missing.sqlite")
    with patch("src.tools.reference_run_reader._get_db_path", return_value=missing_db):
        res = json.loads(search_past_runs.invoke({"query": None, "status": None}))
    assert res == {"query": "", "total_matched": 0, "returned": 0, "runs": []}

    nested_res = json.loads(read_reference_run_file.invoke({
        "filename": "analysis_pipeline.py",
        "reference_thread_id": "run_1/nested",
    }))
    assert "Access denied" in nested_res["error"]

    formatted = format_reference_run_for_prompt({
        "thread_id": "run_lots",
        "analysis_plan": "   ",
        "critic_feedback": "",
        "artifacts": {"plots": [f"plot_{i}.png" for i in range(20)]},
    })
    parsed = json.loads(formatted)
    assert "analysis_plan" not in parsed
    assert "critic_feedback" not in parsed
    assert len(parsed["artifacts"]["plots"]) == 13
    assert "(+8 more plots)" in parsed["artifacts"]["plots"][-1]


def test_multi_reference_formatting_and_templates_only_search(tmp_path):
    from src.tools.reference_run_reader import format_reference_run_for_prompt, search_past_runs
    from src.web.db import init_db, insert_run

    formatted = format_reference_run_for_prompt(
        [
            {"thread_id": "run_1", "name": "preproc", "methodology": {"paradigm": "spectral"}, "raw_metadata": {"big": "Z" * 10000}},
            {"thread_id": "run_2", "name": "conn", "methodology": {"paradigm": "connectivity"}, "raw_metadata": {"big": "Y" * 10000}},
        ],
        max_chars=5000,
    )
    items = json.loads(formatted)
    assert isinstance(items, list) and len(items) == 2
    assert items[0]["thread_id"] == "run_1"
    assert items[1]["thread_id"] == "run_2"
    assert "raw_metadata" not in formatted

    db_path = str(tmp_path / "tpl.sqlite")
    init_db(db_path)
    insert_run(db_path, "r_tpl", "2026-12-16T08:00:00", "Template", "completed", True, "/mnt/data/a.fif", name="tpl-run", is_template=True)
    insert_run(db_path, "r_reg", "2026-12-16T09:00:00", "Regular", "completed", True, "/mnt/data/b.fif", name="reg-run", is_template=False)

    with patch("src.tools.reference_run_reader._get_db_path", return_value=db_path):
        res = json.loads(search_past_runs.invoke({"templates_only": True}))
    assert [r["run_id"] for r in res["runs"]] == ["r_tpl"]
    assert res["runs"][0]["is_template"] is True




