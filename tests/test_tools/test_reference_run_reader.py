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

