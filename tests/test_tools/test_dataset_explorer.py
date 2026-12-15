import os
import json
import pytest
from unittest.mock import patch, MagicMock
from src.tools.dataset_explorer import dataset_explorer

def test_dataset_explorer_path_not_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    result_json = dataset_explorer.invoke({"action": "list", "path": "/mnt/data/nonexistent/path"})
    result = json.loads(result_json)
    assert "error" in result
    assert "Path does not exist" in result["error"]


def test_dataset_explorer_blocks_arbitrary_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    for bad_path in ("/etc/passwd", "/mnt/data/../.env", "../secret.txt"):
        res = json.loads(dataset_explorer.invoke({"action": "read", "path": bad_path}))
        assert "error" in res
        assert "Access denied" in res["error"]

def test_dataset_explorer_list(tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    # Create temp files
    d = tmp_path / "dataset"
    d.mkdir()
    (d / "README.md").write_text("dataset readme")
    (d / "sub-01_task-P300_eeg.fif").write_text("raw eeg data")
    (d / "sub-02_task-P300_eeg.fif").write_text("raw eeg data")
    (d / "other_file.txt").write_text("other")

    # List all
    res_all_json = dataset_explorer.invoke({"action": "list", "path": str(d)})
    res_all = json.loads(res_all_json)
    assert res_all["action"] == "list"
    assert res_all["total_matches"] == 4
    assert "README.md" in res_all["files"]
    assert "sub-01_task-P300_eeg.fif" in res_all["files"]

    # List with pattern
    res_pattern_json = dataset_explorer.invoke({"action": "list", "path": str(d), "pattern": "*.fif"})
    res_pattern = json.loads(res_pattern_json)
    assert res_pattern["total_matches"] == 2
    assert "sub-01_task-P300_eeg.fif" in res_pattern["files"]
    assert "README.md" not in res_pattern["files"]

def test_dataset_explorer_read(tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    f = tmp_path / "README.md"
    f.write_text("This is a mock EEG dataset description file.")

    # Read full
    res_read_json = dataset_explorer.invoke({"action": "read", "path": str(f)})
    res_read = json.loads(res_read_json)
    assert res_read["action"] == "read"
    assert "mock EEG dataset" in res_read["content"]
    assert res_read["truncated"] is False

    # Read truncated
    res_trunc_json = dataset_explorer.invoke({"action": "read", "path": str(f), "max_bytes": 10})
    res_trunc = json.loads(res_trunc_json)
    assert len(res_trunc["content"]) == 10
    assert res_trunc["truncated"] is True


def test_dataset_explorer_read_multibyte_utf8_byte_truncation(tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    f = tmp_path / "utf8_notes.txt"
    text = "EEG microvolts: 12.5 μV — α/β bands"
    raw_len = len(text.encode("utf-8"))
    assert raw_len > len(text)
    f.write_text(text, encoding="utf-8")

    # Full read when byte size == max_bytes must NOT be flagged truncated
    res_full = json.loads(
        dataset_explorer.invoke({"action": "read", "path": str(f), "max_bytes": raw_len})
    )
    assert res_full["size_bytes"] == raw_len
    assert res_full["read_bytes"] == raw_len
    assert res_full["truncated"] is False
    assert res_full["content"] == text

    # Partial read smaller than raw byte length must report truncated=True cleanly
    res_part = json.loads(
        dataset_explorer.invoke({"action": "read", "path": str(f), "max_bytes": 25})
    )
    assert res_part["read_bytes"] == 25
    assert res_part["truncated"] is True

@patch("mne.io.read_raw")
def test_dataset_explorer_verify_consistency_consistent(mock_read_raw, tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    d = tmp_path / "dataset"
    d.mkdir()
    f1 = d / "sub-01_eeg.fif"
    f2 = d / "sub-02_eeg.fif"
    f1.write_text("dummy")
    f2.write_text("dummy")

    # Mock raw object returned by mne.io.read_raw
    mock_raw = MagicMock()
    mock_raw.ch_names = ["EEG 1", "EEG 2", "Cz"]
    mock_raw.info = {"sfreq": 500.0}
    mock_read_raw.return_value = mock_raw

    res_json = dataset_explorer.invoke({"action": "verify_consistency", "path": str(d)})
    res = json.loads(res_json)

    assert res["action"] == "verify_consistency"
    assert res["is_consistent"] is True
    assert res["total_files_found"] == 2
    assert res["files_checked"] == 2
    assert "discrepancies" not in res
    assert mock_raw.close.call_count == 2

@patch("mne.io.read_raw")
def test_dataset_explorer_verify_consistency_inconsistent(mock_read_raw, tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    d = tmp_path / "dataset"
    d.mkdir()
    f1 = d / "sub-01_eeg.fif"
    f2 = d / "sub-02_eeg.fif"
    f1.write_text("dummy")
    f2.write_text("dummy")

    # Set up mock to return different metadata for the two files
    mock_raw_1 = MagicMock()
    mock_raw_1.ch_names = ["EEG 1", "EEG 2", "Cz"]
    mock_raw_1.info = {"sfreq": 500.0}

    mock_raw_2 = MagicMock()
    mock_raw_2.ch_names = ["EEG 1", "EEG 2"] # Missing Cz
    mock_raw_2.info = {"sfreq": 250.0} # Different sfreq

    mock_read_raw.side_effect = [mock_raw_1, mock_raw_2]

    res_json = dataset_explorer.invoke({"action": "verify_consistency", "path": str(d)})
    res = json.loads(res_json)

    assert res["action"] == "verify_consistency"
    assert res["is_consistent"] is False
    assert "discrepancies" in res
    assert "sfreq" in res["discrepancies"]
    assert "channel_count" in res["discrepancies"]
    assert "channel_names" in res["discrepancies"]


@patch("mne.io.read_raw")
def test_dataset_explorer_verify_consistency_uppercase_extensions(mock_read_raw, tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    d = tmp_path / "upper_ds"
    d.mkdir()
    (d / "sub-01.EDF").write_text("dummy")
    (d / "sub-02.FIF").write_text("dummy")

    mock_raw = MagicMock()
    mock_raw.ch_names = ["Cz"]
    mock_raw.info = {"sfreq": 250.0}
    mock_read_raw.return_value = mock_raw

    res = json.loads(dataset_explorer.invoke({"action": "verify_consistency", "path": str(d)}))
    assert res["total_files_found"] == 2
    assert res["is_consistent"] is True


def test_dataset_explorer_clamps_negative_and_oversized_max_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    big_file = tmp_path / "README.txt"
    big_file.write_text("X" * 80000, encoding="utf-8")

    # Negative max_bytes must NOT read the whole file (falls back to 8192)
    res_neg = json.loads(dataset_explorer.invoke({"action": "read", "path": str(big_file), "max_bytes": -1}))
    assert res_neg["read_bytes"] == 8192
    assert res_neg["truncated"] is True

    # Huge max_bytes is clamped to MAX_READ_BYTES (65536)
    res_huge = json.loads(dataset_explorer.invoke({"action": "read", "path": str(big_file), "max_bytes": 9999999}))
    assert res_huge["read_bytes"] == 65536
    assert res_huge["truncated"] is True

