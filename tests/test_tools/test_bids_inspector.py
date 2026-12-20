import json
import pytest
from unittest.mock import patch, MagicMock, mock_open
from src.tools.bids_inspector import bids_inspector

@patch("os.path.exists")
def test_bids_inspector_dir_not_found(mock_exists):
    mock_exists.return_value = False
    result_json = bids_inspector.invoke({"bids_root": "missing_dir"})
    result = json.loads(result_json)
    assert "error" in result
    assert "BIDS root directory not found" in result["error"]

@patch("os.path.exists")
@patch("os.path.isdir")
@patch("os.walk")
@patch("builtins.open", new_callable=mock_open, read_data='{"Name": "Test BIDS Dataset"}')
@patch("mne.io.read_raw")
def test_bids_inspector_success(mock_read_raw, mock_open_file, mock_walk, mock_isdir, mock_exists):
    mock_exists.return_value = True
    mock_isdir.return_value = True
    
    # Mock os.walk structure: (root, dirs, files)
    mock_walk.return_value = [
        ("/data/bids", ["sub-01", "sub-02", "derivatives"], ["dataset_description.json"]),
        ("/data/bids/sub-01", ["ses-01"], []),
        ("/data/bids/sub-01/ses-01", ["eeg"], []),
        ("/data/bids/sub-01/ses-01/eeg", [], ["sub-01_ses-01_task-P300_run-1_eeg.fif"]),
        ("/data/bids/sub-02", ["ses-01"], []),
        ("/data/bids/sub-02/ses-01", ["eeg"], []),
        ("/data/bids/sub-02/ses-01/eeg", [], ["sub-02_ses-01_task-P300_run-1_eeg.fif"])
    ]
    
    # Mock MNE raw object
    mock_raw = MagicMock()
    mock_raw.ch_names = ["EEG1", "EEG2"]
    mock_raw.info = {
        "sfreq": 250.0,
        "highpass": 0.1,
        "lowpass": 50.0
    }
    mock_raw.annotations = None
    mock_read_raw.return_value = mock_raw

    with patch.dict("os.environ", {"EEG_DATA_DIR": "/data"}):
        result_json = bids_inspector.invoke({"bids_root": "/data/bids"})
    result = json.loads(result_json)
    
    assert result["dataset_name"] == "Test BIDS Dataset"
    assert result["n_subjects"] == 2
    assert result["subjects"] == ["sub-01", "sub-02"]
    assert result["sessions"] == ["ses-01"]
    assert result["tasks"] == ["P300"]
    assert result["runs"] == ["1"]
    
    rep_meta = result["representative_metadata"]
    assert rep_meta["ch_names"] == ["EEG1", "EEG2"]
    assert rep_meta["n_channels"] == 2
    assert rep_meta["sfreq"] == 250.0

def test_bids_inspector_path_resolution():
    with patch("os.environ.get") as mock_env, \
         patch("os.path.exists") as mock_exists, \
         patch("os.path.isdir") as mock_isdir, \
         patch("os.walk") as mock_walk:
        
        mock_env.side_effect = lambda key, default=None: "/home/user/my_eeg_data" if key == "EEG_DATA_DIR" else default
        mock_exists.side_effect = lambda path: path == "/home/user/my_eeg_data/my_bids_dataset"
        mock_isdir.side_effect = lambda path: path == "/home/user/my_eeg_data/my_bids_dataset"
        mock_walk.return_value = []
        
        result_json = bids_inspector.invoke({"bids_root": "/mnt/data/my_bids_dataset"})
        result = json.loads(result_json)
        assert "error" not in result
        assert result["bids_root"] == "/mnt/data/my_bids_dataset"


def test_bids_inspector_blocks_path_escape(tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    result = json.loads(bids_inspector.invoke({"bids_root": "/mnt/data/../etc"}))
    assert "error" in result
    assert "Access denied" in result["error"]


@patch("mne.io.read_raw")
def test_bids_inspector_handles_tmp_parent_and_maps_container_path_and_closes_raw(
    mock_read_raw, tmp_path, monkeypatch
):
    # tmp_path itself contains '/tmp/' — must NOT wrongly exclude valid files!
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    bids_dir = tmp_path / "study_bids"
    bids_dir.mkdir()
    (bids_dir / "dataset_description.json").write_text('{"Name": "Tmp Parent Study"}')

    for idx in range(1, 13):
        sub = bids_dir / f"sub-{idx:02d}" / "eeg"
        sub.mkdir(parents=True)
        (sub / f"sub-{idx:02d}_task-rest_eeg.fif").write_bytes(b"fake")

    deriv = bids_dir / "derivatives" / "sub-01" / "eeg"
    deriv.mkdir(parents=True)
    (deriv / "sub-01_task-rest_eeg.fif").write_bytes(b"ignore_me")

    mock_raw = MagicMock()
    mock_raw.ch_names = ["Cz"]
    mock_raw.info = {"sfreq": 500.0, "highpass": 0.1, "lowpass": 40.0}
    mock_raw.annotations = None
    mock_read_raw.return_value = mock_raw

    result = json.loads(bids_inspector.invoke({"bids_root": "/mnt/data/study_bids"}))
    assert result["n_subjects"] == 12
    assert len(result["subjects"]) == 10
    assert result["subjects_truncated"] is True
    rep_path = result["representative_metadata"]["file_path"]
    assert rep_path == "/mnt/data/study_bids/sub-01/eeg/sub-01_task-rest_eeg.fif"
    mock_raw.close.assert_called_once()


@patch("mne.io.read_raw")
def test_bids_inspector_discovers_uppercase_eeg_extensions(mock_read_raw, tmp_path, monkeypatch):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    bids_dir = tmp_path / "upper_bids"
    sub = bids_dir / "sub-01" / "eeg"
    sub.mkdir(parents=True)
    (bids_dir / "dataset_description.json").write_text('{"Name": "Upper Case"}')
    (sub / "sub-01_task-rest_eeg.EDF").write_bytes(b"fake")

    mock_raw = MagicMock()
    mock_raw.ch_names = ["Cz"]
    mock_raw.info = {"sfreq": 250.0}
    mock_raw.annotations = None
    mock_read_raw.return_value = mock_raw

    res = json.loads(bids_inspector.invoke({"bids_root": "/mnt/data/upper_bids"}))
    assert res["representative_metadata"]["file_path"] == "/mnt/data/upper_bids/sub-01/eeg/sub-01_task-rest_eeg.EDF"


@patch("mne.io.read_raw_egi")
def test_bids_inspector_summarizes_sidecars_scrubs_phi_and_handles_mff(
    mock_read_egi, tmp_path, monkeypatch
):
    monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
    bids_dir = tmp_path / "mff_bids"
    sub = bids_dir / "sub-01" / "eeg"
    mff_dir = sub / "sub-01_task-oddball_eeg.mff"
    mff_dir.mkdir(parents=True)
    (mff_dir / "info.xml").write_text("<info/>")
    (bids_dir / "dataset_description.json").write_text('{"Name": "MFF Study"}')
    (bids_dir / "participants.tsv").write_text(
        "participant_id\tage\tgroup\temail\nsub-01\t24\tcontrol\talice@example.com\nsub-02\t30\tpatient\tbob@example.com\n"
    )
    (sub / "sub-01_task-oddball_events.tsv").write_text(
        "onset\tduration\ttrial_type\n1.0\t0.2\tstandard\n2.5\t0.2\ttarget\n"
    )
    (sub / "sub-01_task-oddball_channels.tsv").write_text(
        "name\ttype\tstatus\nCz\tEEG\tgood\nFz\tEEG\tbad\nEOG1\tEOG\tgood\n"
    )

    mock_raw = MagicMock()
    mock_raw.ch_names = ["Cz", "Fz", "EOG1"]
    mock_raw.info = {"sfreq": 500.0, "subject_info": {"first_name": "Alice", "sex": 2}}
    mock_raw.annotations = None
    mock_read_egi.return_value = mock_raw

    res = json.loads(bids_inspector.invoke({"bids_root": "/mnt/data/mff_bids"}))
    assert res["representative_metadata"]["file_path"] == "/mnt/data/mff_bids/sub-01/eeg/sub-01_task-oddball_eeg.mff"
    assert res["participants_summary"]["n_rows"] == 2
    assert "email" not in res["participants_summary"]["columns"]
    assert "email" in res["participants_summary"]["redacted_columns"]
    assert res["representative_events_summary"]["n_events"] == 2
    assert res["representative_events_summary"]["top_event_counts"] == {"standard": 1, "target": 1}
    assert res["representative_channels_summary"]["bad_channel_count"] == 1
    assert res["privacy_notice"]
    mock_raw.close.assert_called_once()
