import os
from unittest.mock import patch
import pytest
from src.utils.path_resolver import resolve_host_path, to_container_data_path


def test_resolve_host_path_empty_or_none():
    for bad_path in ("", "   ", None):
        with pytest.raises(ValueError, match="non-empty"):
            resolve_host_path(bad_path)


def test_to_container_data_path_normalizes_separators(tmp_path):
    data_dir = tmp_path / "data"
    nested = data_dir / "ds004408" / "sub-01"
    nested.mkdir(parents=True)
    target = nested / "eeg.fif"
    target.write_bytes(b"test")

    assert to_container_data_path(str(data_dir), data_dir=str(data_dir)) == "/mnt/data"
    assert to_container_data_path(str(target), data_dir=str(data_dir)) == "/mnt/data/ds004408/sub-01/eeg.fif"


def test_to_container_data_path_blocks_outside_data_dir(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    outside = tmp_path / "data_private" / "secret.fif"
    outside.parent.mkdir()
    outside.write_bytes(b"secret")

    with pytest.raises(ValueError, match="Access denied"):
        to_container_data_path(str(outside), data_dir=str(data_dir))


def test_resolve_host_path_blocks_paths_outside_data_dir():
    with patch.dict(os.environ, {"EEG_DATA_DIR": "/custom/host/data"}):
        for bad_path in (
            "/other/path/file.fif",
            "/etc/passwd",
            "/mnt/data/../.env",
            "/custom/host/data_private/file.fif",
            "../.env",
        ):
            with pytest.raises(ValueError, match="Access denied"):
                resolve_host_path(bad_path)


def test_resolve_host_path_relative_inside_data_dir():
    with patch.dict(os.environ, {"EEG_DATA_DIR": "/custom/host/data"}):
        result = resolve_host_path("sub-01/eeg.fif")
        assert result == os.path.realpath("/custom/host/data/sub-01/eeg.fif")


def test_resolve_host_path_with_env_var():
    with patch.dict(os.environ, {"EEG_DATA_DIR": "/custom/host/data"}):
        result = resolve_host_path("/mnt/data/sub-01/eeg.fif")
        # Should resolve /mnt/data to /custom/host/data
        assert result == os.path.realpath("/custom/host/data/sub-01/eeg.fif")


def test_resolve_host_path_without_env_var():
    with patch.dict(os.environ, {}):
        if "EEG_DATA_DIR" in os.environ:
            del os.environ["EEG_DATA_DIR"]

        result = resolve_host_path("/mnt/data/ds004408")

        # Expected path is project_root + /data/ds004408
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        expected = os.path.realpath(os.path.join(project_root, "data", "ds004408"))
        assert result == expected


def test_resolve_host_path_exact_mnt_data():
    with patch.dict(os.environ, {"EEG_DATA_DIR": "/custom/host/data"}):
        result = resolve_host_path("/mnt/data")
        assert result == os.path.realpath("/custom/host/data")


def test_resolve_host_path_blocks_symlink_escape(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    outside_secret = tmp_path / "secret.txt"
    outside_secret.write_text("TOP_SECRET")
    symlink_path = data_dir / "leak.txt"
    os.symlink(outside_secret, symlink_path)

    with patch.dict(os.environ, {"EEG_DATA_DIR": str(data_dir)}):
        with pytest.raises(ValueError, match="Access denied"):
            resolve_host_path("/mnt/data/leak.txt")
