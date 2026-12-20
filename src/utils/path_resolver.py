import json
import os

_EEG_EXTENSIONS = (".fif", ".set", ".edf", ".vhdr", ".bdf", ".cnt", ".cdt", ".xdf", ".mff")
_IGNORED_SCAN_DIRS = {"derivatives", "tmp"}


def get_data_dir() -> str:
    """Return the resolved host-side data root directory (following symlinks)."""
    data_dir = os.environ.get("EEG_DATA_DIR")
    if data_dir:
        base = os.path.abspath(data_dir)
    else:
        # Since this file is in src/utils, project root is 2 levels up
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        base = os.path.join(project_root, "data")
    return os.path.realpath(base)


def to_container_data_path(host_path: str, data_dir: str | None = None) -> str:
    """
    Convert a host-side path inside `data_dir` (defaulting to `get_data_dir()`)
    to a POSIX `/mnt/data/...` path for the Linux Docker sandbox.

    Raises:
        ValueError: If `host_path` escapes `data_dir`.
    """
    base_dir = os.path.realpath(os.path.abspath(data_dir)) if data_dir else get_data_dir()
    real_target = os.path.realpath(os.path.abspath(host_path))
    try:
        contained = os.path.commonpath([base_dir, real_target]) == base_dir
    except ValueError:
        contained = False
    if not contained:
        raise ValueError(f"Access denied: path '{host_path}' escapes the allowed data directory.")

    rel = os.path.relpath(real_target, base_dir)
    if rel == ".":
        return "/mnt/data"
    posix_rel = rel.replace("\\", "/").replace(os.sep, "/")
    return f"/mnt/data/{posix_rel}"


def resolve_host_path(path: str) -> str:
    """
    Resolve a container (/mnt/data/...), host, or relative path to the host-side
    data directory and verify it stays strictly inside `get_data_dir()`.

    Raises:
        ValueError: If the path is empty or escapes the allowed data directory.
    """
    if not path or not isinstance(path, str) or not path.strip():
        raise ValueError("Access denied: path must be a non-empty string.")

    data_dir = get_data_dir()

    if path == "/mnt/data":
        candidate = data_dir
    elif path.startswith("/mnt/data/"):
        rel_part = path[len("/mnt/data/"):]
        candidate = os.path.join(data_dir, rel_part)
    elif os.path.isabs(path):
        candidate = path
    else:
        candidate = os.path.join(data_dir, path)

    resolved = os.path.realpath(os.path.abspath(candidate))

    try:
        is_contained = os.path.commonpath([data_dir, resolved]) == data_dir
    except ValueError:
        is_contained = False

    if not is_contained:
        raise ValueError(f"Access denied: path '{path}' escapes the allowed data directory.")

    return resolved


def scan_non_bids_directory(
    data_path: str,
    container_data_path: str,
    extractor=None,
    data_dir: str | None = None,
    max_listed_files: int = 200,
) -> str:
    """
    Recursively scan a non-BIDS directory in deterministic sorted order,
    collect relative POSIX file paths, and extract header metadata from the
    first readable EEG file found (mapping its path to `/mnt/data/...`).
    """
    if extractor is None:
        from src.tools.metadata_extractor import metadata_extractor as extractor

    resolved_root = os.path.realpath(os.path.abspath(data_path))
    all_files: list[str] = []
    rep_pair: tuple[str, str] | None = None

    for root, dirs, files in os.walk(resolved_root):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and d not in _IGNORED_SCAN_DIRS
        )
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            full_path = os.path.join(root, fname)
            if not os.path.isfile(full_path):
                continue
            rel_path = os.path.relpath(full_path, resolved_root).replace("\\", "/").replace(os.sep, "/")
            all_files.append(rel_path)
            if rep_pair is None and fname.lower().endswith(_EEG_EXTENSIONS):
                rep_pair = (rel_path, full_path)

    listed_files = all_files[:max_listed_files]
    payload: dict = {
        "directory_path": container_data_path,
        "total_files": len(all_files),
        "files": listed_files,
        "files_truncated": len(all_files) > max_listed_files,
    }

    if rep_pair is not None:
        rep_rel, rep_full = rep_pair
        rep_meta_str = extractor.invoke({"file_path": rep_full})
        rep_meta = json.loads(rep_meta_str)
        try:
            rep_container_path = to_container_data_path(rep_full, data_dir=data_dir)
        except ValueError:
            clean_root = container_data_path.rstrip("/")
            rep_container_path = f"{clean_root}/{rep_rel}"
        if isinstance(rep_meta, dict) and "file_path" in rep_meta:
            rep_meta["file_path"] = rep_container_path
        payload["representative_file"] = rep_rel
        payload["representative_metadata"] = rep_meta
    else:
        payload["warning"] = "No readable EEG files found in the directory."

    return json.dumps(payload, indent=2)
