import os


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
