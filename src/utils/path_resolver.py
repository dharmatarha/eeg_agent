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


def resolve_host_path(path: str) -> str:
    """
    Resolve a container (/mnt/data/...), host, or relative path to the host-side
    data directory and verify it stays strictly inside `get_data_dir()`.

    Raises:
        ValueError: If the resolved path escapes the allowed data directory.
    """
    if not path:
        return path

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
