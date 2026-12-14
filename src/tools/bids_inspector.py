import os
import json
import logging
import re
import mne
from langchain_core.tools import tool

logger = logging.getLogger("eeg_agent.tools.bids_inspector")

@tool
def bids_inspector(bids_root: str) -> str:
    """
    Inspects a BIDS dataset directory to extract its structure and parameters.
    Returns a JSON string containing the dataset name, subjects list, sessions list,
    detected tasks, and metadata (channels, sampling frequency, annotations) from a representative subject.
    """
    logger.info("Starting BIDS inspection for root: %s", bids_root)
    from src.utils.path_resolver import get_data_dir, resolve_host_path, to_container_data_path
    try:
        resolved_bids_root = resolve_host_path(bids_root)
    except ValueError as e:
        logger.warning("Blocked disallowed path in bids_inspector: %s", e)
        return json.dumps({"error": str(e)})

    if not os.path.exists(resolved_bids_root) or not os.path.isdir(resolved_bids_root):
        logger.error("BIDS root directory not found: %s", resolved_bids_root)
        return json.dumps({"error": f"BIDS root directory not found: {bids_root}"})
    
    # 1. Parse dataset_description.json
    dataset_name = "Unknown Dataset"
    desc_path = os.path.join(resolved_bids_root, "dataset_description.json")
    if os.path.exists(desc_path):
        try:
            with open(desc_path, "r", encoding="utf-8") as f:
                desc = json.load(f)
                dataset_name = desc.get("Name", dataset_name)
        except Exception as e:
            logger.warning("Failed to parse dataset_description.json: %s", e)

    # 2. Find subjects and sessions (skipping derivatives/tmp directories inside the BIDS root)
    subjects = []
    sessions = set()
    tasks = set()
    runs = set()
    eeg_files = []
    ignored_dirs = {"derivatives", "tmp"}

    for root, dirs, files in os.walk(resolved_bids_root):
        dirs[:] = sorted(d for d in dirs if d not in ignored_dirs)
        rel_root = os.path.relpath(root, resolved_bids_root)
        rel_parts = set(rel_root.split(os.sep)) if rel_root != "." else set()
        if rel_parts & ignored_dirs:
            continue

        # Find unique subjects
        for d in dirs:
            if d.startswith("sub-"):
                subjects.append(d)
            elif d.startswith("ses-"):
                sessions.add(d)

        # Find unique tasks and EEG data files
        for f in sorted(files):
            task_match = re.search(r"_task-([a-zA-Z0-9]+)_", f)
            if task_match:
                tasks.add(task_match.group(1))

            run_match = re.search(r"_run-([a-zA-Z0-9]+)_", f)
            if run_match:
                runs.add(run_match.group(1))

            if f.lower().endswith((".fif", ".set", ".edf", ".vhdr", ".bdf")):
                eeg_files.append(os.path.join(root, f))

    subjects = sorted(list(set(subjects)))
    eeg_files.sort()

    metadata = {
        "dataset_name": dataset_name,
        "bids_root": bids_root,
        "n_subjects": len(subjects),
        "subjects": subjects[:10],  # list first 10
        "subjects_truncated": len(subjects) > 10,
        "sessions": sorted(list(sessions)),
        "tasks": sorted(list(tasks)),
        "runs": sorted(list(runs)),
        "representative_metadata": {}
    }

    # 3. Read header of a representative EEG file if any found
    if eeg_files:
        rep_file = eeg_files[0]
        data_dir = get_data_dir()
        try:
            container_rep_file = to_container_data_path(rep_file, data_dir=data_dir)
        except ValueError:
            rel_from_root = os.path.relpath(rep_file, resolved_bids_root).replace("\\", "/").replace(os.sep, "/")
            clean_root = bids_root.rstrip("/")
            container_rep_file = clean_root if rel_from_root == "." else f"{clean_root}/{rel_from_root}"

        logger.info("Reading representative metadata from: %s", rep_file)
        raw = None
        try:
            raw = mne.io.read_raw(rep_file, preload=False, verbose='ERROR')
            rep_meta = {
                "file_path": container_rep_file,
                "ch_names": raw.ch_names[:20],  # list first 20 channels to avoid clutter
                "n_channels": len(raw.ch_names),
                "sfreq": raw.info['sfreq'],
                "highpass": raw.info.get('highpass', None),
                "lowpass": raw.info.get('lowpass', None),
                "annotations": []
            }
            if raw.annotations:
                rep_meta["annotations"] = list(set(raw.annotations.description))
            metadata["representative_metadata"] = rep_meta
        except Exception as e:
            logger.error("Failed to extract representative metadata from %s: %s", rep_file, e)
            metadata["representative_metadata"] = {"error": f"Failed to read file header: {str(e)}"}
        finally:
            if raw is not None and hasattr(raw, "close"):
                try:
                    raw.close()
                except Exception:
                    pass
    else:
        logger.warning("No raw EEG data files found in BIDS root.")
        metadata["representative_metadata"] = {"warning": "No raw EEG files (.fif, .set, .edf, .vhdr) found."}
        
    return json.dumps(metadata, indent=2)
