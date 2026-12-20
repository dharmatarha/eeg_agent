import csv
import os
import json
import logging
import re
import statistics
from collections import Counter
import mne
from langchain_core.tools import tool

logger = logging.getLogger("eeg_agent.tools.bids_inspector")

_BIDS_EEG_EXTS = (".fif", ".set", ".edf", ".vhdr", ".bdf", ".cnt", ".cdt", ".xdf")


def _summarize_participants_tsv(path: str) -> tuple[dict | None, list[str]]:
    """Summarize `participants.tsv` after scrubbing any PII/PHI columns."""
    from src.utils.phi_scrubber import scrub_participants_columns

    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            columns = list(reader.fieldnames or [])
            safe_cols, redacted_cols = scrub_participants_columns(columns)
            rows = []
            for idx, row in enumerate(reader):
                if idx >= 5000:
                    break
                rows.append(row)
    except Exception as exc:
        logger.debug("Failed to summarize participants.tsv: %s", exc)
        return None, []

    col_stats: dict[str, dict] = {}
    for col in safe_cols:
        if col.lower() == "participant_id":
            continue
        values = [str(r.get(col) or "").strip() for r in rows]
        values = [v for v in values if v and v.lower() not in {"n/a", "na", "nan", "none"}]
        if not values:
            continue
        numeric_vals: list[float] = []
        all_numeric = True
        for v in values:
            try:
                numeric_vals.append(float(v))
            except ValueError:
                all_numeric = False
                break
        if all_numeric and numeric_vals:
            col_stats[col] = {
                "type": "numeric",
                "count": len(numeric_vals),
                "min": min(numeric_vals),
                "median": statistics.median(numeric_vals),
                "max": max(numeric_vals),
            }
        else:
            counts = Counter(values).most_common(12)
            col_stats[col] = {
                "type": "categorical",
                "unique": len(set(values)),
                "top_counts": dict(counts),
            }

    return (
        {
            "n_rows": len(rows),
            "columns": safe_cols,
            "redacted_columns": redacted_cols,
            "column_stats": col_stats,
        },
        redacted_cols,
    )


def _summarize_events_tsv(path: str) -> dict | None:
    """Summarize a representative BIDS `*_events.tsv` sidecar."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            columns = list(reader.fieldnames or [])
            total = 0
            label_counts: Counter = Counter()
            onsets: list[float] = []
            for idx, row in enumerate(reader):
                if idx >= 50000:
                    break
                total += 1
                lbl = row.get("trial_type") or row.get("value") or row.get("event_type")
                if lbl not in (None, "", "n/a"):
                    label_counts[str(lbl).strip()] += 1
                raw_onset = row.get("onset")
                if raw_onset not in (None, "", "n/a"):
                    try:
                        onsets.append(float(raw_onset))
                    except ValueError:
                        pass
    except Exception as exc:
        logger.debug("Failed to summarize events.tsv: %s", exc)
        return None
    summary: dict = {
        "n_events": total,
        "columns": columns,
        "top_event_counts": dict(label_counts.most_common(20)),
    }
    if onsets:
        summary["onset_min_sec"] = min(onsets)
        summary["onset_max_sec"] = max(onsets)
    return summary


def _summarize_channels_tsv(path: str) -> dict | None:
    """Summarize a representative BIDS `*_channels.tsv` sidecar."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            type_counts: Counter = Counter()
            bad_count = 0
            total = 0
            for idx, row in enumerate(reader):
                if idx >= 5000:
                    break
                total += 1
                ctype = str(row.get("type") or "unknown").strip().upper()
                type_counts[ctype] += 1
                if str(row.get("status") or "").strip().lower() == "bad":
                    bad_count += 1
    except Exception as exc:
        logger.debug("Failed to summarize channels.tsv: %s", exc)
        return None
    return {
        "n_channels": total,
        "counts_by_type": dict(type_counts),
        "bad_channel_count": bad_count,
    }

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
    events_files = []
    channels_files = []
    ignored_dirs = {"derivatives", "tmp"}

    for root, dirs, files in os.walk(resolved_bids_root):
        mff_dirs = [d for d in sorted(dirs) if d.lower().endswith(".mff")]
        for md in mff_dirs:
            eeg_files.append(os.path.join(root, md))
        dirs[:] = sorted(d for d in dirs if d not in ignored_dirs and not d.lower().endswith(".mff"))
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

            lower_f = f.lower()
            if lower_f.endswith(_BIDS_EEG_EXTS):
                eeg_files.append(os.path.join(root, f))
            elif lower_f.endswith("_events.tsv"):
                events_files.append(os.path.join(root, f))
            elif lower_f.endswith("_channels.tsv"):
                channels_files.append(os.path.join(root, f))

    subjects = sorted(list(set(subjects)))
    eeg_files.sort()
    events_files.sort()
    channels_files.sort()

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

    # Summarize BIDS tabular sidecars with PHI scrubbing
    from src.utils.phi_scrubber import format_privacy_notice, scrub_subject_info

    redacted_phi_all: list[str] = []
    participants_path = os.path.join(resolved_bids_root, "participants.tsv")
    if os.path.isfile(participants_path):
        part_summary, part_redacted = _summarize_participants_tsv(participants_path)
        if part_summary is not None:
            metadata["participants_summary"] = part_summary
        redacted_phi_all.extend(part_redacted)

    if events_files:
        ev_summary = _summarize_events_tsv(events_files[0])
        if ev_summary is not None:
            metadata["representative_events_summary"] = ev_summary

    if channels_files:
        ch_summary = _summarize_channels_tsv(channels_files[0])
        if ch_summary is not None:
            metadata["representative_channels_summary"] = ch_summary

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
        if rep_file.lower().endswith(".xdf"):
            metadata["representative_metadata"] = {
                "file_path": container_rep_file,
                "file_format": ".XDF",
                "note": "XDF stream headers are inspected via pyxdf inside the sandbox VM.",
            }
        else:
            raw = None
            try:
                from src.tools.metadata_extractor import _open_eeg_header

                raw = _open_eeg_header(rep_file)
                _, rep_redacted = scrub_subject_info(raw.info.get("subject_info"))
                redacted_phi_all.extend(rep_redacted)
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
        metadata["representative_metadata"] = {"warning": "No raw EEG files (.fif, .set, .edf, .vhdr, .bdf, .cnt, .cdt, .xdf, .mff) found."}

    if redacted_phi_all:
        metadata["redacted_phi_fields"] = sorted(set(redacted_phi_all))
        metadata["privacy_notice"] = format_privacy_notice(redacted_phi_all)

    return json.dumps(metadata, indent=2)
