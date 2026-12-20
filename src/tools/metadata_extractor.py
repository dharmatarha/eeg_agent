"""
Metadata Extractor Utility for EEG-ADK Multi-Agent System

This module implements the `metadata_extractor` LangChain tool, which peeks into
EEG file headers (supporting .fif, .set, .edf, .bdf, .vhdr) using MNE-Python to extract
metadata (channel count/names, sfreq, filter settings, classification, events)
without preloading large binary arrays.
"""

import mne
import json
import os
import logging
from langchain_core.tools import tool

logger = logging.getLogger("eeg_agent.tools.metadata_extractor")

def _open_eeg_header(resolved_file_path: str):
    """Open an EEG recording header (`preload=False`) across standard and expanded formats."""
    lower = resolved_file_path.lower()
    if lower.endswith(".cnt"):
        return mne.io.read_raw_cnt(resolved_file_path, preload=False, verbose="ERROR")
    if lower.endswith(".cdt"):
        return mne.io.read_raw_curry(resolved_file_path, preload=False, verbose="ERROR")
    if lower.endswith(".mff") and os.path.isdir(resolved_file_path):
        return mne.io.read_raw_egi(resolved_file_path, preload=False, verbose="ERROR")
    return mne.io.read_raw(resolved_file_path, preload=False, verbose="ERROR")


def _extract_xdf_metadata(resolved_file_path: str, reported_path: str) -> str:
    """Lightweight header summary for Lab Streaming Layer `.xdf` files."""
    try:
        import pyxdf  # type: ignore
    except ImportError:
        return json.dumps(
            {
                "file_path": reported_path,
                "file_format": ".XDF",
                "note": "pyxdf is not installed in the control-plane image; stream headers will be inspected inside the sandbox VM.",
            },
            indent=2,
        )
    try:
        streams, _header = pyxdf.load_xdf(resolved_file_path, dejitter_timestamps=False)
        stream_summaries = []
        for s in (streams or [])[:10]:
            info = s.get("info", {}) if isinstance(s, dict) else {}
            name = (info.get("name") or ["unknown"])[0]
            stype = (info.get("type") or ["unknown"])[0]
            n_ch = (info.get("channel_count") or ["0"])[0]
            srate = (info.get("nominal_srate") or ["0"])[0]
            stream_summaries.append(
                {
                    "name": str(name),
                    "type": str(stype),
                    "channel_count": int(float(n_ch)) if str(n_ch).replace(".", "", 1).isdigit() else n_ch,
                    "nominal_srate": float(srate) if str(srate).replace(".", "", 1).isdigit() else srate,
                }
            )
        return json.dumps(
            {
                "file_path": reported_path,
                "file_format": ".XDF",
                "n_streams": len(streams or []),
                "streams": stream_summaries,
            },
            indent=2,
        )
    except Exception as exc:
        return json.dumps({"error": f"Failed to inspect XDF metadata: {exc}"})


@tool
def metadata_extractor(file_path: str) -> str:
    """
    Extracts metadata from a raw EEG file (e.g., .fif, .set, .edf, .bdf, .vhdr, .cnt, .cdt, .xdf, .mff).
    Returns a JSON string containing channel names, sampling frequency, and annotations (triggers).
    """
    logger.info("Starting metadata extraction for file: %s", file_path)
    from src.utils.path_resolver import resolve_host_path, to_container_data_path
    from src.utils.phi_scrubber import format_privacy_notice, scrub_subject_info
    try:
        resolved_file_path = resolve_host_path(file_path)
    except ValueError as e:
        logger.warning("Blocked disallowed path in metadata_extractor: %s", e)
        return json.dumps({"error": str(e)})
    try:
        reported_path = to_container_data_path(resolved_file_path)
    except ValueError:
        reported_path = file_path
    
    if not os.path.exists(resolved_file_path):
        logger.error("File not found for metadata extraction: %s", resolved_file_path)
        return json.dumps({"error": f"File not found: {file_path}"})

    if resolved_file_path.lower().endswith(".xdf"):
        return _extract_xdf_metadata(resolved_file_path, reported_path)
    
    raw = None
    try:
        # Preload=False ensures we don't load data into memory, just headers
        raw = _open_eeg_header(resolved_file_path)
        
        ch_types_dict = {}
        eeg_channels = []
        eog_channels = []
        stim_channels = []
        
        if hasattr(raw, "get_channel_types"):
            try:
                ch_types = raw.get_channel_types()
                for ch_type in set(ch_types):
                    ch_types_dict[ch_type] = ch_types.count(ch_type)
                
                eeg_channels = [name for name, ch_type in zip(raw.ch_names, ch_types) if ch_type == 'eeg']
                eog_channels = [name for name, ch_type in zip(raw.ch_names, ch_types) if ch_type == 'eog']
                stim_channels = [name for name, ch_type in zip(raw.ch_names, ch_types) if ch_type == 'stim']
            except Exception as e:
                logger.debug("Failed to get channel types: %s", e)

        # Detect potential stim channels from names if they aren't typed as stim in headers
        common_stim_names = ['Status', 'STI 014', 'STI014', 'TRIG', 'trigger', 'TRIGGER']
        potential_stim = [name for name in raw.ch_names if name in common_stim_names]
        stim_channels = list(set(stim_channels + potential_stim))
        
        # Extract events via digital trigger channels if present
        events_dict = {}
        if stim_channels:
            try:
                import numpy as np
                for stim_ch in stim_channels:
                    evs = mne.find_events(raw, stim_channel=stim_ch, verbose='ERROR', min_duration=0.002)
                    if evs is not None and len(evs) > 0:
                        unique_ids, counts = np.unique(evs[:, 2], return_counts=True)
                        for uid, cnt in zip(unique_ids, counts):
                            events_dict[str(uid)] = int(cnt)
                        break
            except Exception as event_err:
                logger.debug("Failed to extract digital events: %s", event_err)

        # Extract unique annotations (triggers)
        unique_desc = []
        if raw.annotations:
            try:
                unique_desc = list(set(raw.annotations.description))
            except Exception as e:
                logger.debug("Failed to parse annotations description: %s", e)
            
        # Handle BrainVision .vmrk sidecar parsing if MNE annotations are empty
        if resolved_file_path.lower().endswith((".vhdr", ".vmrk")) and not unique_desc and not events_dict:
            vmrk_path = resolved_file_path if resolved_file_path.lower().endswith(".vmrk") else resolved_file_path[:-5] + ".vmrk"
            if os.path.exists(vmrk_path):
                try:
                    markers = []
                    with open(vmrk_path, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            if line.startswith("Mk") and "=" in line:
                                parts = line.split("=", 1)[1].split(",")
                                if len(parts) >= 2:
                                    markers.append(parts[1].strip())
                    if markers:
                        unique_desc = list(set(markers))
                except Exception as vmrk_err:
                    logger.warning("Failed to parse sidecar vmrk file: %s", vmrk_err)

        sorted_annotations = sorted(str(a) for a in unique_desc)
        limited_triggers = dict(sorted(events_dict.items())[:50])

        scrubbed_subject_info, redacted_phi_fields = scrub_subject_info(raw.info.get("subject_info"))

        metadata = {
            "file_path": reported_path,
            "file_format": os.path.splitext(reported_path)[1].upper(),
            "ch_names": raw.ch_names[:64],
            "ch_names_truncated": len(raw.ch_names) > 64,
            "n_channels": len(raw.ch_names),
            "sfreq": raw.info.get('sfreq', None),
            "highpass": raw.info.get('highpass', None),
            "lowpass": raw.info.get('lowpass', None),
            "channel_types": ch_types_dict,
            "eeg_channels": eeg_channels[:20],
            "eog_channels": eog_channels,
            "stim_channels": stim_channels,
            "annotations": sorted_annotations[:50],
            "annotations_truncated": len(sorted_annotations) > 50,
            "digital_triggers": limited_triggers,
        }
        if scrubbed_subject_info is not None:
            metadata["subject_info"] = scrubbed_subject_info
        if redacted_phi_fields:
            metadata["redacted_phi_fields"] = redacted_phi_fields
            metadata["privacy_notice"] = format_privacy_notice(redacted_phi_fields)
            
        logger.info(
            "Metadata extracted successfully: %d channels, sfreq=%s.",
            metadata["n_channels"],
            metadata["sfreq"]
        )
        return json.dumps(metadata, indent=2)
        
    except Exception as e:
        logger.error("Failed to extract metadata from %s: %s", file_path, e)
        return json.dumps({"error": f"Failed to extract metadata: {str(e)}"})
    finally:
        if raw is not None and hasattr(raw, "close"):
            try:
                raw.close()
            except Exception:
                pass
