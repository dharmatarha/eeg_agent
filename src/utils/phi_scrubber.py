"""IRB/GDPR PHI detection and redaction helpers for EEG headers and BIDS sidecars."""

import re
from typing import Any, Optional

_SENSITIVE_SUBJECT_INFO_KEYS = {
    "first_name",
    "middle_name",
    "last_name",
    "full_name",
    "name",
    "patient_name",
    "his_id",
    "patient_id",
    "birthday",
    "birth_date",
    "date_of_birth",
    "dob",
    "email",
    "e_mail",
    "phone",
    "telephone",
    "address",
    "street",
    "ssn",
    "mrn",
    "medical_record",
    "medical_record_number",
    "national_id",
}

_SENSITIVE_PARTICIPANTS_COL_RE = re.compile(
    r"^(?:patient_?name|full_?name|first_?name|middle_?name|last_?name|surname|"
    r"dob|birth_?date|birthday|date_?of_?birth|email|e_?mail|phone|telephone|"
    r"address|street|ssn|mrn|medical_?record(?:_?number)?|national_?id|his_?id)$",
    flags=re.IGNORECASE,
)


def scrub_subject_info(
    subject_info: Optional[dict[str, Any]],
) -> tuple[Optional[dict[str, Any]], list[str]]:
    """
    Strip identifying fields from MNE `raw.info['subject_info']` before sending
    metadata to any external LLM.

    Returns `(scrubbed_dict_or_none, sorted_redacted_field_names)`.
    """
    if not isinstance(subject_info, dict) or not subject_info:
        return None, []

    cleaned: dict[str, Any] = {}
    redacted: list[str] = []
    for key, value in subject_info.items():
        norm_key = str(key).strip().lower()
        if norm_key in _SENSITIVE_SUBJECT_INFO_KEYS or _SENSITIVE_PARTICIPANTS_COL_RE.match(norm_key):
            if value not in (None, "", [], {}):
                redacted.append(str(key))
            continue
        cleaned[key] = value

    return (cleaned or None), sorted(set(redacted))


def scrub_participants_columns(columns: list[str]) -> tuple[list[str], list[str]]:
    """
    Filter out PII/PHI column names from a BIDS `participants.tsv` header.

    Returns `(safe_columns, redacted_columns)`.
    """
    safe: list[str] = []
    redacted: list[str] = []
    for col in columns:
        if _SENSITIVE_PARTICIPANTS_COL_RE.match(str(col).strip()):
            redacted.append(str(col))
        else:
            safe.append(str(col))
    return safe, redacted


def format_privacy_notice(redacted_fields: list[str]) -> str:
    """Format a concise researcher-facing warning listing redacted PHI fields."""
    unique = sorted({str(f).strip() for f in redacted_fields if str(f).strip()})
    if not unique:
        return ""
    listed = ", ".join(unique)
    return (
        f"Privacy Guard: Redacted potential PHI field(s) ({listed}) from dataset "
        "headers/sidecars before sending metadata to the LLM. Please verify "
        "de-identification complies with your IRB/GDPR protocol."
    )
