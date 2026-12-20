"""Unit tests for src.utils.phi_scrubber — IRB/GDPR header and sidecar redaction."""

from src.utils.phi_scrubber import (
    format_privacy_notice,
    scrub_participants_columns,
    scrub_subject_info,
)


def test_scrub_subject_info_redacts_pii_and_keeps_safe_fields():
    raw_info = {
        "id": 1,
        "sex": 2,
        "hand": 1,
        "first_name": "Jane",
        "last_name": "Doe",
        "his_id": "MRN-999123",
        "birthday": "1990-04-12",
        "middle_name": "",
    }
    scrubbed, redacted = scrub_subject_info(raw_info)
    assert scrubbed == {"id": 1, "sex": 2, "hand": 1}
    assert redacted == ["birthday", "first_name", "his_id", "last_name"]
    notice = format_privacy_notice(redacted)
    assert "birthday" in notice and "first_name" in notice and "IRB/GDPR" in notice


def test_scrub_subject_info_handles_none_and_empty():
    assert scrub_subject_info(None) == (None, [])
    assert scrub_subject_info({}) == (None, [])
    assert format_privacy_notice([]) == ""


def test_scrub_participants_columns_filters_pii_columns():
    cols = ["participant_id", "age", "sex", "patient_name", "DOB", "email", "group"]
    safe, redacted = scrub_participants_columns(cols)
    assert safe == ["participant_id", "age", "sex", "group"]
    assert redacted == ["patient_name", "DOB", "email"]
