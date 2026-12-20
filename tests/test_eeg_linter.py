"""Unit tests for src.utils.eeg_linter — static EEG domain checks for Critic QA."""

from src.utils.eeg_linter import format_linter_findings_for_prompt, lint_eeg_pipeline


def test_clean_pipeline_passes_zero_findings():
    blocks = [
        {
            "code": (
                "import mne\n"
                "from mne.preprocessing import ICA\n"
                "from sklearn.pipeline import make_pipeline\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.linear_model import LogisticRegression\n"
                "from sklearn.model_selection import StratifiedKFold, cross_val_score\n"
                "raw = mne.io.read_raw_fif('/mnt/data/sub-01.fif', preload=False)\n"
                "raw.filter(1.0, 40.0)\n"
                "ica = ICA(n_components=15, random_state=42)\n"
                "ica.fit(raw)\n"
                "epochs = mne.Epochs(raw, events, tmin=-0.2, tmax=0.8)\n"
                "clf = make_pipeline(StandardScaler(), LogisticRegression())\n"
                "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
                "scores = cross_val_score(clf, X, y, cv=cv)\n"
            ),
            "error": False,
        }
    ]
    logs = ["Dropped 5 / 100 epochs (5.0%)"]
    findings = lint_eeg_pipeline(blocks, logs)
    assert findings == []
    assert "PASS" in format_linter_findings_for_prompt(findings)


def test_epoch_before_filter_and_unseeded_and_low_highpass():
    blocks = [
        {
            "code": (
                "from mne.preprocessing import ICA\n"
                "raw.filter(0.1, 30.0)\n"
                "ica = ICA(n_components=20)\n"
                "ica.fit(raw)\n"
                "epochs = mne.Epochs(raw, events)\n"
                "epochs.filter(0.5, 25.0)\n"
            ),
            "error": False,
        }
    ]
    findings = lint_eeg_pipeline(blocks, [])
    rule_ids = {f["rule_id"] for f in findings}
    assert "epoch_before_filter" in rule_ids
    assert "unseeded_stochastic" in rule_ids
    assert "ica_low_highpass" in rule_ids
    formatted = format_linter_findings_for_prompt(findings)
    assert "epoch_before_filter" in formatted


def test_mvpa_pipeline_leakage_and_excessive_epoch_drop():
    blocks = [
        {
            "code": (
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import cross_val_score\n"
                "scaler = StandardScaler()\n"
                "X_s = scaler.fit_transform(X)\n"
                "scores = cross_val_score(clf, X_s, y, cv=5)\n"
            ),
            "error": False,
        }
    ]
    logs = ["Dropped 62 / 100 epochs due to amplitude threshold"]
    findings = lint_eeg_pipeline(blocks, logs)
    by_rule = {f["rule_id"]: f for f in findings}
    assert by_rule["mvpa_pipeline_leakage"]["severity"] == "error"
    assert "excessive_epoch_drop" in by_rule
