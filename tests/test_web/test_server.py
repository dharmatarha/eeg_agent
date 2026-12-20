"""
Tests for src.web.server — the FastAPI bridge server endpoints.

These tests cover REST endpoints (data browsing, run management, artifacts).
WebSocket streaming tests are kept minimal since they require mocking the full
LangGraph execution pipeline.
"""

import asyncio
import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _reset_active_run_registry():
    import src.web.server as srv

    srv.active_runs.clear()
    srv.active_run = None
    srv._vm_execution_queue.clear()
    srv._vm_execution_locks.clear()
    yield
    srv.active_runs.clear()
    srv.active_run = None
    srv._vm_execution_queue.clear()
    srv._vm_execution_locks.clear()


@pytest.fixture
def data_dir(tmp_path):
    """Create a realistic data directory with EEG files."""
    # Create some test files
    (tmp_path / "sample.fif").write_bytes(b"fake fif data")
    (tmp_path / "recording.edf").write_bytes(b"fake edf data")
    (tmp_path / "notes.txt").write_text("not an EEG file")

    # Create a BIDS-like directory
    bids_dir = tmp_path / "auditory_bids"
    bids_dir.mkdir()
    (bids_dir / "dataset_description.json").write_text('{"Name": "Auditory"}')
    sub_dir = bids_dir / "sub-01" / "eeg"
    sub_dir.mkdir(parents=True)
    (sub_dir / "sub-01_task-aud_eeg.set").write_bytes(b"fake set data")

    # Create a plain directory with EEG files
    plain_dir = tmp_path / "recordings"
    plain_dir.mkdir()
    (plain_dir / "run1.vhdr").write_bytes(b"fake vhdr")
    (plain_dir / "run2.bdf").write_bytes(b"fake bdf")

    return tmp_path


@pytest.fixture
def output_dir(tmp_path):
    """Create a realistic output directory with past runs."""
    run_dir = tmp_path / "run_20260701_120000_abc12345"
    run_dir.mkdir()
    (run_dir / "final_report.md").write_text("# Test Report\nContent here.")
    (run_dir / "run_memory.json").write_text(
        json.dumps(
            {
                "thread_id": "run_20260701_120000_abc12345",
                "timestamp": "2026-07-01T12:00:00",
                "user_directive": "Analyze auditory ERPs",
                "is_approved": True,
            }
        )
    )

    # Create a plot file
    (run_dir / "plot_1.png").write_bytes(b"\x89PNG fake plot data")

    return tmp_path


@pytest.fixture
def client(data_dir, output_dir, tmp_path, monkeypatch):
    """Create a test client with patched directories and database."""
    test_db_path = os.path.join(tmp_path, "test_checkpoints.sqlite")
    from src.web.db import init_db, sync_past_runs
    init_db(test_db_path)
    sync_past_runs(test_db_path, str(output_dir))
    monkeypatch.setenv("EEG_DATA_DIR", str(data_dir))

    with patch("src.web.server.DATA_DIR", str(data_dir)), \
         patch("src.web.server.OUTPUT_DIR", str(output_dir)), \
         patch("src.web.server.DB_PATH", test_db_path), \
         patch("src.web.server.active_run", None):
        from src.web.server import app
        with TestClient(app) as tc:
            yield tc




class TestBrowseData:
    """Tests for GET /api/data/browse."""

    def test_returns_file_tree(self, client, data_dir):
        """Browse endpoint returns a recursive tree of EEG files."""
        response = client.get("/api/data/browse")
        assert response.status_code == 200

        data = response.json()
        assert data["data_dir"] == "/mnt/data"
        assert "tree" in data

        tree = data["tree"]
        names = [item["name"] for item in tree]

        # Should include EEG files
        assert "sample.fif" in names
        assert "recording.edf" in names

        # Should NOT include non-EEG files
        assert "notes.txt" not in names

    def test_detects_bids_directories(self, client, data_dir):
        """BIDS directories are flagged with is_bids=True."""
        response = client.get("/api/data/browse")
        tree = response.json()["tree"]

        bids_entry = next(
            (item for item in tree if item["name"] == "auditory_bids"), None
        )
        assert bids_entry is not None
        assert bids_entry["type"] == "directory"
        assert bids_entry["is_bids"] is True

    def test_includes_nested_files(self, client, data_dir):
        """Nested EEG files appear as children in the tree."""
        response = client.get("/api/data/browse")
        tree = response.json()["tree"]

        recordings = next(
            (item for item in tree if item["name"] == "recordings"), None
        )
        assert recordings is not None
        child_names = [c["name"] for c in recordings.get("children", [])]
        assert "run1.vhdr" in child_names
        assert "run2.bdf" in child_names

    def test_file_entries_have_size(self, client, data_dir):
        """File entries include their size in bytes."""
        response = client.get("/api/data/browse")
        tree = response.json()["tree"]

        fif_entry = next(
            (item for item in tree if item["name"] == "sample.fif"), None
        )
        assert fif_entry is not None
        assert "size" in fif_entry
        assert fif_entry["size"] > 0


class TestListRuns:
    """Tests for GET /api/runs."""

    def test_lists_past_runs(self, client, output_dir):
        """List runs endpoint returns past runs from output/."""
        response = client.get("/api/runs")
        assert response.status_code == 200

        runs = response.json()["runs"]
        assert len(runs) >= 1

        run = runs[0]
        assert run["run_id"] == "run_20260701_120000_abc12345"
        assert run["directive"] == "Analyze auditory ERPs"
        assert run["is_approved"] is True

    def test_empty_output_directory(self, client, tmp_path):
        """Returns empty list when no past runs exist."""
        import sqlite3
        from src.web.server import DB_PATH
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("DELETE FROM runs_index")

        with patch("src.web.server.OUTPUT_DIR", str(tmp_path / "nonexistent")):
            response = client.get("/api/runs")
            assert response.status_code == 200
            assert response.json()["runs"] == []

    def test_lists_active_runs(self, client):
        """List runs endpoint returns active runs inserted in the DB."""
        from src.web.db import insert_run
        from src.web.server import DB_PATH
        insert_run(
            db_path=DB_PATH,
            run_id="run_active_123",
            timestamp="2026-07-14T20:00:00",
            directive="Active run directive",
            status="executing",
            is_approved=True,
            data_path="/mnt/data/subj.fif"
        )

        response = client.get("/api/runs")
        assert response.status_code == 200
        runs = response.json()["runs"]

        active_run_item = next((r for r in runs if r["run_id"] == "run_active_123"), None)
        assert active_run_item is not None
        assert active_run_item["status"] == "executing"
        assert active_run_item["directive"] == "Active run directive"
        assert active_run_item["is_approved"] is True






class TestCreateRun:
    """Tests for POST /api/runs."""

    def test_rejects_nonexistent_path(self, client):
        """Returns 400 for a data path that doesn't exist."""
        response = client.post(
            "/api/runs",
            json={
                "data_path": "nonexistent_file.fif",
                "directive": "Test directive",
            },
        )
        assert response.status_code == 400
        assert "does not exist" in response.json()["detail"]

    def test_rejects_path_traversal(self, client):
        """Returns 400 for path traversal attempts."""
        response = client.post(
            "/api/runs",
            json={
                "data_path": "../../etc/passwd",
                "directive": "Hack attempt",
            },
        )
        assert response.status_code == 400
        assert "escapes" in response.json()["detail"]

    def test_rejects_sibling_prefix_bypass_and_absolute_and_symlink(self, client, data_dir):
        """Returns 400 for sibling-prefix bypass, absolute paths, and symlink escapes."""
        sibling_dir = data_dir.parent / f"{data_dir.name}_private"
        sibling_dir.mkdir(exist_ok=True)
        secret_file = sibling_dir / "secret.fif"
        secret_file.write_bytes(b"secret")

        # 1. Sibling prefix bypass: ../<data_dir>_private/secret.fif
        resp_sibling = client.post(
            "/api/runs",
            json={
                "data_path": f"../{sibling_dir.name}/secret.fif",
                "directive": "Prefix bypass",
            },
        )
        assert resp_sibling.status_code == 400
        assert "escapes" in resp_sibling.json()["detail"]

        # 2. Absolute path
        resp_abs = client.post(
            "/api/runs",
            json={"data_path": str(secret_file), "directive": "Abs path"},
        )
        assert resp_abs.status_code == 400
        assert "escapes" in resp_abs.json()["detail"]

        # 3. Symlink escape inside data_dir
        link_path = data_dir / "escape_link.fif"
        os.symlink(secret_file, link_path)
        resp_symlink = client.post(
            "/api/runs",
            json={"data_path": "escape_link.fif", "directive": "Symlink escape"},
        )
        assert resp_symlink.status_code == 400
        assert "escapes" in resp_symlink.json()["detail"]

    def test_rejects_concurrent_run(self, client, data_dir):
        """Allows concurrent planning runs up to MAX_CONCURRENT_PLANNING_RUNS, then returns 409."""
        import src.web.server as srv

        async def _noop_loop(_rid: str):
            return None

        with patch("src.web.server.run_execution_loop", side_effect=_noop_loop), patch.object(
            srv, "MAX_CONCURRENT_PLANNING_RUNS", 2
        ):
            r1 = client.post("/api/runs", json={"data_path": "sample.fif", "directive": "Run 1"})
            r2 = client.post("/api/runs", json={"data_path": "sample.fif", "directive": "Run 2"})
            r3 = client.post("/api/runs", json={"data_path": "sample.fif", "directive": "Run 3"})
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r3.status_code == 409
            assert "Maximum concurrent planning runs" in r3.json()["detail"]

    def test_rejects_invalid_reference_run(self, client, data_dir):
        """Returns 400 for a reference run that doesn't exist."""
        with patch("src.web.server._extract_metadata", return_value=("{}", False)):
            response = client.post(
                "/api/runs",
                json={
                    "data_path": "sample.fif",
                    "directive": "Test",
                    "reference_run_id": "nonexistent_run",
                },
            )
            assert response.status_code == 400
            assert "not found" in response.json()["detail"]

    def test_create_run_success(self, client, data_dir):
        """Verify successful run creation immediately returns 200 and sets phase to ingest."""
        import src.web.server as server
        from src.web.server import RunPhase
        from src.web.db import list_runs

        # Clean up active_run if any
        server.active_run = None

        response = client.post(
            "/api/runs",
            json={
                "data_path": "sample.fif",
                "directive": "Perform low-pass filter at 40Hz",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "run_id" in data
        assert data["data_path"] == "sample.fif"
        assert data["is_bids"] is False

        # Verify active_run state on the server
        assert server.active_run is not None
        assert server.active_run["run_id"] == data["run_id"]
        assert server.active_run["phase"] == RunPhase.INGEST

        # Verify database indexing
        runs = list_runs(server.DB_PATH)
        run_record = next((r for r in runs if r["run_id"] == data["run_id"]), None)
        assert run_record is not None
        assert run_record["status"] == "ingest"

        # Clean up spawned background task/run
        if server.active_run and server.active_run["task"]:
            server.active_run["task"].cancel()
        server.active_run = None



class TestRunReport:
    """Tests for GET /api/runs/{run_id}/report."""

    def test_returns_report_content(self, client, output_dir):
        """Returns report alongside split primary_report and audit_details."""
        response = client.get("/api/runs/run_20260701_120000_abc12345/report")
        assert response.status_code == 200

        data = response.json()
        assert "# Test Report" in data["report"]
        assert "# Test Report" in data["primary_report"]
        assert data["audit_details"] == ""

    def test_splits_legacy_report_content(self, client, output_dir):
        """Legacy final_report.md is split cleanly into primary_report and audit_details."""
        run_id = "run_20260701_120000_abc12345"
        (output_dir / run_id / "final_report.md").write_text(
            "# Final Analysis Report\n\n"
            "## 1. User Directive & Raw Metadata\nDirective: Analyze ERPs\n\n"
            "## 4. Code Execution Trace\n`print('hi')`\n\n"
            "## 5. Critic Feedback & Quality Assurance\nAPPROVE\n\n"
            "## 6. Visual Artifacts\n![plot_1.png](plot_1.png)\n"
        )
        response = client.get(f"/api/runs/{run_id}/report")
        assert response.status_code == 200
        data = response.json()
        assert "## 5. Critic Feedback" in data["primary_report"]
        assert "Directive: Analyze ERPs" not in data["primary_report"]
        assert "## Detailed Audit & Provenance" in data["audit_details"]
        assert "Directive: Analyze ERPs" in data["audit_details"]

    def test_404_for_missing_report(self, client):
        """Returns 404 for a run without a report."""
        response = client.get("/api/runs/nonexistent_run/report")
        assert response.status_code == 404


class TestRunPlots:
    """Tests for GET /api/runs/{run_id}/plots/{filename}."""

    def test_serves_plot_file(self, client, output_dir):
        """Returns the plot PNG file."""
        response = client.get(
            "/api/runs/run_20260701_120000_abc12345/plots/plot_1.png"
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"

    def test_404_for_missing_plot(self, client, output_dir):
        """Returns 404 for a nonexistent plot."""
        response = client.get(
            "/api/runs/run_20260701_120000_abc12345/plots/nonexistent.png"
        )
        assert response.status_code == 404

    def test_rejects_path_traversal_in_filename(self, client):
        """Returns 400 for path traversal in filename."""
        response = client.get(
            "/api/runs/run_20260701_120000_abc12345/plots/../../etc/passwd"
        )
        # FastAPI may normalize this, but our handler should catch it
        assert response.status_code in (400, 404)

    def test_rejects_non_image_files_in_plots_endpoint(self, client, output_dir):
        """Returns 400 when requesting JSON, Python, or Markdown files via /plots."""
        for fname in ("run_memory.json", "final_report.md", "analysis_pipeline.py"):
            resp = client.get(f"/api/runs/run_20260701_120000_abc12345/plots/{fname}")
            assert resp.status_code == 400
            assert "image" in resp.json()["detail"].lower()


class TestCancelRun:
    """Tests for POST /api/runs/{run_id}/cancel."""

    def test_cancels_active_run(self, client):
        """Cancelling the active run clears the lock and cancels the task."""
        mock_task = MagicMock()
        with patch("src.web.server.active_run", {"run_id": "active_run_123", "task": mock_task}):
            response = client.post("/api/runs/active_run_123/cancel")
            assert response.status_code == 200
            assert response.json()["status"] == "cancelled"
            mock_task.cancel.assert_called_once()

    def test_404_for_inactive_run(self, client):
        """Returns 404 when trying to cancel a non-active run."""
        response = client.post("/api/runs/nonexistent_run/cancel")
        assert response.status_code == 404


class TestDeleteRun:
    """Tests for DELETE /api/runs/{run_id}."""

    def test_deletes_past_run_and_artifacts(self, client, output_dir):
        """Deleting a past run removes DB row and output directory."""
        run_id = "run_20260701_120000_abc12345"
        assert (output_dir / run_id).is_dir()

        response = client.delete(f"/api/runs/{run_id}")
        assert response.status_code == 200
        assert response.json() == {"status": "deleted", "run_id": run_id}
        assert not (output_dir / run_id).exists()

        runs = client.get("/api/runs").json()["runs"]
        assert all(r["run_id"] != run_id for r in runs)

    def test_rejects_deleting_active_run(self, client):
        """Returns 409 when attempting to delete the active run."""
        with patch("src.web.server.active_run", {"run_id": "active_run_123"}):
            response = client.delete("/api/runs/active_run_123")
            assert response.status_code == 409

    def test_404_for_missing_run(self, client):
        """Returns 404 when deleting a run that does not exist."""
        response = client.delete("/api/runs/does_not_exist")
        assert response.status_code == 404

    def test_admin_key_gate_when_configured(self, client, output_dir, monkeypatch):
        """Requires X-Admin-Key when ADMIN_API_KEY env var is set."""
        monkeypatch.setenv("ADMIN_API_KEY", "secret-admin-key")
        assert client.get("/api/config/auth").json()["delete_requires_admin_key"] is True

        run_id = "run_20260701_120000_abc12345"
        resp_forbidden = client.delete(f"/api/runs/{run_id}")
        assert resp_forbidden.status_code == 403

        resp_wrong = client.delete(f"/api/runs/{run_id}", headers={"X-Admin-Key": "wrong"})
        assert resp_wrong.status_code == 403

        resp_ok = client.delete(f"/api/runs/{run_id}", headers={"X-Admin-Key": "secret-admin-key"})
        assert resp_ok.status_code == 200


class TestRunNamesSummariesAndSearch:
    """Tests for run naming, summary endpoints, and search filtering."""

    def test_create_run_with_name_and_duplicate_conflict(self, client):
        import src.web.server as server

        server.active_run = None
        resp = client.post(
            "/api/runs",
            json={
                "data_path": "sample.fif",
                "directive": "Filter at 40Hz",
                "name": "sample-lowpass",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "sample-lowpass"

        if server.active_run and server.active_run["task"]:
            server.active_run["task"].cancel()
        server.active_run = None

        dup = client.post(
            "/api/runs",
            json={
                "data_path": "sample.fif",
                "directive": "Another run",
                "name": "SAMPLE-LOWPASS",
            },
        )
        assert dup.status_code == 409

    def test_rename_search_and_reference_by_name(self, client, output_dir):
        import src.web.server as server

        run_id = "run_20260701_120000_abc12345"
        rename_resp = client.patch(f"/api/runs/{run_id}", json={"name": "erp-baseline"})
        assert rename_resp.status_code == 200
        assert rename_resp.json()["name"] == "erp-baseline"

        # Verify search by name
        search_resp = client.get("/api/runs", params={"q": "erp-baseline", "approved_only": True})
        assert search_resp.status_code == 200
        assert [r["run_id"] for r in search_resp.json()["runs"]] == [run_id]

        # Verify state lookup works by run name and includes name + summary
        state_resp = client.get("/api/runs/erp-baseline/state")
        assert state_resp.status_code == 200
        state_data = state_resp.json()
        assert state_data["run_id"] == run_id
        assert state_data["name"] == "erp-baseline"
        assert state_data["summary"]

        # Verify summary regeneration endpoint uses actual code_block_count
        (output_dir / run_id / "run_memory.json").write_text(
            json.dumps({
                "thread_id": run_id,
                "user_directive": "Analyze auditory ERPs",
                "is_approved": True,
                "code_block_count": 4,
                "artifacts": {"pipeline_script": f"output/{run_id}/analysis_pipeline.py", "plots": ["p1.png"]},
            })
        )
        with patch("src.web.server.generate_run_summary", return_value="Updated LLM summary.") as mock_gen_sum:
            sum_resp = client.post("/api/runs/erp-baseline/summary")
        assert sum_resp.status_code == 200
        assert sum_resp.json()["summary"] == "Updated LLM summary."
        assert mock_gen_sum.call_args.args[5] == 4

        # Verify reference_run_id can be passed by run name
        server.active_run = None
        create_ref = client.post(
            "/api/runs",
            json={
                "data_path": "sample.fif",
                "directive": "Follow up run",
                "reference_run_id": "erp-baseline",
            },
        )
        assert create_ref.status_code == 200
        if server.active_run and server.active_run["task"]:
            server.active_run["task"].cancel()
        server.active_run = None

    def test_extract_metadata_scans_non_bids_subdirectories(self, tmp_path, monkeypatch):
        """Non-BIDS custom directories with nested subject folders are scanned recursively and sorted."""
        import src.web.server as server

        custom_root = tmp_path / "custom_study"
        sub1 = custom_root / "subject1"
        sub0 = custom_root / "subject0"
        sub1.mkdir(parents=True)
        sub0.mkdir(parents=True)
        (sub1 / "s1.fif").write_bytes(b"s1")
        (sub0 / "s0.fif").write_bytes(b"s0")
        monkeypatch.setenv("EEG_DATA_DIR", str(tmp_path))
        monkeypatch.setattr(server, "DATA_DIR", server._INITIAL_DATA_DIR)

        fake_meta = json.dumps({"file_path": str(sub0 / "s0.fif"), "n_channels": 32, "sfreq": 250.0})
        with patch("src.web.server.metadata_extractor") as mock_ext:
            mock_ext.invoke.return_value = fake_meta
            raw_json, is_bids = server._extract_metadata(str(custom_root), "/mnt/data/custom_study")

        assert is_bids is False
        parsed = json.loads(raw_json)
        assert parsed["files"] == ["subject0/s0.fif", "subject1/s1.fif"]
        assert parsed["representative_file"] == "subject0/s0.fif"
        assert parsed["representative_metadata"]["file_path"] == "/mnt/data/custom_study/subject0/s0.fif"


class TestRunState:
    """Tests for GET /api/runs/{run_id}/state."""

    def test_returns_completed_run_state(self, client, output_dir):
        """Returns state for a completed run from its run_memory.json."""
        response = client.get("/api/runs/run_20260701_120000_abc12345/state")
        assert response.status_code == 200

        data = response.json()
        assert data["phase"] == "completed"
        assert "memory" in data

    def test_404_for_unknown_run(self, client):
        """Returns 404 for a run that doesn't exist."""
        response = client.get("/api/runs/nonexistent_run/state")
        assert response.status_code == 404

    def test_rejects_run_id_traversal_across_artifact_endpoints(self, client, output_dir):
        """Rejects symlink escapes and traversal run IDs across report, plots, summary, and state endpoints."""
        outside_dir = output_dir.parent / f"{output_dir.name}_outside"
        outside_dir.mkdir(exist_ok=True)
        (outside_dir / "final_report.md").write_text("SECRET REPORT")
        (outside_dir / "run_memory.json").write_text('{"user_directive": "secret"}')
        (outside_dir / "plot_1.png").write_bytes(b"\x89PNG secret")

        # 1. Symlinked run directory inside output_dir pointing outside OUTPUT_DIR
        escape_run = output_dir / "escape_run"
        os.symlink(outside_dir, escape_run)
        for method, path in (
            ("get", "/api/runs/escape_run/report"),
            ("get", "/api/runs/escape_run/plots/plot_1.png"),
            ("post", "/api/runs/escape_run/summary"),
            ("get", "/api/runs/escape_run/state"),
        ):
            resp = getattr(client, method)(path)
            assert resp.status_code == 400, f"{method.upper()} {path} returned {resp.status_code}"

        # 2. Symlinked plot inside a valid run directory pointing outside run_dir
        valid_run = "run_20260701_120000_abc12345"
        escape_plot = output_dir / valid_run / "secret_plot.png"
        os.symlink(outside_dir / "plot_1.png", escape_plot)
        plot_resp = client.get(f"/api/runs/{valid_run}/plots/secret_plot.png")
        assert plot_resp.status_code == 400

        # 3. Direct helper check for '..' and sibling-prefix bypass
        from fastapi import HTTPException
        from src.web.server import _resolve_safe_run_dir

        for bad_id in ("..", f"../{outside_dir.name}", f"/{outside_dir}"):
            with pytest.raises(HTTPException) as exc_info:
                _resolve_safe_run_dir(bad_id)
            assert exc_info.value.status_code == 400

    def test_returns_distinct_failure_states_without_run_memory(self, client):
        """Distinguishes plan_rejected, cancelled, error, and interrupted runs in /state."""
        import src.web.server as server
        from src.web.db import insert_run, mark_interrupted_runs

        runs = [
            ("run_fail_rejected", "failed", False, "plan_rejected"),
            ("run_fail_cancelled", "failed", None, "cancelled"),
            ("run_fail_error", "failed", None, "error: Boom"),
            ("run_fail_interrupted", "executor", None, None),
        ]
        for idx, (rid, status, is_approved, reason) in enumerate(runs):
            insert_run(
                db_path=server.DB_PATH,
                run_id=rid,
                timestamp=f"2026-12-08T12:0{idx}:00",
                directive=f"Directive {rid}",
                status=status,
                is_approved=is_approved,
                data_path="/mnt/data/sample.fif",
                failure_reason=reason,
            )
        mark_interrupted_runs(server.DB_PATH)

        mock_graph = MagicMock()
        mock_state = MagicMock()
        mock_state.values = {
            "user_directive": "Directive run_fail_rejected",
            "data_path": "/mnt/data/sample.fif",
            "analysis_plan": "Plan v1",
            "plan_approved": False,
        }
        mock_graph.get_state.return_value = mock_state

        with patch("src.web.server.build_workflow", return_value=mock_graph):
            r_rej = client.get("/api/runs/run_fail_rejected/state").json()
            assert r_rej["phase"] == "failed"
            assert r_rej["plan_rejected"] is True
            assert r_rej["interrupted"] is False
            assert r_rej["cancelled"] is False
            assert r_rej["state"]["analysis_plan"] == "Plan v1"

            r_can = client.get("/api/runs/run_fail_cancelled/state").json()
            assert r_can["cancelled"] is True
            assert r_can["interrupted"] is False
            assert r_can["plan_rejected"] is False

            r_err = client.get("/api/runs/run_fail_error/state").json()
            assert r_err["error"] == "Boom"
            assert r_err["interrupted"] is False
            assert r_err["plan_rejected"] is False

            r_int = client.get("/api/runs/run_fail_interrupted/state").json()
            assert r_int["interrupted"] is True
            assert r_int["plan_rejected"] is False
            assert r_int["cancelled"] is False

    def test_get_run_state_fallback_blocks_disallowed_plot_paths(self, client, output_dir, tmp_path):
        """Fallback plot loading from run_memory.json ignores traversal, absolute, and symlink escapes."""
        import base64

        run_id = "run_20260701_120000_abc12345"
        run_dir = output_dir / run_id

        outside_secret = tmp_path / "secret_plot.png"
        outside_secret.write_bytes(b"SECRET_PNG_BYTES")
        symlink_plot = run_dir / "escape_link.png"
        os.symlink(outside_secret, symlink_plot)

        (run_dir / "run_memory.json").write_text(
            json.dumps({
                "thread_id": run_id,
                "timestamp": "2026-07-01T12:00:00",
                "user_directive": "Analyze auditory ERPs",
                "is_approved": True,
                "artifacts": {
                    "plots": [
                        f"output/{run_id}/plot_1.png",
                        str(outside_secret),
                        f"output/{run_id}/../../{outside_secret.name}",
                        f"output/{run_id}/escape_link.png",
                    ]
                },
            })
        )

        mock_graph = MagicMock()
        mock_state = MagicMock()
        mock_state.values = {}
        mock_graph.get_state.return_value = mock_state

        with patch("src.web.server.build_workflow", return_value=mock_graph):
            resp = client.get(f"/api/runs/{run_id}/state")
            assert resp.status_code == 200
            data = resp.json()
            plots = data["state"]["generated_plots"]
            assert len(plots) == 1
            assert base64.b64decode(plots[0]) == b"\x89PNG fake plot data"

    def test_get_data_dir_reads_env_dynamically(self, monkeypatch, tmp_path):
        """_get_data_dir reads runtime EEG_DATA_DIR updates when DATA_DIR isn't patched."""
        import src.web.server as server

        custom_dir = tmp_path / "dynamic_data"
        custom_dir.mkdir()
        monkeypatch.setattr(server, "DATA_DIR", server._INITIAL_DATA_DIR)
        monkeypatch.setenv("EEG_DATA_DIR", str(custom_dir))
        assert server._get_data_dir() == os.path.abspath(str(custom_dir))


class TestBackgroundExecution:
    """Tests to verify the background run_execution_loop and WebSocket state management."""

    @pytest.fixture(autouse=True)
    def _isolate_background_paths(self, tmp_path, monkeypatch):
        """Ensure background execution tests never write to repo output/ or logs/."""
        import src.web.server as server
        from src.web.db import init_db

        temp_output = tmp_path / "bg_output"
        temp_output.mkdir()
        temp_db = str(tmp_path / "bg_checkpoints.sqlite")
        init_db(temp_db)
        monkeypatch.setattr(server, "OUTPUT_DIR", str(temp_output))
        monkeypatch.setattr(server, "DB_PATH", temp_db)
        monkeypatch.setattr(server, "active_run", None)

    @pytest.mark.asyncio
    async def test_run_execution_loop_basic(self):
        """Verify run_execution_loop sets phase, runs graph phases, and cleans up active_run."""
        import src.web.server as server
        from src.web.server import run_execution_loop, RunPhase

        run_id = "test_bg_run"
        mock_ws = MagicMock()
        mock_ws.send_json = AsyncMock()

        # Mock hitl_event so it does not block on .wait()
        mock_hitl_event = MagicMock()
        mock_hitl_event.wait = AsyncMock()

        # Initialize mock active_run structure
        server.active_run = {
            "run_id": run_id,
            "directive": "Analyze data",
            "data_path": "/fake/path",
            "container_data_path": "/mnt/data/path",
            "is_bids": False,
            "initial_state": {"user_directive": "Analyze data"},
            "phase": RunPhase.PLANNING,
            "graph_app": None,
            "graph_config": None,
            "task": None,
            "event_log": [],
            "websockets": {mock_ws},
            "hitl_event": mock_hitl_event,
            "hitl_decision": {"decision": "approve", "feedback": ""},
            "error": None,
        }

        # Mock dependencies of run_execution_loop
        with patch("src.web.server.build_workflow") as mock_build, \
             patch("src.web.server._run_graph_phase_1") as mock_phase_1, \
             patch("src.web.server._run_graph_phase_2", return_value=[("executor", {"executed_code_blocks": [], "generated_plots": []})]) as mock_phase_2, \
             patch("src.web.server.finalize_run", return_value={"report_path": "report.md"}) as mock_finalize:

            mock_graph = MagicMock()
            mock_state = MagicMock()
            mock_state.values = {"analysis_plan": "Mock Plan"}
            mock_graph.get_state.return_value = mock_state
            mock_build.return_value = mock_graph

            # Execute loop
            await run_execution_loop(run_id)

            # Assert lock is released (active_run is cleared)
            assert server.active_run is None
            assert os.path.isdir(os.path.join(server.OUTPUT_DIR, run_id))

            # Assert internal execution steps were triggered
            mock_build.assert_called_once()
            mock_phase_1.assert_called_once()
            mock_phase_2.assert_called_once()
            mock_finalize.assert_called_once()

            # Assert that WS broadcast was called with expected phases and relative artifact filenames
            sent_events = [call.args[0] for call in mock_ws.send_json.call_args_list]
            sent_types = [e["type"] for e in sent_events]
            assert "plan_ready" in sent_types
            assert "completed" in sent_types
            completed_event = next(e for e in sent_events if e["type"] == "completed")
            assert completed_event["artifacts"]["report"] == "final_report.md"

    @pytest.mark.asyncio
    async def test_run_execution_loop_with_revision(self):
        """Verify run_execution_loop loops back to planning on feedback, then continues upon approval."""
        import src.web.server as server
        from src.web.server import run_execution_loop, RunPhase

        run_id = "test_revision_run"
        mock_ws = MagicMock()
        mock_ws.send_json = AsyncMock()

        mock_hitl_event = MagicMock()
        mock_hitl_event.wait = AsyncMock()

        # Initialize mock active_run structure
        server.active_run = {
            "run_id": run_id,
            "directive": "Analyze data",
            "data_path": "/fake/path",
            "container_data_path": "/mnt/data/path",
            "is_bids": False,
            "initial_state": {"user_directive": "Analyze data"},
            "phase": RunPhase.PLANNING,
            "graph_app": None,
            "graph_config": None,
            "task": None,
            "event_log": [],
            "websockets": {mock_ws},
            "hitl_event": mock_hitl_event,
            "hitl_decision": {"decision": "approve", "feedback": "please fix filter"},
            "error": None,
        }

        # Mock dependencies of run_execution_loop
        with patch("src.web.server.build_workflow") as mock_build, \
             patch("src.web.server._run_graph_phase_1") as mock_phase_1, \
             patch("src.web.server._run_graph_phase_2", return_value=[("executor", {"executed_code_blocks": [], "generated_plots": []})]) as mock_phase_2, \
             patch("src.web.server.finalize_run", return_value={"report_path": "report.md"}) as mock_finalize:

            mock_graph = MagicMock()
            mock_state = MagicMock()
            mock_state.values = {"analysis_plan": "Mock Plan"}
            mock_graph.get_state.return_value = mock_state
            mock_build.return_value = mock_graph

            # We want the first HITL wait to return "please fix filter",
            # then we change hitl_decision to {"decision": "approve", "feedback": ""} (approved)
            # so the loop exits in the second iteration
            call_count = 0
            def side_effect_wait():
                nonlocal call_count
                call_count += 1
                server.logger.info("DEBUG: side_effect_wait called %d times", call_count)
                if call_count > 1:
                    server.logger.info("DEBUG: setting decision to approve and clearing feedback")
                    server.active_run["hitl_decision"] = {"decision": "approve", "feedback": ""}
                return None
            
            mock_hitl_event.wait.side_effect = side_effect_wait

            # Execute loop
            await asyncio.wait_for(run_execution_loop(run_id), timeout=2.0)

            # Assert lock is released (active_run is cleared)
            assert server.active_run is None
            assert os.path.isdir(os.path.join(server.OUTPUT_DIR, run_id))

            # Assert internal execution steps were triggered:
            # - build_workflow once
            # - _run_graph_phase_1 twice (once for initial, once for revision)
            # - _run_graph_phase_2 once (after approval)
            mock_build.assert_called_once()
            assert mock_phase_1.call_count == 2
            mock_phase_2.assert_called_once()
            mock_finalize.assert_called_once()

            # Assert update_state was called on the mock graph
            mock_graph.update_state.assert_any_call(
                {"configurable": {"thread_id": run_id}},
                {"plan_approved": False, "planner_feedback": "please fix filter"}
            )
            mock_graph.update_state.assert_any_call(
                {"configurable": {"thread_id": run_id}},
                {"plan_approved": True, "planner_feedback": ""}
            )

    @pytest.mark.asyncio
    async def test_run_execution_loop_metadata_failure(self):
        """Verify that run_execution_loop handles metadata extraction failure gracefully."""
        import src.web.server as server
        from src.web.server import run_execution_loop, RunPhase

        run_id = "test_metadata_fail_run"
        mock_ws = MagicMock()
        mock_ws.send_json = AsyncMock()

        # Initialize mock active_run structure
        server.active_run = {
            "run_id": run_id,
            "directive": "Analyze data",
            "data_path": "/fake/path",
            "container_data_path": "/mnt/data/path",
            "is_bids": False,
            "initial_state": {"user_directive": "Analyze data", "raw_metadata": ""},
            "phase": RunPhase.INGEST,
            "graph_app": None,
            "graph_config": None,
            "task": None,
            "event_log": [],
            "websockets": {mock_ws},
            "hitl_event": MagicMock(),
            "hitl_decision": None,
            "error": None,
        }

        with patch("src.web.server._extract_metadata", side_effect=Exception("Disk read error")):
            # Execute loop
            await run_execution_loop(run_id)

            # Assert active_run is cleared
            assert server.active_run is None

            # Verify that error event was broadcasted
            sent_types = [call.args[0]["type"] for call in mock_ws.send_json.call_args_list]
            assert "error" in sent_types
            error_event = next(call.args[0] for call in mock_ws.send_json.call_args_list if call.args[0]["type"] == "error")
            assert "Disk read error" in error_event["message"]

    @pytest.mark.asyncio
    async def test_run_execution_loop_plan_rejection_emits_rejected_not_completed(self):
        """Rejecting a plan emits 'rejected' (never 'completed') and closes observer sockets."""
        import src.web.server as server
        from src.web.server import run_execution_loop, RunPhase

        run_id = "test_reject_plan_run"
        mock_ws = MagicMock()
        mock_ws.send_json = AsyncMock()
        mock_ws.close = AsyncMock()

        mock_hitl_event = MagicMock()
        mock_hitl_event.wait = AsyncMock()

        server.active_run = {
            "run_id": run_id,
            "directive": "Analyze data",
            "data_path": "/fake/path",
            "container_data_path": "/mnt/data/path",
            "is_bids": False,
            "initial_state": {"user_directive": "Analyze data"},
            "phase": RunPhase.PLANNING,
            "graph_app": None,
            "graph_config": None,
            "task": None,
            "event_log": [],
            "websockets": {mock_ws},
            "hitl_event": mock_hitl_event,
            "hitl_decision": {"decision": "reject"},
            "error": None,
        }

        with patch("src.web.server._extract_metadata", return_value=("{}", False)), \
             patch("src.web.server.update_run_status") as mock_status, \
             patch("src.web.server.build_workflow") as mock_build, \
             patch("src.web.server._run_graph_phase_1"), \
             patch("src.web.server.finalize_run") as mock_finalize:
            mock_graph = MagicMock()
            mock_state = MagicMock()
            mock_state.values = {"analysis_plan": "Plan v1"}
            mock_graph.get_state.return_value = mock_state
            mock_build.return_value = mock_graph

            await run_execution_loop(run_id)

        assert server.active_run is None
        assert not os.path.exists(os.path.join(server.OUTPUT_DIR, run_id))
        mock_finalize.assert_not_called()
        sent_events = [call.args[0] for call in mock_ws.send_json.call_args_list]
        sent_types = [e["type"] for e in sent_events]
        assert "rejected" in sent_types
        assert "completed" not in sent_types
        mock_ws.close.assert_called_once_with(code=1000)
        mock_status.assert_any_call(
            server.DB_PATH,
            run_id,
            RunPhase.FAILED.value,
            is_approved=False,
            failure_reason="plan_rejected",
        )

    @pytest.mark.asyncio
    async def test_run_execution_loop_streams_phase2_live_without_index_collision(self):
        """Phase 2 streams critic transitions live and avoids replaying duplicate index-0 blocks/plots."""
        import uuid
        from langchain_core.messages import ToolMessage
        import src.web.server as server
        from src.web.server import run_execution_loop, RunPhase

        run_id = "test_live_phase2_run"
        mock_ws = MagicMock()
        mock_ws.send_json = AsyncMock()
        mock_ws.close = AsyncMock()

        mock_hitl_event = MagicMock()
        mock_hitl_event.wait = AsyncMock()

        server.active_run = {
            "run_id": run_id,
            "directive": "Analyze data",
            "data_path": "/fake/path",
            "container_data_path": "/mnt/data/path",
            "is_bids": False,
            "initial_state": {"user_directive": "Analyze data"},
            "phase": RunPhase.PLANNING,
            "graph_app": None,
            "graph_config": None,
            "task": None,
            "event_log": [],
            "websockets": {mock_ws},
            "hitl_event": mock_hitl_event,
            "hitl_decision": {"decision": "approve", "feedback": ""},
            "error": None,
        }

        critic_llm_phases = []

        def fake_stream(input_val, config=None):
            if input_val is not None:
                yield {"planner": {"analysis_plan": "Plan"}}
                return
            cb = config["callbacks"][0]

            # Iteration 1: Executor runs tool #0 then Critic rejects
            t1 = uuid.uuid4()
            cb.on_chain_start({}, {}, run_id=uuid.uuid4(), metadata={"langgraph_node": "executor"})
            cb.on_tool_start({"name": "stateful_jupyter_exec"}, json.dumps({"code_string": "step1()"}), run_id=t1)
            cb.on_tool_end(ToolMessage(content=json.dumps({"logs": "l1", "error": False, "images": ["p1"]}), tool_call_id="1"), run_id=t1)
            yield {"executor": {"executed_code_blocks": [{"code": "step1()", "logs": "l1", "error": False}], "generated_plots": ["p1"]}}

            cb.on_chain_start({}, {}, run_id=uuid.uuid4(), metadata={"langgraph_node": "critic"})
            critic_llm_phases.append(server.active_run["phase"])
            cb.on_llm_start({}, ["review"], run_id=uuid.uuid4())
            yield {"critic": {"critic_feedback": "Fix amplitude scaling.", "is_approved": False}}

            # Iteration 2: Executor runs tool #1 then Critic approves
            cb.on_chain_start({}, {}, run_id=uuid.uuid4(), metadata={"langgraph_node": "executor"})
            t2 = uuid.uuid4()
            cb.on_tool_start({"name": "stateful_jupyter_exec"}, json.dumps({"code_string": "step2()"}), run_id=t2)
            cb.on_tool_end(ToolMessage(content=json.dumps({"logs": "l2", "error": False, "images": ["p2"]}), tool_call_id="2"), run_id=t2)
            yield {"executor": {"executed_code_blocks": [{"code": "step2()", "logs": "l2", "error": False}], "generated_plots": ["p2"]}}

            cb.on_chain_start({}, {}, run_id=uuid.uuid4(), metadata={"langgraph_node": "critic"})
            critic_llm_phases.append(server.active_run["phase"])
            yield {"critic": {"critic_feedback": "APPROVE.", "is_approved": True}}

        mock_graph = MagicMock()
        mock_graph.stream.side_effect = fake_stream
        mock_state = MagicMock()
        mock_state.values = {"analysis_plan": "Plan"}
        mock_graph.get_state.return_value = mock_state

        with patch("src.web.server._extract_metadata", return_value=("{}", False)), \
             patch("src.web.server.update_run_status"), \
             patch("src.web.server.update_run_summary"), \
             patch("src.web.server.build_workflow", return_value=mock_graph), \
             patch("src.web.server.finalize_run", return_value={"report_path": "report.md", "summary": "done"}):
            await run_execution_loop(run_id)

        assert critic_llm_phases == [RunPhase.REVIEWING, RunPhase.REVIEWING]
        sent_events = [call.args[0] for call in mock_ws.send_json.call_args_list]
        code_events = [e for e in sent_events if e["type"] == "code_block"]
        plot_events = [e for e in sent_events if e["type"] == "plot"]
        verdict_events = [e for e in sent_events if e["type"] == "critic_verdict"]

        # Exactly 2 monotonic code blocks & plots — no index-0 replay overwrite on retry
        assert [(e["index"], e["code"]) for e in code_events] == [(0, "step1()"), (1, "step2()")]
        assert [(e["index"], e["base64"]) for e in plot_events] == [(0, "p1"), (1, "p2")]
        assert [(e["attempt"], e["approved"]) for e in verdict_events] == [(1, False), (2, True)]
        # Strictly increasing seq numbers on all events
        seqs = [e["seq"] for e in sent_events]
        assert seqs == list(range(1, len(sent_events) + 1))

    def test_websocket_resolves_run_name_replays_once_and_broadcasts_cancel(self, client):
        """WS /stream resolves custom run name, replays event_log once, and broadcasts cancel."""
        import src.web.server as server
        from src.web.db import insert_run
        from src.web.server import RunPhase

        run_id = "run_ws_named_123"
        insert_run(
            db_path=server.DB_PATH,
            run_id=run_id,
            timestamp="2026-12-08T14:00:00",
            directive="Check live stream",
            status="planner",
            is_approved=None,
            data_path="/mnt/data/sample.fif",
            name="erp-live",
        )
        mock_task = MagicMock()
        mock_hitl = asyncio.Event()
        with patch(
            "src.web.server.active_run",
            {
                "run_id": run_id,
                "name": "erp-live",
                "phase": RunPhase.AWAITING_HITL,
                "task": mock_task,
                "event_log": [{"type": "status", "phase": "planner", "message": "Planning...", "seq": 1}],
                "event_seq": 1,
                "websockets": set(),
                "hitl_event": mock_hitl,
                "hitl_decision": None,
            },
        ):
            with client.websocket_connect("/api/runs/erp-live/stream") as ws:
                first = ws.receive_json()
                assert first == {
                    "type": "status",
                    "phase": "planner",
                    "message": "Planning...",
                    "seq": 1,
                }
                ws.send_json({"type": "cancel"})
                cancelled = ws.receive_json()
                assert cancelled["type"] == "cancelled"
                assert cancelled["thread_id"] == run_id
                assert cancelled["seq"] == 2

            assert server.active_run is None
            mock_task.cancel.assert_called_once()

    @pytest.mark.asyncio
    async def test_cancel_endpoint_resolves_name_and_notifies_before_clearing(self, client):
        """POST /api/runs/{name}/cancel broadcasts cancelled and closes WS before clearing active_run."""
        import src.web.server as server
        from src.web.db import insert_run
        from src.web.server import RunPhase, cancel_run

        run_id = "run_cancel_named_456"
        insert_run(
            db_path=server.DB_PATH,
            run_id=run_id,
            timestamp="2026-12-08T14:05:00",
            directive="Cancel test",
            status="executor",
            is_approved=True,
            data_path="/mnt/data/sample.fif",
            name="erp-cancel-test",
        )
        mock_ws = MagicMock()
        mock_ws.send_json = AsyncMock()
        mock_ws.close = AsyncMock()
        mock_task = MagicMock()

        server.active_run = {
            "run_id": run_id,
            "phase": RunPhase.EXECUTING,
            "task": mock_task,
            "event_log": [],
            "event_seq": 0,
            "websockets": {mock_ws},
        }
        try:
            resp = await cancel_run("erp-cancel-test")
            assert resp.status_code == 200
            assert json.loads(resp.body) == {"status": "cancelled", "run_id": run_id}
            assert server.active_run is None
            mock_task.cancel.assert_called_once()
            mock_ws.send_json.assert_called_once()
            assert mock_ws.send_json.call_args.args[0]["type"] == "cancelled"
            mock_ws.close.assert_called_once_with(code=1000)
        finally:
            server.active_run = None

    def test_cors_origins_parsing(self, monkeypatch):
        """_get_cors_origins returns localhost defaults or comma-separated CORS_ORIGINS."""
        from src.web.server import _get_cors_origins

        monkeypatch.delenv("CORS_ORIGINS", raising=False)
        assert _get_cors_origins() == ["http://localhost:3000", "http://127.0.0.1:3000"]

        monkeypatch.setenv("CORS_ORIGINS", " http://192.168.1.50:3000 , https://eeg.example.com ")
        assert _get_cors_origins() == ["http://192.168.1.50:3000", "https://eeg.example.com"]

    def test_rest_hitl_endpoint_and_ws_last_seq_resume(self, client):
        """POST /hitl submits decisions reliably and WS ?last_seq skips seen events."""
        import src.web.server as server
        from src.web.server import RunPhase

        run_id = "run_hitl_rest_1"
        hitl_ev = asyncio.Event()
        with patch(
            "src.web.server.active_run",
            {
                "run_id": run_id,
                "phase": RunPhase.AWAITING_HITL,
                "task": MagicMock(),
                "event_log": [
                    {"type": "status", "phase": "planner", "message": "old", "seq": 1},
                    {"type": "hitl_required", "plan": "Plan v1", "seq": 2},
                ],
                "event_seq": 2,
                "websockets": set(),
                "hitl_event": hitl_ev,
                "hitl_decision": None,
            },
        ):
            # Reconnecting with last_seq=1 skips seq=1 and replays only seq=2
            with client.websocket_connect(f"/api/runs/{run_id}/stream?last_seq=1") as ws:
                ev = ws.receive_json()
                assert ev["seq"] == 2
                assert ev["type"] == "hitl_required"

                resp = client.post(
                    f"/api/runs/{run_id}/hitl",
                    json={"decision": "approve", "feedback": "Add ICA"},
                )
                assert resp.status_code == 200
                assert resp.json()["decision"] == "approve"
                assert hitl_ev.is_set()
                assert server.active_run["hitl_decision"]["feedback"] == "Add ICA"

                ws.send_json({"type": "cancel"})
                cancelled = ws.receive_json()
                assert cancelled["type"] == "cancelled"

        assert client.post(f"/api/runs/{run_id}/hitl", json={"decision": "approve"}).status_code == 404

    def test_hitl_atomic_double_submit_and_ws_validation_and_inactive_code(self, client):
        """Double HITL submit returns 409; WS feedback=null is safe; inactive WS includes run_not_active."""
        from src.web.server import RunPhase

        with client.websocket_connect("/api/runs/missing_run_123/stream") as ws:
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "run_not_active"

        run_id = "run_hitl_atomic_1"
        hitl_ev = asyncio.Event()
        with patch(
            "src.web.server.active_run",
            {
                "run_id": run_id,
                "phase": RunPhase.AWAITING_HITL,
                "task": MagicMock(),
                "event_log": [],
                "event_seq": 0,
                "websockets": set(),
                "hitl_event": hitl_ev,
                "hitl_decision": None,
            },
        ) as active_mock:
            first = client.post(f"/api/runs/{run_id}/hitl", json={"decision": "approve"})
            second = client.post(f"/api/runs/{run_id}/hitl", json={"decision": "reject"})
            assert first.status_code == 200
            assert second.status_code == 409
            assert active_mock["hitl_decision"]["decision"] == "approve"
            assert active_mock["phase"] == RunPhase.EXECUTING

        hitl_ev2 = asyncio.Event()
        with patch(
            "src.web.server.active_run",
            {
                "run_id": run_id,
                "phase": RunPhase.AWAITING_HITL,
                "task": MagicMock(),
                "event_log": [],
                "event_seq": 0,
                "websockets": set(),
                "hitl_event": hitl_ev2,
                "hitl_decision": None,
            },
        ) as active_mock2:
            with client.websocket_connect(f"/api/runs/{run_id}/stream") as ws:
                ws.send_json({"type": "hitl_response", "decision": "bogus"})
                ws_err = ws.receive_json()
                assert ws_err["type"] == "error"
                assert not hitl_ev2.is_set()

                ws.send_json({"type": "hitl_response", "decision": "approve", "feedback": None})
                ws.send_json({"type": "cancel"})
                cancelled = ws.receive_json()
                assert cancelled["type"] == "cancelled"
                assert active_mock2["hitl_decision"] == {
                    "type": "hitl_response",
                    "decision": "approve",
                    "feedback": "",
                }

    @pytest.mark.asyncio
    async def test_broadcast_to_run_bounds_plot_event_log_memory(self, monkeypatch):
        """Oldest plot events are evicted above MAX_EVENT_LOG_PLOT_BYTES while non-plot events remain."""
        import src.web.server as server

        monkeypatch.setattr(server, "MAX_EVENT_LOG_PLOT_BYTES", 10)
        run = {"event_log": [], "event_seq": 0, "websockets": set()}

        await server._broadcast_to_run(run, {"type": "status", "phase": "executor", "message": "go"})
        await server._broadcast_to_run(run, {"type": "plot", "index": 0, "base64": "AAAAAA"})  # 6 bytes
        await server._broadcast_to_run(run, {"type": "code_block", "index": 0, "code": "x=1", "logs": "", "error": False})
        await server._broadcast_to_run(run, {"type": "plot", "index": 1, "base64": "BBBBBB"})  # 6 bytes -> evicts plot 0

        types_and_indices = [(ev["type"], ev.get("index")) for ev in run["event_log"]]
        assert types_and_indices == [
            ("status", None),
            ("code_block", 0),
            ("plot", 1),
        ]



class TestAgentProgressCallbackHandler:
    """Tests for AgentProgressCallbackHandler tool input/output parsing."""

    @pytest.mark.asyncio
    async def test_on_tool_end_with_tool_message_and_single_quoted_input(self):
        import uuid
        from langchain_core.messages import ToolMessage
        from src.web.server import AgentProgressCallbackHandler

        events = []

        async def broadcast(event):
            events.append(event)

        loop = asyncio.get_running_loop()
        cb = AgentProgressCallbackHandler("run_cb_1", loop, broadcast)

        tool_run_id = uuid.uuid4()
        cb.on_tool_start(
            {"name": "stateful_jupyter_exec"},
            "{'code_string': 'print(1)'}",
            run_id=tool_run_id,
        )
        msg = ToolMessage(
            content=json.dumps({"logs": "1\n", "error": False, "images": ["img_b64"]}),
            tool_call_id="tc1",
        )
        cb.on_tool_end(msg, run_id=tool_run_id)
        for _ in range(5):
            await asyncio.sleep(0)

        code_ev = next(e for e in events if e["type"] == "code_block")
        assert code_ev["code"] == "print(1)"
        assert code_ev["logs"] == "1\n"
        assert code_ev["error"] is False

        plot_ev = next(e for e in events if e["type"] == "plot")
        assert plot_ev["base64"] == "img_b64"

    @pytest.mark.asyncio
    async def test_on_tool_end_with_raw_json_output_and_json_input(self):
        import uuid
        from src.web.server import AgentProgressCallbackHandler

        events = []

        async def broadcast(event):
            events.append(event)

        loop = asyncio.get_running_loop()
        cb = AgentProgressCallbackHandler("run_cb_2", loop, broadcast)

        tool_run_id = uuid.uuid4()
        cb.on_tool_start(
            {"name": "stateful_jupyter_exec"},
            json.dumps({"code_string": "x = 2"}),
            run_id=tool_run_id,
        )
        cb.on_tool_end(
            json.dumps({"logs": "ok", "error": False, "images": []}),
            run_id=tool_run_id,
        )
        for _ in range(5):
            await asyncio.sleep(0)

        code_ev = next(e for e in events if e["type"] == "code_block")
        assert code_ev["code"] == "x = 2"
        assert code_ev["logs"] == "ok"

    @pytest.mark.asyncio
    async def test_on_tool_start_parses_single_quoted_query_and_inputs_kwarg(self):
        import uuid
        from src.web.server import AgentProgressCallbackHandler

        events = []

        async def broadcast(event):
            events.append(event)

        loop = asyncio.get_running_loop()
        cb = AgentProgressCallbackHandler("run_cb_3", loop, broadcast)

        cb.on_tool_start(
            {"name": "scientific_rag"},
            "{'query': 'N400 filter'}",
            run_id=uuid.uuid4(),
        )
        cb.on_tool_start(
            {"name": "web_search"},
            "{}",
            run_id=uuid.uuid4(),
            inputs={"query": "mne epochs"},
        )
        for _ in range(5):
            await asyncio.sleep(0)

        messages = [e["message"] for e in events if e["type"] == "status"]
        assert any("'N400 filter'" in m for m in messages)
        assert any("'mne epochs'" in m for m in messages)


# AsyncMock helper for Python < 3.8 or custom mock setups
class AsyncMock(MagicMock):
    async def __call__(self, *args, **kwargs):
        return super(AsyncMock, self).__call__(*args, **kwargs)


def test_completed_state_hydrates_fallback_plots_when_checkpoint_empty(client, output_dir):
    import base64
    from src.web import server as srv
    from src.web.db import insert_run

    run_id = "run_20261215_fallback_plots"
    insert_run(srv.DB_PATH, run_id, "2026-12-15T19:00:00", "PSD", "completed", True, "/mnt/data/a.fif")
    run_out = output_dir / run_id
    run_out.mkdir()
    raw_png = b"\x89PNGsweptplot"
    (run_out / "sub-001_psd.png").write_bytes(raw_png)
    (run_out / "run_memory.json").write_text(
        json.dumps({
            "run_id": run_id,
            "user_directive": "PSD",
            "data_path": "/mnt/data/a.fif",
            "is_approved": True,
            "artifacts": {"plots": [f"output/{run_id}/sub-001_psd.png"]},
        })
    )

    mock_graph = MagicMock()
    mock_graph.get_state.return_value = MagicMock(
        values={"user_directive": "PSD", "generated_plots": [], "is_approved": True}
    )
    with patch("src.web.server.build_workflow", return_value=mock_graph):
        resp = client.get(f"/api/runs/{run_id}/state")
    assert resp.status_code == 200
    assert resp.json()["state"]["generated_plots"] == [base64.b64encode(raw_png).decode("utf-8")]

    # Active run state exposes summary and timestamp before active_run clears
    with patch.object(
        srv,
        "active_run",
        {
            "run_id": "run_active_summary",
            "name": "live",
            "timestamp": "2026-12-15T19:20:00",
            "summary": "Live summary ready",
            "phase": srv.RunPhase.COMPLETED,
            "directive": "Analyze",
            "container_data_path": "/mnt/data/a.fif",
            "graph_app": None,
            "graph_config": None,
        },
    ):
        act_resp = client.get("/api/runs/run_active_summary/state")
    assert act_resp.status_code == 200
    assert act_resp.json()["summary"] == "Live summary ready"
    assert act_resp.json()["timestamp"] == "2026-12-15T19:20:00"
    assert act_resp.json()["state"]["user_directive"] == "Analyze"


@pytest.mark.asyncio
async def test_callback_parses_tool_artifact_and_persists_partial_artifacts_on_failed_run(client, output_dir):
    import uuid
    from langchain_core.messages import ToolMessage
    from src.web import server as srv
    from src.web.db import insert_run, update_run_summary, update_run_status

    events = []

    async def broadcast(event):
        events.append(event)

    loop = asyncio.get_running_loop()
    cb = srv.AgentProgressCallbackHandler("run_partial_fail", loop, broadcast)

    tool_run_id = uuid.uuid4()
    cb.on_tool_start(
        {"name": "stateful_jupyter_exec"},
        json.dumps({"code_string": "plt.plot([1, 2])"}),
        run_id=tool_run_id,
    )
    msg = ToolMessage(
        content=json.dumps({"logs": "short...", "error": False, "image_count": 1}),
        artifact={"images": ["art_png_b64"], "logs": "full detailed log\n"},
        tool_call_id="tc_art",
    )
    cb.on_tool_end(msg, run_id=tool_run_id)
    for _ in range(5):
        await asyncio.sleep(0)

    code_ev = next(e for e in events if e["type"] == "code_block")
    plot_ev = next(e for e in events if e["type"] == "plot")
    assert code_ev["logs"] == "full detailed log\n"
    assert plot_ev["base64"] == "art_png_b64"
    assert len(cb.streamed_code_blocks) == 1
    assert cb.streamed_plots == ["art_png_b64"]

    # Simulate partial artifact persistence when execution fails before returning from LangGraph
    run_id = "run_20261215_partial_fail"
    ts = "2026-12-15T20:19:36"
    insert_run(srv.DB_PATH, run_id, ts, "PSD & Conn", "executing", None, "/mnt/data/ds004408")
    (output_dir / run_id).mkdir(exist_ok=True)

    stored_values = {"user_directive": "PSD & Conn", "data_path": "/mnt/data/ds004408"}

    def fake_get_state(cfg):
        return MagicMock(values=dict(stored_values))

    def fake_update_state(cfg, updates):
        if "executed_code_blocks" in updates:
            stored_values["executed_code_blocks"] = (
                stored_values.get("executed_code_blocks", []) + updates["executed_code_blocks"]
            )
        if "generated_plots" in updates:
            stored_values["generated_plots"] = updates["generated_plots"]

    mock_graph = MagicMock()
    mock_graph.get_state.side_effect = fake_get_state
    mock_graph.update_state.side_effect = fake_update_state

    ok_cnt, plot_cnt = srv._persist_partial_run_artifacts(mock_graph, run_id, cb)
    assert ok_cnt == 1
    assert plot_cnt == 1

    fallback = srv.build_fallback_summary("PSD & Conn", "/mnt/data/ds004408", None, ok_cnt, plot_cnt)
    update_run_summary(srv.DB_PATH, run_id, fallback)
    update_run_status(srv.DB_PATH, run_id, "failed", failure_reason="error: token overflow")

    with patch("src.web.server.build_workflow", return_value=mock_graph):
        resp = client.get(f"/api/runs/{run_id}/state")
    assert resp.status_code == 200
    body = resp.json()
    assert body["timestamp"] == ts
    assert body["summary"] == fallback
    assert len(body["state"]["executed_code_blocks"]) == 1
    assert body["state"]["generated_plots"] == ["art_png_b64"]


@pytest.mark.asyncio
async def test_cancel_active_run_persists_partial_artifacts_summary_and_timestamp(client, output_dir):
    import uuid
    from langchain_core.messages import ToolMessage
    from src.web import server as srv
    from src.web.db import insert_run, get_run_by_id

    events = []

    async def broadcast(event):
        events.append(event)

    loop = asyncio.get_running_loop()
    cb = srv.AgentProgressCallbackHandler("run_cancel_persist", loop, broadcast)
    tid = uuid.uuid4()
    cb.on_tool_start({"name": "stateful_jupyter_exec"}, json.dumps({"code_string": "x = 1"}), run_id=tid)
    cb.on_tool_end(
        ToolMessage(
            content=json.dumps({"logs": "ok", "error": False, "image_count": 1}),
            artifact={"images": ["cancel_png_b64"], "logs": "ok"},
            tool_call_id="tc_c",
        ),
        run_id=tid,
    )
    for _ in range(5):
        await asyncio.sleep(0)

    run_id = "run_20261215_cancel_persist"
    ts = "2026-12-15T21:00:00"
    insert_run(srv.DB_PATH, run_id, ts, "Cancel Test", "executing", None, "/mnt/data/ds004408")
    (output_dir / run_id).mkdir(exist_ok=True)

    stored_values = {"user_directive": "Cancel Test", "data_path": "/mnt/data/ds004408"}
    mock_graph = MagicMock()
    mock_graph.get_state.side_effect = lambda _cfg: MagicMock(values=dict(stored_values))
    mock_graph.update_state.side_effect = lambda _cfg, updates: stored_values.update(
        {
            **(
                {"executed_code_blocks": stored_values.get("executed_code_blocks", []) + updates["executed_code_blocks"]}
                if "executed_code_blocks" in updates
                else {}
            ),
            **({"generated_plots": updates["generated_plots"]} if "generated_plots" in updates else {}),
        }
    )

    class _FakeWs:
        def __init__(self):
            self.sent = []

        async def send_json(self, payload):
            self.sent.append(payload)

        async def close(self, code=1000):
            return None

    mock_task = MagicMock()
    ws_mock = _FakeWs()
    active_obj = {
        "run_id": run_id,
        "timestamp": ts,
        "directive": "Cancel Test",
        "container_data_path": "/mnt/data/ds004408",
        "phase": srv.RunPhase.EXECUTING,
        "graph_app": mock_graph,
        "graph_config": {"configurable": {"thread_id": run_id}},
        "callback_handler": cb,
        "task": mock_task,
        "event_log": [],
        "event_lock": asyncio.Lock(),
        "event_seq": 0,
        "websockets": {ws_mock},
        "cancel_event": __import__("threading").Event(),
        "cancelled": False,
    }
    with patch.object(srv, "active_run", active_obj), patch("src.web.server._cleanup_sandbox_kernel"):
        cancelled = await srv._cancel_active_run(run_id)
        await asyncio.sleep(0)
    assert cancelled == run_id
    assert len(ws_mock.sent) == 1
    sent_payload = ws_mock.sent[0]
    assert sent_payload["type"] == "cancelled"
    assert sent_payload["timestamp"] == ts
    assert "Executed 1 successful code block(s)" in sent_payload["summary"]
    db_row = get_run_by_id(srv.DB_PATH, run_id)
    assert db_row["status"] == "failed"
    assert db_row["summary"] == sent_payload["summary"]
    assert len(stored_values["executed_code_blocks"]) == 1
    assert stored_values["generated_plots"] == ["cancel_png_b64"]


def test_critic_retry_resets_per_iteration_stream_counters():
    import uuid
    from langchain_core.messages import ToolMessage
    from src.web import server as srv

    events = []

    async def broadcast(event):
        events.append(event)

    loop = asyncio.new_event_loop()
    try:
        cb = srv.AgentProgressCallbackHandler("run_retry_iter", loop, broadcast)
        active_obj = {"run_id": "run_retry_iter", "phase": srv.RunPhase.EXECUTING}
        with patch.object(srv, "active_run", active_obj):
            cb.on_chain_start({"name": "executor"}, {}, run_id=uuid.uuid4(), metadata={"langgraph_node": "executor"})
            t1 = uuid.uuid4()
            cb.on_tool_start({"name": "stateful_jupyter_exec"}, json.dumps({"code_string": "a=1"}), run_id=t1)
            cb.on_tool_end(
                ToolMessage(content=json.dumps({"logs": "ok", "error": False}), artifact={"images": ["iter1_img"]}, tool_call_id="t1"),
                run_id=t1,
            )
            assert cb.iter_blocks_streamed == 1
            assert cb.iter_plots_streamed == 1
            assert cb.iter_streamed_plots == ["iter1_img"]

            # Second executor iteration resets per-iteration counters & plots cleanly
            cb.on_chain_start({"name": "executor"}, {}, run_id=uuid.uuid4(), metadata={"langgraph_node": "executor"})
            assert cb.iter_blocks_streamed == 0
            assert cb.iter_plots_streamed == 0
            assert cb.iter_streamed_plots == []
    finally:
        loop.close()


def test_create_run_rolls_back_active_run_on_db_error(client):
    import src.web.server as srv

    with patch("src.web.server.insert_run", side_effect=RuntimeError("disk full")):
        with TestClient(srv.app, raise_server_exceptions=False) as err_client:
            resp = err_client.post(
                "/api/runs",
                json={"data_path": "sample.fif", "directive": "PSD test"},
            )
    assert resp.status_code == 500
    assert srv.active_run is None


def test_delete_run_preserves_db_record_when_artifact_delete_fails(client, output_dir):
    import src.web.server as srv
    from src.web.db import get_run_by_id, insert_run

    run_id = "run_delete_rollback_1"
    insert_run(srv.DB_PATH, run_id, "2026-12-16T00:00:00", "Delete Test", "completed", True, "/mnt/data/sample.fif")
    (output_dir / run_id).mkdir(exist_ok=True)
    (output_dir / run_id / "run_memory.json").write_text("{}")

    with patch("src.web.server.shutil.rmtree", side_effect=OSError("permission denied")):
        with TestClient(srv.app, raise_server_exceptions=False) as err_client:
            resp = err_client.delete(f"/api/runs/{run_id}")

    assert resp.status_code == 500
    assert get_run_by_id(srv.DB_PATH, run_id) is not None


def test_get_run_state_active_prefers_iter_streamed_plots(client):
    import src.web.server as srv

    cb = srv.AgentProgressCallbackHandler("run_active_iter", asyncio.new_event_loop(), lambda _e: None)
    cb.streamed_code_blocks = [{"code": "plot1()", "logs": "", "error": False}]
    cb.streamed_plots = ["iter1_plot_old", "iter2_plot_new"]
    cb.iter_streamed_plots = ["iter2_plot_new"]

    try:
        active_obj = {
            "run_id": "run_active_iter",
            "timestamp": "2026-12-16T00:00:00",
            "directive": "PSD",
            "container_data_path": "/mnt/data/sample.fif",
            "phase": srv.RunPhase.EXECUTING,
            "graph_app": None,
            "graph_config": None,
            "callback_handler": cb,
        }
        with patch.object(srv, "active_run", active_obj):
            resp = client.get("/api/runs/run_active_iter/state")
        assert resp.status_code == 200
        state_payload = resp.json()["state"]
        assert state_payload["generated_plots"] == ["iter2_plot_new"]
        assert len(state_payload["executed_code_blocks"]) == 1
    finally:
        cb.loop.close()


def test_create_run_passes_reuse_mode_and_callback_logs_search_past_runs(client):
    import uuid
    import src.web.server as srv

    captured = {}

    async def fake_loop(run_id: str):
        captured["reuse_mode"] = srv.active_run["initial_state"].get("reuse_mode")
        srv.active_run = None

    with patch("src.web.server.run_execution_loop", side_effect=fake_loop):
        resp = client.post(
            "/api/runs",
            json={
                "data_path": "sample.fif",
                "directive": "Follow ref",
                "reuse_mode": "strict_replicate",
            },
        )
    assert resp.status_code == 200
    assert captured.get("reuse_mode") == "strict_replicate"

    events = []

    async def collect(ev):
        events.append(ev)

    loop = asyncio.new_event_loop()
    try:
        cb = srv.AgentProgressCallbackHandler("run_cb_search", loop, collect)

        def _fire_callbacks():
            tid = uuid.uuid4()
            cb.on_tool_start({"name": "search_past_runs"}, json.dumps({"query": "alpha"}), run_id=tid)
            cb.on_tool_end(json.dumps({"returned": 1}), run_id=tid)

        async def _drive():
            await asyncio.to_thread(_fire_callbacks)
            await asyncio.sleep(0.05)

        with patch.object(srv, "active_run", {"run_id": "run_cb_search", "phase": srv.RunPhase.PLANNING}):
            loop.run_until_complete(_drive())
        msgs = [e.get("message", "") for e in events]
        assert any("Searching past runs matching 'alpha'" in m for m in msgs)
        assert any("Past run search completed." in m for m in msgs)
    finally:
        loop.close()


def test_multi_ref_create_template_patch_and_memory_preview_endpoint(client, output_dir):
    import src.web.server as srv
    from src.web.db import get_run_by_id, insert_run

    # Seed two reference runs with run_memory.json
    for idx, (rid, rname) in enumerate([("run_ref_a", "preproc-sop"), ("run_ref_b", "conn-sop")], start=1):
        rdir = output_dir / rid
        rdir.mkdir(exist_ok=True)
        (rdir / "run_memory.json").write_text(
            json.dumps({
                "thread_id": rid,
                "name": rname,
                "summary": f"Summary {idx}",
                "user_directive": f"Dir {idx}",
                "data_path": "/mnt/data/sample.fif",
                "is_approved": True,
                "raw_metadata": {"huge_secret_channels": ["C1", "C2"]},
                "methodology": {"paradigm": "spectral" if idx == 1 else "connectivity"},
                "artifacts": {"pipeline_script": f"output/{rid}/analysis_pipeline.py"},
            })
        )
        insert_run(srv.DB_PATH, rid, f"2026-12-16T08:0{idx}:00", f"Dir {idx}", "completed", True, "/mnt/data/sample.fif", name=rname)

    # Pin template preserves existing name; filter via GET /api/runs?templates_only=true
    patch_tpl = client.patch("/api/runs/preproc-sop", json={"is_template": True})
    assert patch_tpl.status_code == 200
    assert patch_tpl.json()["name"] == "preproc-sop"
    assert patch_tpl.json()["is_template"] is True
    assert get_run_by_id(srv.DB_PATH, "run_ref_a")["name"] == "preproc-sop"

    tpl_list = client.get("/api/runs", params={"templates_only": "true"})
    assert tpl_list.status_code == 200
    assert [r["run_id"] for r in tpl_list.json()["runs"]] == ["run_ref_a"]

    # GET /api/runs/{id}/memory returns sanitized preview (no raw_metadata) and rejects invalid traversal
    mem_resp = client.get("/api/runs/preproc-sop/memory")
    assert mem_resp.status_code == 200
    mem_data = mem_resp.json()
    assert mem_data["run_id"] == "run_ref_a"
    assert mem_data["is_template"] is True
    assert mem_data["status"] == "completed"
    assert mem_data["directive"] == "Dir 1"
    assert mem_data["methodology"] == {"paradigm": "spectral"}
    assert "raw_metadata" not in mem_data
    assert client.get("/api/runs/missing_xyz/memory").status_code == 404

    # DB-indexed run without run_memory.json still serves fallback preview and honors DB unpin
    insert_run(srv.DB_PATH, "run_no_mem", "2026-12-16T08:05:00", "Fallback dir", "failed", False, "/mnt/data/b.fif")
    fb_resp = client.get("/api/runs/run_no_mem/memory")
    assert fb_resp.status_code == 200
    assert fb_resp.json()["directive"] == "Fallback dir"
    assert fb_resp.json()["status"] == "failed"

    client.patch("/api/runs/preproc-sop", json={"is_template": False})
    assert client.get("/api/runs/preproc-sop/memory").json()["is_template"] is False
    client.patch("/api/runs/preproc-sop", json={"is_template": True})

    # Enforce max 3 references
    too_many = client.post(
        "/api/runs",
        json={"data_path": "sample.fif", "directive": "D", "reference_run_ids": ["r1", "r2", "r3", "r4"]},
    )
    assert too_many.status_code == 400

    # Multi-reference run creation stores canonical lineage in DB & initial_state and hydrates reference_run_name
    captured = {}

    async def fake_loop(run_id: str):
        captured["ref"] = srv.active_run["initial_state"].get("reference_run")
        srv.active_run = None

    with patch("src.web.server.run_execution_loop", side_effect=fake_loop):
        created = client.post(
            "/api/runs",
            json={
                "data_path": "sample.fif",
                "directive": "Combine refs",
                "reference_run_ids": ["preproc-sop", "conn-sop"],
                "reuse_mode": "strict_replicate",
            },
        )
    assert created.status_code == 200
    c_body = created.json()
    assert c_body["reference_run_id"] == "run_ref_a"
    assert c_body["reference_run_ids"] == ["run_ref_a", "run_ref_b"]
    assert isinstance(captured["ref"], list) and len(captured["ref"]) == 2

    state_resp = client.get(f"/api/runs/{c_body['run_id']}/state")
    assert state_resp.status_code == 200
    st = state_resp.json()
    assert st["reference_run_id"] == "run_ref_a"
    assert st["reference_run_name"] == "preproc-sop"
    assert st["reference_run_ids"] == ["run_ref_a", "run_ref_b"]
    assert st["reference_run_names"] == {"run_ref_a": "preproc-sop", "run_ref_b": "conn-sop"}


@pytest.mark.asyncio
async def test_finalize_does_not_mark_completed_before_artifacts_persisted(client):
    from unittest.mock import AsyncMock
    import src.web.server as server
    from src.web.db import get_run_by_id, insert_run
    from src.web.server import RunPhase, run_execution_loop

    run_id = "run_finalize_race_check"
    insert_run(
        server.DB_PATH,
        run_id,
        "2026-12-18T20:00:00",
        "Check finalize race",
        "executor",
        None,
        "/mnt/data/sample.fif",
    )

    mock_hitl_event = MagicMock()
    mock_hitl_event.wait = AsyncMock()
    event_log: list[dict] = []
    run_obj = {
        "run_id": run_id,
        "name": "Finalize Race Check",
        "directive": "Check finalize race",
        "data_path": "/fake/sample.fif",
        "container_data_path": "/mnt/data/sample.fif",
        "is_bids": False,
        "initial_state": {"user_directive": "Check finalize race"},
        "phase": RunPhase.PLANNING,
        "graph_app": None,
        "graph_config": None,
        "task": None,
        "event_log": event_log,
        "websockets": set(),
        "hitl_event": mock_hitl_event,
        "hitl_decision": {"decision": "approve", "feedback": ""},
        "error": None,
    }
    server.active_run = run_obj

    observed: dict = {}

    def fake_finalize(*_args, **_kwargs):
        db_row = get_run_by_id(server.DB_PATH, run_id)
        observed["phase_during"] = server.active_run["phase"]
        observed["db_status_during"] = db_row["status"] if db_row else None
        observed["events_during"] = list(event_log)
        return {
            "report_path": "final_report.md",
            "pipeline_path": "analysis_pipeline.py",
            "plot_files": [],
            "summary": "Finalized summary",
            "is_approved": True,
            "reference_run_id": "run_ref_1",
            "reference_run_ids": ["run_ref_1"],
        }

    mock_graph = MagicMock()
    mock_state = MagicMock()
    mock_state.values = {"analysis_plan": "Mock Plan"}
    mock_graph.get_state.return_value = mock_state

    try:
        with patch("src.web.server.build_workflow", return_value=mock_graph), \
             patch("src.web.server._run_graph_phase_1"), \
             patch(
                 "src.web.server._run_graph_phase_2",
                 return_value=[("executor", {"executed_code_blocks": [], "generated_plots": []})],
             ), \
             patch("src.web.server.finalize_run", side_effect=fake_finalize):
            await run_execution_loop(run_id)
    finally:
        server.active_run = None

    assert observed["phase_during"] == RunPhase.FINALIZING
    assert observed["db_status_during"] == "finalizing"
    assert not any(
        e.get("type") == "completed" or e.get("phase") == "completed"
        for e in observed["events_during"]
    )
    assert run_obj["phase"] == RunPhase.COMPLETED
    db_after = get_run_by_id(server.DB_PATH, run_id)
    assert db_after is not None
    assert db_after["status"] == "completed"
    assert db_after["summary"] == "Finalized summary"
    assert db_after["reference_run_id"] == "run_ref_1"
    assert run_obj["reference_run_id"] == "run_ref_1"
    assert run_obj["reference_run_ids"] == ["run_ref_1"]
    assert event_log[-1]["type"] == "completed"


def test_awaiting_hitl_survives_restart_and_rehydrates_on_state_and_hitl(client):
    import src.web.server as server
    from src.web.db import insert_run, mark_interrupted_runs

    run_id = "run_hitl_persist_1"
    insert_run(
        db_path=server.DB_PATH,
        run_id=run_id,
        timestamp="2026-12-20T09:00:00",
        directive="ERP P300",
        status="awaiting_hitl",
        is_approved=None,
        data_path="/mnt/data/sample.fif",
    )
    server.active_run = None
    mark_interrupted_runs(server.DB_PATH)

    mock_graph = MagicMock()
    mock_state = MagicMock()
    mock_state.values = {
        "user_directive": "ERP P300",
        "data_path": "/mnt/data/sample.fif",
        "analysis_plan": "## Analysis Plan\n1. Filter 0.1-30 Hz",
        "plan_approved": False,
        "reuse_mode": "adapt_to_dataset",
    }
    mock_graph.get_state.return_value = mock_state

    with patch("src.web.server.build_workflow", return_value=mock_graph):
        st_resp = client.get(f"/api/runs/{run_id}/state")
        assert st_resp.status_code == 200
        assert st_resp.json()["phase"] == "awaiting_hitl"
        assert st_resp.json()["interrupted"] is False
        assert "Filter 0.1-30 Hz" in st_resp.json()["state"]["analysis_plan"]

        async def _noop_loop(_rid, resume_from_hitl=False):
            assert resume_from_hitl is True

        with patch("src.web.server.run_execution_loop", side_effect=_noop_loop):
            hitl_resp = client.post(
                f"/api/runs/{run_id}/hitl",
                json={"decision": "approve"},
            )
        assert hitl_resp.status_code == 200
        assert hitl_resp.json()["status"] == "accepted"
        assert server.active_run is not None
        assert server.active_run["run_id"] == run_id
        assert server.active_run["phase"] == server.RunPhase.EXECUTING
        server.active_run = None


def test_hitl_blocks_empty_approve_when_needs_clarification(client):
    import src.web.server as srv

    run_id = "run_clarify_gate"
    active_obj = {
        "run_id": run_id,
        "timestamp": "2026-12-20T00:00:00",
        "directive": "Analyze my data",
        "container_data_path": "/mnt/data/sample.fif",
        "phase": srv.RunPhase.AWAITING_HITL,
        "plan_kind": "needs_clarification",
        "hitl_event": asyncio.Event(),
        "hitl_decision": None,
        "graph_app": None,
        "graph_config": None,
    }
    with patch.object(srv, "active_run", active_obj):
        # Bare approve must be rejected with 409
        resp_blocked = client.post(
            f"/api/runs/{run_id}/hitl",
            json={"decision": "approve"},
        )
        assert resp_blocked.status_code == 409
        assert "clarification" in resp_blocked.json()["detail"].lower()
        assert active_obj["hitl_decision"] is None

        # Providing answers/feedback proceeds back to planning
        resp_ok = client.post(
            f"/api/runs/{run_id}/hitl",
            json={"decision": "approve", "feedback": "Use event code 1 vs 2 for P300."},
        )
        assert resp_ok.status_code == 200
        assert active_obj["phase"] == srv.RunPhase.PLANNING
        assert active_obj["hitl_decision"]["feedback"] == "Use event code 1 vs 2 for P300."


def test_list_preview_download_and_block_traversal_artifacts(client):
    import src.web.server as srv

    run_id = "run_artifacts_local"
    run_dir = os.path.join(srv.OUTPUT_DIR, run_id)
    os.makedirs(os.path.join(run_dir, "nested"), exist_ok=True)
    with open(os.path.join(run_dir, "qc_summary.csv"), "w", encoding="utf-8") as f:
        f.write("subject,drop_pct\nsub-01,4.5\nsub-02,6.1\n")
    with open(os.path.join(run_dir, "nested", "notes.txt"), "w", encoding="utf-8") as f:
        f.write("hello artifact\n")
    with open(os.path.join(run_dir, ".hidden"), "w", encoding="utf-8") as f:
        f.write("secret")

    # Create a symlink pointing outside run_dir
    outside_file = os.path.join(srv.OUTPUT_DIR, "outside.txt")
    with open(outside_file, "w", encoding="utf-8") as f:
        f.write("outside")
    os.symlink(outside_file, os.path.join(run_dir, "escape.txt"))

    list_resp = client.get(f"/api/runs/{run_id}/artifacts")
    assert list_resp.status_code == 200
    items = list_resp.json()["artifacts"]
    paths = [i["path"] for i in items]
    assert "qc_summary.csv" in paths
    assert "nested/notes.txt" in paths
    assert ".hidden" not in paths
    assert "escape.txt" not in paths
    qc_item = next(i for i in items if i["path"] == "qc_summary.csv")
    assert qc_item["category"] == "table"

    # CSV preview
    prev_resp = client.get(f"/api/runs/{run_id}/artifacts/qc_summary.csv?preview=true")
    assert prev_resp.status_code == 200
    prev = prev_resp.json()
    assert prev["columns"] == ["subject", "drop_pct"]
    assert prev["rows"] == [["sub-01", "4.5"], ["sub-02", "6.1"]]
    assert prev["truncated"] is False

    # Download attachment
    dl_resp = client.get(f"/api/runs/{run_id}/artifacts/nested/notes.txt")
    assert dl_resp.status_code == 200
    assert "attachment" in dl_resp.headers.get("content-disposition", "")
    assert dl_resp.text == "hello artifact\n"

    # Traversal and symlink blocked
    assert client.get(f"/api/runs/{run_id}/artifacts/escape.txt").status_code == 400
    assert client.get(f"/api/runs/{run_id}/artifacts/%2e%2e/outside.txt").status_code == 400
    assert client.get(f"/api/runs/{run_id}/artifacts/missing.csv").status_code == 404


def test_followup_derivatives_inherits_data_path_lists_derivatives_and_study_tag(client, data_dir):
    import src.web.server as srv
    from src.web.db import insert_run

    parent_id = "run_parent_deriv"
    parent_dir = os.path.join(srv.OUTPUT_DIR, parent_id)
    os.makedirs(parent_dir, exist_ok=True)
    with open(os.path.join(parent_dir, "clean_epochs-epo.fif"), "wb") as f:
        f.write(b"fake epochs")
    with open(os.path.join(parent_dir, "run_memory.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "thread_id": parent_id,
                "data_path": "/mnt/data/sample.fif",
                "user_directive": "Preprocess raw",
                "is_approved": True,
                "study_tag": "pilot-n20",
            },
            f,
        )
    insert_run(
        srv.DB_PATH,
        parent_id,
        "2026-12-20T09:00:00",
        "Preprocess raw",
        "completed",
        True,
        "/mnt/data/sample.fif",
        study_tag="pilot-n20",
    )

    captured = {}

    async def _noop_loop(run_id: str):
        entry = srv._get_active_run(run_id)
        if entry:
            captured["ref"] = entry["initial_state"].get("reference_run")
            captured["reuse_mode"] = entry["initial_state"].get("reuse_mode")
            captured["study_tag"] = entry.get("study_tag")

    with patch("src.web.server.run_execution_loop", side_effect=_noop_loop):
        resp = client.post(
            "/api/runs",
            json={
                "data_path": "",
                "directive": "Compute alpha power from saved epochs",
                "reference_run_id": parent_id,
                "reuse_mode": "followup_derivatives",
                "study_tag": "pilot-n20",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["data_path"] == "sample.fif"
    assert body["container_data_path"] == "/mnt/data/sample.fif"
    assert body["study_tag"] == "pilot-n20"
    assert body["reuse_mode"] == "followup_derivatives"
    assert captured["reuse_mode"] == "followup_derivatives"
    assert f"/mnt/derivatives/{parent_id}/clean_epochs-epo.fif" in captured["ref"]["derivative_files"]

    # Filter runs by study_tag
    filtered = client.get("/api/runs?study_tag=pilot-n20")
    assert filtered.status_code == 200
    assert len(filtered.json()["runs"]) == 2

    # Update study_tag via PATCH
    patch_resp = client.patch(f"/api/runs/{body['run_id']}", json={"study_tag": "oddball-v2"})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["study_tag"] == "oddball-v2"





