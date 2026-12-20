import os
import json
import sqlite3
import pytest
from src.web.db import (
    init_db,
    insert_run,
    update_run_status,
    get_run_by_id,
    list_runs,
    sync_past_runs,
    mark_interrupted_runs,
    resolve_run_id,
    update_run_name,
    update_run_summary,
    search_runs,
    delete_run,
)

@pytest.fixture
def temp_db_path(tmp_path):
    """Fixture returning a path to a temporary SQLite database."""
    return os.path.join(tmp_path, "test_checkpoints.sqlite")

def test_init_db_creates_table(temp_db_path):
    """Verify that init_db creates the runs_index table with correct columns."""
    assert not os.path.exists(temp_db_path)
    
    init_db(temp_db_path)
    assert os.path.exists(temp_db_path)
    
    # Check that table and schema exist
    conn = sqlite3.connect(temp_db_path)
    cursor = conn.execute("PRAGMA table_info(runs_index)")
    columns = [row[1] for row in cursor.fetchall()]
    conn.close()
    
    assert "run_id" in columns
    assert "timestamp" in columns
    assert "directive" in columns
    assert "status" in columns
    assert "is_approved" in columns
    assert "data_path" in columns

def test_insert_and_list_runs(temp_db_path):
    """Verify runs can be inserted and listed chronologically."""
    init_db(temp_db_path)
    
    # Insert two runs
    insert_run(
        db_path=temp_db_path,
        run_id="run_1",
        timestamp="2026-07-14T12:00:00",
        directive="Clean N400 data",
        status="planning",
        is_approved=None,
        data_path="/mnt/data/subj1.fif"
    )
    
    insert_run(
        db_path=temp_db_path,
        run_id="run_2",
        timestamp="2026-07-14T13:00:00",
        directive="Verify ERP",
        status="completed",
        is_approved=True,
        data_path="/mnt/data/subj2.fif"
    )
    
    runs = list_runs(temp_db_path)
    assert len(runs) == 2
    
    # Should be sorted desc by timestamp (run_2 first)
    assert runs[0]["run_id"] == "run_2"
    assert runs[0]["directive"] == "Verify ERP"
    assert runs[0]["status"] == "completed"
    assert runs[0]["is_approved"] is True
    assert runs[0]["data_path"] == "/mnt/data/subj2.fif"
    
    assert runs[1]["run_id"] == "run_1"
    assert runs[1]["directive"] == "Clean N400 data"
    assert runs[1]["status"] == "planning"
    assert runs[1]["is_approved"] is None
    assert runs[1]["data_path"] == "/mnt/data/subj1.fif"

def test_update_run_status(temp_db_path):
    """Verify run status and approval state can be updated."""
    init_db(temp_db_path)
    
    insert_run(
        db_path=temp_db_path,
        run_id="run_1",
        timestamp="2026-07-14T12:00:00",
        directive="Clean N400 data",
        status="planning",
        is_approved=None,
        data_path="/mnt/data/subj1.fif"
    )
    
    # Update status only
    update_run_status(temp_db_path, "run_1", "executing")
    runs = list_runs(temp_db_path)
    assert runs[0]["status"] == "executing"
    assert runs[0]["is_approved"] is None
    
    # Update status and approval
    update_run_status(temp_db_path, "run_1", "reviewing", is_approved=False)
    runs = list_runs(temp_db_path)
    assert runs[0]["status"] == "reviewing"
    assert runs[0]["is_approved"] is False

def test_sync_past_runs(temp_db_path, tmp_path):
    """Verify past runs can be synchronized from the filesystem output dir."""
    init_db(temp_db_path)
    
    # Set up mock output directories
    output_dir = os.path.join(tmp_path, "output")
    os.makedirs(output_dir)
    
    # Run 1: has run_memory.json
    run1_dir = os.path.join(output_dir, "run_20260701_100000_abc")
    os.makedirs(run1_dir)
    run1_mem = {
        "thread_id": "run_20260701_100000_abc",
        "timestamp": "2026-07-01T10:00:00",
        "user_directive": "Inspect subject 1",
        "is_approved": True,
        "data_path": "/mnt/data/subj1.fif"
    }
    with open(os.path.join(run1_dir, "run_memory.json"), "w") as f:
        json.dump(run1_mem, f)
        
    # Run 2: is already in db, should not be synced/overwritten
    run2_dir = os.path.join(output_dir, "run_20260702_100000_def")
    os.makedirs(run2_dir)
    run2_mem = {
        "thread_id": "run_20260702_100000_def",
        "timestamp": "2026-07-02T10:00:00",
        "user_directive": "Directive to ignore",
        "is_approved": True,
        "data_path": "/mnt/data/subj2.fif"
    }
    with open(os.path.join(run2_dir, "run_memory.json"), "w") as f:
        json.dump(run2_mem, f)
        
    # Insert run 2 manually beforehand to verify it's skipped
    insert_run(
        db_path=temp_db_path,
        run_id="run_20260702_100000_def",
        timestamp="2026-07-02T10:00:00",
        directive="Already in DB",
        status="completed",
        is_approved=True,
        data_path="/mnt/data/subj2.fif"
    )
    
    # Run sync
    sync_past_runs(temp_db_path, output_dir)
    
    runs = list_runs(temp_db_path)
    assert len(runs) == 2
    
    # Verify run 1 was synced
    run1_db = next(r for r in runs if r["run_id"] == "run_20260701_100000_abc")
    assert run1_db["directive"] == "Inspect subject 1"
    assert run1_db["status"] == "completed"
    assert run1_db["is_approved"] is True
    
    # Verify run 2 was NOT overwritten
    run2_db = next(r for r in runs if r["run_id"] == "run_20260702_100000_def")
    assert run2_db["directive"] == "Already in DB"


def test_mark_interrupted_runs(temp_db_path):
    """Verify non-terminal statuses become failed while completed/failed remain untouched."""
    init_db(temp_db_path)

    statuses = [
        ("run_ingest", "ingest"),
        ("run_planner", "planner"),
        ("run_hitl", "awaiting_hitl"),
        ("run_exec", "executor"),
        ("run_critic", "critic"),
        ("run_done", "completed"),
        ("run_err", "failed"),
    ]
    for i, (run_id, status) in enumerate(statuses):
        insert_run(
            db_path=temp_db_path,
            run_id=run_id,
            timestamp=f"2026-07-15T10:0{i}:00",
            directive=f"Directive {i}",
            status=status,
            is_approved=True if status == "completed" else None,
            data_path="/mnt/data/subj.fif",
        )

    updated = mark_interrupted_runs(temp_db_path)
    assert updated == 4

    by_id = {r["run_id"]: r["status"] for r in list_runs(temp_db_path)}
    reasons_by_id = {r["run_id"]: r.get("failure_reason") for r in list_runs(temp_db_path)}
    assert by_id["run_ingest"] == "failed"
    assert by_id["run_planner"] == "failed"
    assert by_id["run_hitl"] == "awaiting_hitl"
    assert by_id["run_exec"] == "failed"
    assert by_id["run_critic"] == "failed"
    assert by_id["run_done"] == "completed"
    assert by_id["run_err"] == "failed"
    assert reasons_by_id["run_exec"] == "interrupted"
    assert reasons_by_id["run_hitl"] is None
    assert reasons_by_id["run_done"] is None

    # Explicit preserve_hitl=False also fails paused HITL runs
    updated_strict = mark_interrupted_runs(temp_db_path, preserve_hitl=False)
    assert updated_strict == 1
    assert get_run_by_id(temp_db_path, "run_hitl")["status"] == "failed"

    update_run_status(temp_db_path, "run_err", "failed", failure_reason="cancelled")
    assert get_run_by_id(temp_db_path, "run_err")["failure_reason"] == "cancelled"


def test_init_db_migrates_legacy_schema(temp_db_path):
    """Verify init_db adds name and summary columns to an existing runs_index table."""
    conn = sqlite3.connect(temp_db_path)
    conn.execute(
        """
        CREATE TABLE runs_index (
            run_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            directive TEXT NOT NULL,
            status TEXT NOT NULL,
            is_approved INTEGER,
            data_path TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    init_db(temp_db_path)
    conn = sqlite3.connect(temp_db_path)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(runs_index)").fetchall()}
    conn.close()
    assert "name" in cols
    assert "summary" in cols
    assert "failure_reason" in cols


def test_resolve_and_update_run_name_and_summary(temp_db_path):
    """Verify run naming, case-insensitive resolution, duplicate rejection, and summary updates."""
    init_db(temp_db_path)
    insert_run(
        db_path=temp_db_path,
        run_id="run_20260715_100000_aaa",
        timestamp="2026-07-15T10:00:00",
        directive="ERP N400 analysis",
        status="completed",
        is_approved=True,
        data_path="/mnt/data/ds004408",
        name="n400-baseline",
        summary="Short summary for N400 baseline.",
    )
    insert_run(
        db_path=temp_db_path,
        run_id="run_20260715_110000_bbb",
        timestamp="2026-07-15T11:00:00",
        directive="Sensor PSD analysis",
        status="completed",
        is_approved=False,
        data_path="/mnt/data/sample.fif",
    )

    assert resolve_run_id(temp_db_path, "run_20260715_100000_aaa") == "run_20260715_100000_aaa"
    assert resolve_run_id(temp_db_path, "N400-BASELINE") == "run_20260715_100000_aaa"
    assert resolve_run_id(temp_db_path, "missing") is None

    with pytest.raises(ValueError, match="already exists"):
        update_run_name(temp_db_path, "run_20260715_110000_bbb", "N400-Baseline")

    assert update_run_name(temp_db_path, "run_20260715_110000_bbb", "psd-run") is True
    assert update_run_summary(temp_db_path, "run_20260715_110000_bbb", "PSD computed.") is True
    assert resolve_run_id(temp_db_path, "psd-run") == "run_20260715_110000_bbb"


def test_search_runs_and_delete_run(temp_db_path):
    """Verify multi-token search filtering and full deletion including checkpoints."""
    init_db(temp_db_path)
    conn = sqlite3.connect(temp_db_path)
    conn.execute("CREATE TABLE checkpoints (thread_id TEXT, data TEXT)")
    conn.execute("CREATE TABLE writes (thread_id TEXT, data TEXT)")
    conn.execute("INSERT INTO checkpoints VALUES ('run_a', 'cp')")
    conn.execute("INSERT INTO writes VALUES ('run_a', 'wr')")
    conn.commit()
    conn.close()

    insert_run(
        db_path=temp_db_path,
        run_id="run_a",
        timestamp="2026-07-15T10:00:00",
        directive="Auditory sensor PSD",
        status="completed",
        is_approved=True,
        data_path="/mnt/data/ds004408",
        name="auditory-psd",
        summary="Computed Welch PSD across 19 subjects.",
    )
    insert_run(
        db_path=temp_db_path,
        run_id="run_b",
        timestamp="2026-07-15T11:00:00",
        directive="Source localization",
        status="failed",
        is_approved=False,
        data_path="/mnt/data/ds004408",
        name="source-run",
    )

    assert len(search_runs(temp_db_path, q="welch auditory")) == 1
    assert search_runs(temp_db_path, q="auditory", approved_only=True)[0]["run_id"] == "run_a"
    assert len(search_runs(temp_db_path, status="failed")) == 1

    assert delete_run(temp_db_path, "run_a") is True
    assert delete_run(temp_db_path, "run_a") is False
    assert [r["run_id"] for r in list_runs(temp_db_path)] == ["run_b"]

    conn = sqlite3.connect(temp_db_path)
    assert conn.execute("SELECT * FROM checkpoints WHERE thread_id = 'run_a'").fetchall() == []
    assert conn.execute("SELECT * FROM writes WHERE thread_id = 'run_a'").fetchall() == []
    conn.close()


def test_prune_intermediate_checkpoints_keeps_only_latest(temp_db_path):
    """Verify intermediate checkpoint/write rows are pruned while keeping the latest state."""
    from src.web.db import prune_intermediate_checkpoints

    init_db(temp_db_path)
    conn = sqlite3.connect(temp_db_path)
    conn.execute("CREATE TABLE checkpoints (thread_id TEXT, checkpoint_id TEXT, data TEXT)")
    conn.execute("CREATE TABLE writes (thread_id TEXT, checkpoint_id TEXT, data TEXT)")
    for cid in ("cp_1", "cp_2", "cp_3"):
        conn.execute("INSERT INTO checkpoints VALUES ('run_a', ?, ?)", (cid, f"payload_{cid}"))
        conn.execute("INSERT INTO writes VALUES ('run_a', ?, ?)", (cid, f"write_{cid}"))
    conn.execute("INSERT INTO checkpoints VALUES ('run_b', 'cp_other', 'keep')")
    conn.commit()
    conn.close()

    pruned = prune_intermediate_checkpoints(temp_db_path, "run_a")
    assert pruned == 4

    conn = sqlite3.connect(temp_db_path)
    remaining_a = conn.execute("SELECT checkpoint_id FROM checkpoints WHERE thread_id = 'run_a'").fetchall()
    remaining_writes_a = conn.execute("SELECT checkpoint_id FROM writes WHERE thread_id = 'run_a'").fetchall()
    remaining_b = conn.execute("SELECT checkpoint_id FROM checkpoints WHERE thread_id = 'run_b'").fetchall()
    conn.close()

    assert remaining_a == [("cp_3",)]
    assert remaining_writes_a == [("cp_3",)]
    assert remaining_b == [("cp_other",)]


def test_busy_timeout_and_prune_all_stale_checkpoints(temp_db_path):
    """Verify busy_timeout PRAGMA and bulk pruning of orphaned/completed checkpoints."""
    from src.web.db import _get_connection, prune_all_stale_checkpoints

    init_db(temp_db_path)
    conn = _get_connection(temp_db_path)
    try:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] >= 5000
        conn.execute("CREATE TABLE checkpoints (thread_id TEXT, checkpoint_id TEXT, data TEXT)")
        conn.execute("CREATE TABLE writes (thread_id TEXT, checkpoint_id TEXT, data TEXT)")
        # Orphaned historical run (not in runs_index)
        conn.execute("INSERT INTO checkpoints VALUES ('orphan_run', 'cp_1', 'old')")
        conn.execute("INSERT INTO writes VALUES ('orphan_run', 'cp_1', 'old_w')")
        # Completed run with 2 checkpoints
        conn.execute("INSERT INTO checkpoints VALUES ('done_run', 'cp_1', 'c1')")
        conn.execute("INSERT INTO checkpoints VALUES ('done_run', 'cp_2', 'c2')")
        # Active run with 2 checkpoints (must be untouched)
        conn.execute("INSERT INTO checkpoints VALUES ('active_run', 'cp_1', 'a1')")
        conn.execute("INSERT INTO checkpoints VALUES ('active_run', 'cp_2', 'a2')")
        conn.commit()
    finally:
        conn.close()

    insert_run(temp_db_path, "done_run", "2026-12-14T10:00:00", "Done", "completed", True, "/mnt/data/a.fif")
    insert_run(temp_db_path, "active_run", "2026-12-14T10:05:00", "Active", "executor", None, "/mnt/data/b.fif")

    deleted = prune_all_stale_checkpoints(temp_db_path)
    assert deleted == 3

    conn = _get_connection(temp_db_path)
    try:
        assert conn.execute("SELECT thread_id FROM checkpoints WHERE thread_id = 'orphan_run'").fetchall() == []
        assert conn.execute("SELECT checkpoint_id FROM checkpoints WHERE thread_id = 'done_run'").fetchall() == [("cp_2",)]
        assert len(conn.execute("SELECT checkpoint_id FROM checkpoints WHERE thread_id = 'active_run'").fetchall()) == 2
    finally:
        conn.close()


def test_sync_past_runs_handles_duplicate_names_gracefully(temp_db_path, tmp_path):
    """Verify sync_past_runs falls back to name=None instead of dropping a conflicting-name run."""
    init_db(temp_db_path)
    output_dir = tmp_path / "output"
    for tid in ("run_dup_1", "run_dup_2"):
        rdir = output_dir / tid
        rdir.mkdir(parents=True)
        (rdir / "run_memory.json").write_text(
            json.dumps({
                "thread_id": tid,
                "timestamp": f"2026-12-14T10:00:0{tid[-1]}",
                "user_directive": f"Dir {tid}",
                "is_approved": True,
                "data_path": "/mnt/data/sample.fif",
                "name": "shared-name",
            })
        )

    sync_past_runs(temp_db_path, str(output_dir))
    runs = {r["run_id"]: r for r in list_runs(temp_db_path)}
    assert set(runs.keys()) == {"run_dup_1", "run_dup_2"}
    names = sorted(r["name"] or "" for r in runs.values())
    assert names == ["", "shared-name"]


def test_db_lineage_and_templates_persistence_and_migration(temp_db_path):
    """Verify lineage IDs, template flags, templates_only filtering, and legacy schema migration."""
    from src.web.db import update_run_reference_lineage, update_run_template

    conn = sqlite3.connect(temp_db_path)
    conn.execute(
        """
        CREATE TABLE runs_index (
            run_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            directive TEXT NOT NULL,
            status TEXT NOT NULL,
            is_approved INTEGER,
            data_path TEXT NOT NULL,
            name TEXT,
            summary TEXT,
            failure_reason TEXT
        )
        """
    )
    conn.commit()
    conn.close()

    init_db(temp_db_path)
    insert_run(
        db_path=temp_db_path,
        run_id="run_parent_1",
        timestamp="2026-12-16T09:00:00",
        directive="Parent",
        status="completed",
        is_approved=True,
        data_path="/mnt/data/a.fif",
        name="alpha-template",
        is_template=True,
    )
    insert_run(
        db_path=temp_db_path,
        run_id="run_child_1",
        timestamp="2026-12-16T09:05:00",
        directive="Child",
        status="completed",
        is_approved=True,
        data_path="/mnt/data/b.fif",
        reference_run_id="run_parent_1",
        reference_run_ids=["run_parent_1", "run_parent_2"],
    )

    child = get_run_by_id(temp_db_path, "run_child_1")
    assert child["reference_run_id"] == "run_parent_1"
    assert child["reference_run_ids"] == ["run_parent_1", "run_parent_2"]
    assert child["is_template"] is False

    tpls = search_runs(temp_db_path, templates_only=True)
    assert [r["run_id"] for r in tpls] == ["run_parent_1"]

    assert update_run_template(temp_db_path, "run_child_1", True) is True
    assert get_run_by_id(temp_db_path, "run_child_1")["is_template"] is True
    assert update_run_reference_lineage(temp_db_path, "run_child_1", "run_parent_2") is True
    assert get_run_by_id(temp_db_path, "run_child_1")["reference_run_id"] == "run_parent_2"
    assert get_run_by_id(temp_db_path, "run_child_1")["reference_run_ids"] == ["run_parent_2"]


def test_db_study_tag_migration_filter_and_update(temp_db_path):
    """Verify study_tag migration, exact case-insensitive filter, search, and update."""
    from src.web.db import update_run_study_tag

    conn = sqlite3.connect(temp_db_path)
    conn.execute(
        """
        CREATE TABLE runs_index (
            run_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            directive TEXT NOT NULL,
            status TEXT NOT NULL,
            is_approved INTEGER,
            data_path TEXT NOT NULL,
            name TEXT,
            summary TEXT,
            failure_reason TEXT,
            reference_run_id TEXT,
            reference_run_ids TEXT,
            is_template INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.commit()
    conn.close()

    init_db(temp_db_path)
    insert_run(
        db_path=temp_db_path,
        run_id="run_tag_1",
        timestamp="2026-12-20T10:00:00",
        directive="ERP oddball",
        status="completed",
        is_approved=True,
        data_path="/mnt/data/a.fif",
        study_tag="pilot-n20",
    )
    insert_run(
        db_path=temp_db_path,
        run_id="run_tag_2",
        timestamp="2026-12-20T10:05:00",
        directive="Resting PSD",
        status="completed",
        is_approved=True,
        data_path="/mnt/data/b.fif",
        study_tag="rest-cohort",
    )

    assert [r["run_id"] for r in search_runs(temp_db_path, study_tag="PILOT-N20")] == ["run_tag_1"]
    assert [r["run_id"] for r in search_runs(temp_db_path, q="rest-cohort")] == ["run_tag_2"]
    assert update_run_study_tag(temp_db_path, "run_tag_2", "pilot-n20") is True
    assert len(search_runs(temp_db_path, study_tag="pilot-n20")) == 2

