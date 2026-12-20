from contextlib import contextmanager
import json
import logging
import os
import sqlite3
from typing import Optional, List, Dict, Any

logger = logging.getLogger("eeg_agent.web.db")


def _get_connection(db_path: str) -> sqlite3.Connection:
    """Return a database connection with busy_timeout configured."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


@contextmanager
def _db_connection(db_path: str):
    """Open a SQLite connection, commit/rollback transaction, and always close it."""
    conn = _get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _reclaim_sqlite_space(db_path: str, allow_full_vacuum: bool = False) -> None:
    """Reclaim freed pages using incremental vacuum (or full VACUUM when needed)."""
    if not os.path.exists(db_path):
        return
    conn = None
    try:
        conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        mode_row = conn.execute("PRAGMA auto_vacuum").fetchone()
        mode = mode_row[0] if mode_row else 0
        if allow_full_vacuum:
            if mode != 2:
                conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            conn.execute("VACUUM")
        elif mode == 2:
            conn.execute("PRAGMA incremental_vacuum")
    except sqlite3.OperationalError as e:
        logger.debug("Skipped SQLite space reclamation on %s: %s", db_path, e)
    finally:
        if conn is not None:
            conn.close()

def _normalize_name(name: Optional[str]) -> Optional[str]:
    """Strip whitespace from a run name and normalize empty strings to None."""
    if name is None:
        return None
    cleaned = name.strip()
    return cleaned if cleaned else None


def _normalize_reference_ids(
    reference_run_id: Optional[str] = None,
    reference_run_ids: Optional[List[str]] = None,
) -> tuple[Optional[str], List[str], Optional[str]]:
    """Normalize primary and list reference run IDs preserving unique order."""
    seen: set[str] = set()
    clean_ids: List[str] = []
    candidates: List[str] = []
    if isinstance(reference_run_id, str) and reference_run_id.strip():
        candidates.append(reference_run_id.strip())
    for item in reference_run_ids or []:
        if isinstance(item, str) and item.strip():
            candidates.append(item.strip())
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            clean_ids.append(cand)
    primary = clean_ids[0] if clean_ids else None
    serialized = json.dumps(clean_ids) if clean_ids else None
    return primary, clean_ids, serialized


def _parse_reference_ids(raw_json: Any, primary_id: Optional[str]) -> List[str]:
    """Parse stored JSON list of reference run IDs cleanly with fallback to primary_id."""
    parsed_list: List[str] = []
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            loaded = json.loads(raw_json)
            if isinstance(loaded, list):
                parsed_list = [str(x).strip() for x in loaded if isinstance(x, str) and x.strip()]
        except Exception:
            parsed_list = []
    elif isinstance(raw_json, list):
        parsed_list = [str(x).strip() for x in raw_json if isinstance(x, str) and x.strip()]
    if not parsed_list and primary_id:
        return [primary_id]
    return parsed_list


def _row_to_run_dict(row: tuple) -> Dict[str, Any]:
    """Convert a runs_index SELECT row into a dictionary."""
    approved_val = row[4]
    is_approved = None
    if approved_val is not None:
        is_approved = True if approved_val == 1 else False

    reference_run_id = row[9] if len(row) > 9 else None
    raw_ref_ids = row[10] if len(row) > 10 else None
    is_template_val = row[11] if len(row) > 11 else 0
    study_tag = row[12] if len(row) > 12 else None

    return {
        "run_id": row[0],
        "timestamp": row[1],
        "directive": row[2],
        "status": row[3],
        "is_approved": is_approved,
        "data_path": row[5],
        "name": row[6] if len(row) > 6 else None,
        "summary": row[7] if len(row) > 7 else None,
        "failure_reason": row[8] if len(row) > 8 else None,
        "reference_run_id": reference_run_id,
        "reference_run_ids": _parse_reference_ids(raw_ref_ids, reference_run_id),
        "is_template": bool(is_template_val) if is_template_val is not None else False,
        "study_tag": study_tag,
    }


_RUN_SELECT_COLS = (
    "run_id, timestamp, directive, status, is_approved, data_path, name, summary, "
    "failure_reason, reference_run_id, reference_run_ids, is_template, study_tag"
)


def init_db(db_path: str) -> None:
    """Initialize the runs index database, run schema migrations, and create indexes."""
    db_dir = os.path.dirname(os.path.abspath(db_path))
    os.makedirs(db_dir, exist_ok=True)
    
    with _db_connection(db_path) as conn:
        try:
            conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.OperationalError:
            pass
        conn.execute("""
            CREATE TABLE IF NOT EXISTS runs_index (
                run_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                directive TEXT NOT NULL,
                status TEXT NOT NULL,
                is_approved INTEGER, -- NULL, 0 (False), or 1 (True)
                data_path TEXT NOT NULL,
                name TEXT,
                summary TEXT,
                failure_reason TEXT,
                reference_run_id TEXT,
                reference_run_ids TEXT,
                is_template INTEGER NOT NULL DEFAULT 0,
                study_tag TEXT
            )
        """)
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(runs_index)").fetchall()
        }
        for col, ddl in (
            ("name", "TEXT"),
            ("summary", "TEXT"),
            ("failure_reason", "TEXT"),
            ("reference_run_id", "TEXT"),
            ("reference_run_ids", "TEXT"),
            ("is_template", "INTEGER NOT NULL DEFAULT 0"),
            ("study_tag", "TEXT"),
        ):
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE runs_index ADD COLUMN {col} {ddl}")
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_runs_name_unique
            ON runs_index(lower(name))
            WHERE name IS NOT NULL AND name != ''
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_runs_index_study_tag
            ON runs_index(lower(study_tag))
            WHERE study_tag IS NOT NULL AND study_tag != ''
            """
        )
        logger.info("Database schema initialized at %s", db_path)

def insert_run(
    db_path: str,
    run_id: str,
    timestamp: str,
    directive: str,
    status: str,
    is_approved: Optional[bool],
    data_path: str,
    name: Optional[str] = None,
    summary: Optional[str] = None,
    failure_reason: Optional[str] = None,
    reference_run_id: Optional[str] = None,
    reference_run_ids: Optional[List[str]] = None,
    is_template: bool = False,
    study_tag: Optional[str] = None,
) -> None:
    """Insert a new run record into the database."""
    approved_val = None
    if is_approved is not None:
        approved_val = 1 if is_approved else 0
    clean_name = _normalize_name(name)
    clean_tag = _normalize_name(study_tag)
    primary_ref, _, ref_ids_json = _normalize_reference_ids(reference_run_id, reference_run_ids)
    template_val = 1 if is_template else 0
        
    with _db_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO runs_index 
            (run_id, timestamp, directive, status, is_approved, data_path, name, summary, failure_reason, reference_run_id, reference_run_ids, is_template, study_tag)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                timestamp,
                directive,
                status,
                approved_val,
                data_path,
                clean_name,
                summary,
                failure_reason,
                primary_ref,
                ref_ids_json,
                template_val,
                clean_tag,
            ),
        )
        logger.info("Inserted/updated run %s into index with status: %s", run_id, status)

def update_run_status(
    db_path: str,
    run_id: str,
    status: str,
    is_approved: Optional[bool] = None,
    failure_reason: Optional[str] = None,
) -> None:
    """Update status and optionally is_approved / failure_reason for a run."""
    assignments = ["status = ?"]
    params: List[Any] = [status]
    if is_approved is not None:
        assignments.append("is_approved = ?")
        params.append(1 if is_approved else 0)
    if failure_reason is not None:
        assignments.append("failure_reason = ?")
        params.append(failure_reason)
    params.append(run_id)

    with _db_connection(db_path) as conn:
        conn.execute(
            f"UPDATE runs_index SET {', '.join(assignments)} WHERE run_id = ?",
            params,
        )
        logger.info("Updated run %s status to: %s", run_id, status)


def resolve_run_id(db_path: str, identifier: str) -> Optional[str]:
    """Resolve either an exact run_id or a case-insensitive run name to a run_id."""
    ident = (identifier or "").strip()
    if not ident:
        return None
    try:
        with _db_connection(db_path) as conn:
            row = conn.execute(
                "SELECT run_id FROM runs_index WHERE run_id = ?",
                (ident,),
            ).fetchone()
            if row:
                return row[0]
            row = conn.execute(
                "SELECT run_id FROM runs_index WHERE lower(name) = lower(?) AND name IS NOT NULL AND name != ''",
                (ident,),
            ).fetchone()
            return row[0] if row else None
    except sqlite3.OperationalError as e:
        logger.error("Failed to resolve run identifier '%s': %s", ident, e)
        return None


def update_run_name(db_path: str, run_id: str, name: Optional[str]) -> bool:
    """Update a run's human-readable name. Raises ValueError if name is already in use."""
    clean_name = _normalize_name(name)
    try:
        with _db_connection(db_path) as conn:
            cursor = conn.execute(
                "UPDATE runs_index SET name = ? WHERE run_id = ?",
                (clean_name, run_id),
            )
            return (cursor.rowcount or 0) > 0
    except sqlite3.IntegrityError as e:
        raise ValueError(f"Run name '{clean_name}' already exists.") from e


def update_run_summary(db_path: str, run_id: str, summary: Optional[str]) -> bool:
    """Update a run's short summary in runs_index."""
    with _db_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE runs_index SET summary = ? WHERE run_id = ?",
            (summary, run_id),
        )
        return (cursor.rowcount or 0) > 0


def update_run_template(db_path: str, run_id: str, is_template: bool) -> bool:
    """Update whether a run is pinned as a reusable protocol template."""
    with _db_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE runs_index SET is_template = ? WHERE run_id = ?",
            (1 if is_template else 0, run_id),
        )
        return (cursor.rowcount or 0) > 0


def update_run_study_tag(db_path: str, run_id: str, study_tag: Optional[str]) -> bool:
    """Update a run's optional study/project tag."""
    clean_tag = _normalize_name(study_tag)
    with _db_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE runs_index SET study_tag = ? WHERE run_id = ?",
            (clean_tag, run_id),
        )
        return (cursor.rowcount or 0) > 0


def update_run_reference_lineage(
    db_path: str,
    run_id: str,
    reference_run_id: Optional[str],
    reference_run_ids: Optional[List[str]] = None,
) -> bool:
    """Persist reference lineage IDs for a run."""
    primary_ref, _, ref_ids_json = _normalize_reference_ids(reference_run_id, reference_run_ids)
    with _db_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE runs_index SET reference_run_id = ?, reference_run_ids = ? WHERE run_id = ?",
            (primary_ref, ref_ids_json, run_id),
        )
        return (cursor.rowcount or 0) > 0


def search_runs(
    db_path: str,
    q: Optional[str] = None,
    status: Optional[str] = None,
    approved_only: bool = False,
    templates_only: bool = False,
    study_tag: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query runs_index with optional multi-token search and status/approval/template/tag filters."""
    clauses: List[str] = []
    params: List[Any] = []

    if q and q.strip():
        for token in q.strip().lower().split():
            like_val = f"%{token}%"
            clauses.append(
                "("
                "lower(run_id) LIKE ? OR "
                "lower(COALESCE(name, '')) LIKE ? OR "
                "lower(directive) LIKE ? OR "
                "lower(COALESCE(summary, '')) LIKE ? OR "
                "lower(data_path) LIKE ? OR "
                "lower(COALESCE(study_tag, '')) LIKE ?"
                ")"
            )
            params.extend([like_val] * 6)

    if status and status.strip():
        clauses.append("status = ?")
        params.append(status.strip())

    if approved_only:
        clauses.append("is_approved = 1")

    if templates_only:
        clauses.append("is_template = 1")

    if study_tag and study_tag.strip():
        clauses.append("lower(COALESCE(study_tag, '')) = lower(?)")
        params.append(study_tag.strip())

    sql = f"SELECT {_RUN_SELECT_COLS} FROM runs_index"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY timestamp DESC"

    runs: List[Dict[str, Any]] = []
    try:
        with _db_connection(db_path) as conn:
            cursor = conn.execute(sql, params)
            for row in cursor.fetchall():
                runs.append(_row_to_run_dict(row))
    except sqlite3.OperationalError as e:
        logger.error("Failed to search runs_index: %s", e)
    return runs


def list_runs(db_path: str) -> List[Dict[str, Any]]:
    """Retrieve all runs from the database sorted by timestamp descending."""
    return search_runs(db_path)


def get_run_by_id(db_path: str, run_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a single run record by its ID, or None if not found."""
    try:
        with _db_connection(db_path) as conn:
            cursor = conn.execute(
                f"SELECT {_RUN_SELECT_COLS} FROM runs_index WHERE run_id = ?",
                (run_id,),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return _row_to_run_dict(row)
    except sqlite3.OperationalError as e:
        logger.error("Failed to query run %s: %s", run_id, e)
        return None


def delete_run(db_path: str, run_id: str) -> bool:
    """Delete a run from runs_index, clean up checkpoint rows, and reclaim SQLite space."""
    deleted_any_checkpoints = False
    with _db_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM runs_index WHERE run_id = ?", (run_id,))
        deleted = (cursor.rowcount or 0) > 0
        for table in ("checkpoints", "writes"):
            try:
                res = conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (run_id,))
                if (res.rowcount or 0) > 0:
                    deleted_any_checkpoints = True
            except sqlite3.OperationalError:
                pass
    if deleted or deleted_any_checkpoints:
        _reclaim_sqlite_space(db_path, allow_full_vacuum=True)
        if deleted:
            logger.info("Deleted run %s from database index.", run_id)
    return deleted


def prune_intermediate_checkpoints(db_path: str, run_id: str) -> int:
    """
    Prune intermediate LangGraph checkpoint/write rows for a completed run,
    keeping only the latest checkpoint needed for state hydration.
    """
    if not os.path.exists(db_path):
        return 0
    pruned = 0
    try:
        with _db_connection(db_path) as conn:
            latest = conn.execute(
                "SELECT checkpoint_id FROM checkpoints WHERE thread_id = ? ORDER BY rowid DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if not latest:
                return 0
            keep_id = latest[0]
            for table in ("checkpoints", "writes"):
                try:
                    res = conn.execute(
                        f"DELETE FROM {table} WHERE thread_id = ? AND checkpoint_id != ?",
                        (run_id, keep_id),
                    )
                    pruned += res.rowcount or 0
                except sqlite3.OperationalError:
                    pass
    except sqlite3.OperationalError:
        return 0

    if pruned > 0:
        _reclaim_sqlite_space(db_path, allow_full_vacuum=False)
        logger.info("Pruned %d intermediate checkpoint/write rows for run %s.", pruned, run_id)
    return pruned


def prune_all_stale_checkpoints(db_path: str) -> int:
    """
    Remove orphaned checkpoints/writes whose thread_id is no longer in runs_index,
    prune intermediate checkpoints for all terminal runs, and VACUUM freed space.
    """
    if not os.path.exists(db_path):
        return 0
    total_deleted = 0
    try:
        with _db_connection(db_path) as conn:
            has_cp = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoints'"
            ).fetchone()
            if not has_cp:
                return 0

            for table in ("checkpoints", "writes"):
                try:
                    res = conn.execute(
                        f"DELETE FROM {table} WHERE thread_id NOT IN (SELECT run_id FROM runs_index)"
                    )
                    total_deleted += res.rowcount or 0
                except sqlite3.OperationalError:
                    pass

            terminal_ids = [
                row[0]
                for row in conn.execute(
                    "SELECT run_id FROM runs_index WHERE status IN ('completed', 'failed')"
                ).fetchall()
            ]
            for run_id in terminal_ids:
                latest = conn.execute(
                    "SELECT checkpoint_id FROM checkpoints WHERE thread_id = ? ORDER BY rowid DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
                if not latest:
                    continue
                keep_id = latest[0]
                for table in ("checkpoints", "writes"):
                    try:
                        res = conn.execute(
                            f"DELETE FROM {table} WHERE thread_id = ? AND checkpoint_id != ?",
                            (run_id, keep_id),
                        )
                        total_deleted += res.rowcount or 0
                    except sqlite3.OperationalError:
                        pass
    except sqlite3.OperationalError as e:
        logger.error("Failed to prune stale checkpoints: %s", e)
        return 0

    if total_deleted > 0:
        _reclaim_sqlite_space(db_path, allow_full_vacuum=True)
        logger.info("Pruned %d stale/intermediate checkpoint rows from %s.", total_deleted, db_path)
    return total_deleted


def sync_past_runs(db_path: str, output_dir: str) -> None:
    """Synchronize past completed runs from the filesystem output directory into SQLite."""
    if not os.path.isdir(output_dir):
        return
        
    # Get set of run_ids and lowercase names currently indexed
    indexed_runs = set()
    used_names = set()
    try:
        with _db_connection(db_path) as conn:
            cursor = conn.execute("SELECT run_id, name FROM runs_index")
            for row in cursor.fetchall():
                indexed_runs.add(row[0])
                clean = _normalize_name(row[1])
                if clean:
                    used_names.add(clean.lower())
    except sqlite3.OperationalError:
        # Table might not exist yet if init_db wasn't called
        return

    logger.info("Starting synchronization of past runs from %s", output_dir)
    sync_count = 0
    
    for entry in sorted(os.listdir(output_dir)):
        run_dir = os.path.join(output_dir, entry)
        if not os.path.isdir(run_dir):
            continue
            
        # Skip if already in the index database
        if entry in indexed_runs:
            continue
            
        memory_path = os.path.join(run_dir, "run_memory.json")
        if os.path.exists(memory_path):
            try:
                with open(memory_path, "r", encoding="utf-8") as f:
                    mem = json.load(f)
                    
                run_id = mem.get("thread_id", entry)
                if run_id in indexed_runs:
                    continue
                timestamp = mem.get("timestamp", "")
                directive = mem.get("user_directive", "")
                is_approved = mem.get("is_approved", True)
                data_path = mem.get("data_path", "")
                name = _normalize_name(mem.get("name"))
                summary = mem.get("summary")

                if name and name.lower() in used_names:
                    logger.warning(
                        "Duplicate run name %r while syncing %s; indexing without name.",
                        name,
                        run_id,
                    )
                    name = None
                elif name:
                    used_names.add(name.lower())
                
                # Check status: default to completed
                status = "completed"

                insert_run(
                    db_path=db_path,
                    run_id=run_id,
                    timestamp=timestamp,
                    directive=directive,
                    status=status,
                    is_approved=is_approved,
                    data_path=data_path,
                    name=name,
                    summary=summary,
                    reference_run_id=mem.get("reference_run_id"),
                    reference_run_ids=mem.get("reference_run_ids"),
                    is_template=bool(mem.get("is_template", False)),
                    study_tag=mem.get("study_tag"),
                )
                indexed_runs.add(run_id)
                sync_count += 1
            except Exception as e:
                logger.error("Failed to synchronize run directory %s: %s", entry, e)
                
    if sync_count > 0:
        logger.info("Successfully synchronized %d past runs to the database index.", sync_count)


def mark_interrupted_runs(db_path: str, preserve_hitl: bool = True) -> int:
    """
    Mark non-terminal runs in `runs_index` as failed on startup.

    By default (`preserve_hitl=True`), runs paused at `awaiting_hitl` are
    preserved so they can be rehydrated from the LangGraph checkpointer after
    backend restarts.
    """
    excluded = (
        "('completed', 'failed', 'awaiting_hitl')"
        if preserve_hitl
        else "('completed', 'failed')"
    )
    try:
        with _db_connection(db_path) as conn:
            cursor = conn.execute(
                "UPDATE runs_index SET status = 'failed', failure_reason = COALESCE(failure_reason, 'interrupted') "
                f"WHERE status NOT IN {excluded}"
            )
            count = cursor.rowcount if cursor.rowcount is not None else 0
            if count > 0:
                logger.warning("Marked %d interrupted run(s) as failed on startup.", count)
            return count
    except sqlite3.OperationalError as e:
        logger.error("Failed to reconcile interrupted runs: %s", e)
        return 0
