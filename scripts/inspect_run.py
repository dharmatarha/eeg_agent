#!/usr/bin/env python3
"""
EEG-ADK Run Inspection Utility.

This script queries the SQLite checkpoints database (default: logs/checkpoints.sqlite)
to view, list, and debug previous execution runs. It retrieves states serialized by
LangGraph's SqliteSaver, formatting and displaying details like:
- User directive and input data paths.
- Raw metadata extracted from the dataset headers.
- The generated Analysis Plan.
- Sandbox code execution traces (code blocks, execution logs, status).
- Critic reviews, approvals, and error counts.

Usage:
    python scripts/inspect_run.py --list
    python scripts/inspect_run.py --thread-id run_YYYYMMDD_HHMMSS_uuid
"""

import os
import sys
import json
import sqlite3
import argparse
from langgraph.checkpoint.sqlite import SqliteSaver

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.web.db import get_run_by_id, resolve_run_id

def main():
    """
    Parse command line arguments, establish connection to the SQLite checkpoints
    database, fetch available runs, and print the detailed overview of the selected
    run. If no run ID is provided, displays an interactive run selection prompt.
    """
    parser = argparse.ArgumentParser(description="Inspect EEG-ADK Multi-Agent run history and checkpoints.")
    parser.add_argument("-t", "--thread-id", help="The Thread ID of the run to inspect.")
    parser.add_argument("-l", "--list", action="store_true", help="List all available runs in the database.")
    parser.add_argument("-c", "--show-code", action="store_true", help="Print the executed Python code blocks and logs.")
    parser.add_argument("-p", "--show-plan", action="store_true", help="Print the generated Analysis Plan.")
    parser.add_argument("-d", "--db-path", default="logs/checkpoints.sqlite", help="Path to the checkpoints SQLite database.")
    
    args = parser.parse_args()
    
    # Verify that the SQLite checkpoints database exists before opening
    if not os.path.exists(args.db_path):
        print(f"Error: Database file not found at '{args.db_path}'")
        sys.exit(1)
        
    conn = sqlite3.connect(args.db_path)
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        saver = SqliteSaver(conn)

        # Query distinct thread IDs from the database to identify distinct runs
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT DISTINCT thread_id FROM checkpoints")
            thread_ids = [row[0] for row in cursor.fetchall()]
        except sqlite3.OperationalError as e:
            print(f"Error querying database: {e}")
            sys.exit(1)

        if not thread_ids:
            print("No runs found in the checkpoints database.")
            sys.exit(0)

        # Sort thread_ids. Our format is run_YYYYMMDD_HHMMSS_uuid, which sorts chronologically.
        # We sort in descending order (most recent first).
        thread_ids.sort(reverse=True)

        selected_thread_id = args.thread_id
        if selected_thread_id:
            selected_thread_id = resolve_run_id(args.db_path, selected_thread_id) or selected_thread_id

        # List runs and prompt the user if they didn't specify a thread-id
        if not selected_thread_id or args.list:
            print("\n=== Available Runs (Most Recent First) ===")
            runs = []
            for idx, tid in enumerate(thread_ids):
                config = {"configurable": {"thread_id": tid}}
                checkpoint_tuple = saver.get(config)
                run_meta = get_run_by_id(args.db_path, tid) or {}
                directive = "N/A"
                if checkpoint_tuple:
                    channel_values = checkpoint_tuple.get("channel_values", {})
                    directive = channel_values.get("user_directive", "N/A")
                    # Truncate directive for cleaner console layout if too long
                    if len(directive) > 60:
                        directive = directive[:57] + "..."
                runs.append((tid, directive))
                name_suffix = f" ({run_meta['name']})" if run_meta.get("name") else ""
                tpl_badge = " [TEMPLATE]" if run_meta.get("is_template") else ""
                print(f"[{idx + 1}] Thread: {tid}{name_suffix}{tpl_badge}")
                if run_meta.get("reference_run_ids"):
                    print(f"    Derived from: {', '.join(run_meta['reference_run_ids'])}")
                print(f"    Directive: {directive}")
                if run_meta.get("summary"):
                    print(f"    Summary: {run_meta['summary']}")
                print("-" * 50)

            if args.list:
                sys.exit(0)

            # Prompt the user to select from the list
            user_choice = input(f"\nSelect a run number (1-{len(thread_ids)}) [default: 1]: ").strip()
            if not user_choice:
                selected_thread_id = thread_ids[0]
            else:
                try:
                    choice_idx = int(user_choice) - 1
                    if 0 <= choice_idx < len(thread_ids):
                        selected_thread_id = thread_ids[choice_idx]
                    else:
                        print("Invalid run number. Defaulting to most recent.")
                        selected_thread_id = thread_ids[0]
                except ValueError:
                    print("Invalid input. Defaulting to most recent.")
                    selected_thread_id = thread_ids[0]

        # Fetch and inspect the selected thread checkpoint state
        config = {"configurable": {"thread_id": selected_thread_id}}
        checkpoint_tuple = saver.get(config)

        if not checkpoint_tuple:
            print(f"Error: No checkpoint data found for thread ID '{selected_thread_id}'")
            sys.exit(1)

        channel_values = checkpoint_tuple.get("channel_values", {})
        run_meta = get_run_by_id(args.db_path, selected_thread_id) or {}

        print("\n" + "=" * 60)
        print(f"         RUN OVERVIEW: {selected_thread_id}")
        if run_meta.get("name"):
            print(f"         NAME: {run_meta['name']}")
        if run_meta.get("is_template"):
            print("         TEMPLATE: Yes")
        print("=" * 60)
        if run_meta.get("summary"):
            print(f"\n* Summary:")
            print(f"  {run_meta['summary']}")
        if run_meta.get("reference_run_ids"):
            print(f"\n* Derived From:")
            print(f"  {', '.join(run_meta['reference_run_ids'])}")
        if channel_values.get("reuse_mode"):
            print(f"\n* Reuse Mode:")
            print(f"  {channel_values['reuse_mode']}")
        try:
            mem_file = os.path.join(_PROJECT_ROOT, "output", selected_thread_id, "run_memory.json")
            if os.path.exists(mem_file):
                with open(mem_file, "r", encoding="utf-8") as f_mem:
                    mem_data = json.load(f_mem)
                if isinstance(mem_data, dict) and isinstance(mem_data.get("methodology"), dict):
                    meth = mem_data["methodology"]
                    print("\n* Methodology:")
                    print(
                        f"  paradigm={meth.get('paradigm')}, "
                        f"bandpass={meth.get('preprocessing', {}).get('bandpass_hz')}, "
                        f"spectral={meth.get('spectral', {}).get('method')}, "
                        f"connectivity={meth.get('connectivity', {}).get('method')}"
                    )
        except Exception:
            pass

        print(f"\n* User Directive:")
        print(f"  {channel_values.get('user_directive', 'N/A')}")

        print(f"\n* Data Path:")
        print(f"  {channel_values.get('data_path', 'N/A')}")

        raw_meta = channel_values.get("raw_metadata", "{}")
        print(f"\n* Raw Metadata:")
        print(f"  {raw_meta.strip()}")

        # Display the Analysis Plan (full or preview mode)
        plan = channel_values.get("analysis_plan", "")
        plan_status = "Generated" if plan else "Not generated yet"
        print(f"\n* Analysis Plan ({plan_status}):")
        if plan:
            if args.show_plan:
                print("-" * 40)
                print(plan.strip())
                print("-" * 40)
            else:
                lines = plan.strip().split("\n")
                preview = "\n".join(lines[:5])
                print("-" * 40)
                print(preview)
                if len(lines) > 5:
                    print(f"... ({len(lines) - 5} more lines. Use -p or --show-plan to see the full plan) ...")
                print("-" * 40)

        # Executed Code Blocks Summary
        code_blocks = channel_values.get("executed_code_blocks", [])
        print(f"\n* Code Execution Summary:")
        print(f"  - Total blocks executed: {len(code_blocks)}")

        succeeded = sum(1 for b in code_blocks if not b.get("error", False))
        failed = sum(1 for b in code_blocks if b.get("error", False))
        print(f"  - Succeeded blocks: {succeeded}")
        print(f"  - Failed blocks: {failed}")

        # Print execution history on command line option or user confirmation
        if code_blocks and (args.show_code or input("\nShow executed code blocks and outputs? (y/n) [n]: ").strip().lower() == "y"):
            for idx, block in enumerate(code_blocks):
                status = "❌ Failed" if block.get("error", False) else "✅ Succeeded"
                iteration = block.get("iteration")
                iter_suffix = f" [Iteration {iteration}]" if iteration is not None else ""
                print(f"\n--- Code Block {idx + 1}{iter_suffix} ({status}) ---")
                print(block.get("code", "").strip())
                if block.get("error", False) or block.get("logs", "").strip():
                    print(f"\nLogs/Errors:")
                    print(block.get("logs", "").strip())
                print("-" * 40)

        # Visual Plots count
        plots = channel_values.get("generated_plots", [])
        print(f"\n* Generated Plots: {len(plots)}")

        # Critic review verdict and feedback details
        feedback = channel_values.get("critic_feedback", "")
        approved = channel_values.get("is_approved", False)
        verdict = "✅ APPROVED" if approved else "❌ REJECTED"
        print(f"\n* Critic Verdict: {verdict}")
        if feedback:
            print(f"  Feedback:")
            feedback_lines = feedback.strip().split("\n")
            preview_feedback = "\n".join(feedback_lines[:5])
            print("  " + preview_feedback.replace("\n", "\n  "))
            if len(feedback_lines) > 5:
                print(f"  ... ({len(feedback_lines) - 5} more lines of feedback) ...")

        print(f"\n* Error Count: {channel_values.get('error_count', 0)}")
        print(f"* Retry Count: {channel_values.get('retry_count', 0)}")
        print("=" * 60 + "\n")
    finally:
        conn.close()

if __name__ == "__main__":
    main()
