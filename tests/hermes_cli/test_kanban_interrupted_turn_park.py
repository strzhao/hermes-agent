import json
import os
from pathlib import Path

import pytest
from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.mark.parametrize("stale", [False, True])
def test_cancelled_turn_should_park(tmp_path, monkeypatch, stale):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kbd, "_worker_alive", lambda *args: False)
    monkeypatch.setattr(kb, "_worker_alive", lambda *args: False)
    monkeypatch.setattr(session_kanban, "_run_task_turns", lambda *args: {"interrupted": True})
    kb.init_db()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="partial work", assignee="worker")
        task = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}owner")
        kbd._set_worker_pid(conn, tid, os.getpid())
        context = {"db": str(kb.kanban_db_path()), "task_id": tid,
                   "run_id": task.current_run_id, "claim_lock": task.claim_lock}
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "worker_bound", {"pid": os.getpid(),
                "claim_lock": task.claim_lock, "started_at": "fingerprint"}, run_id=task.current_run_id)
        session_kanban._run_worker_turns(None, {"policy": {"kanban_json": json.dumps(context)}}, [])
        if stale:
            with kb.write_txn(conn):
                conn.execute("UPDATE task_runs SET started_at=1 WHERE id=?", (task.current_run_id,))
                conn.execute("UPDATE tasks SET last_heartbeat_at=1 WHERE id=?", (tid,))
            kbd.detect_stale_running(conn, stale_timeout_seconds=1, signal_fn=lambda *args: None)
        else:
            kbd.detect_crashed_workers(conn)
        row = kb.get_task(conn, tid)
        outcome = conn.execute("SELECT outcome FROM task_runs WHERE id=?", (task.current_run_id,)).fetchone()[0]
        assert (row.status, row.consecutive_failures, outcome) == ("blocked", 0, "blocked")
