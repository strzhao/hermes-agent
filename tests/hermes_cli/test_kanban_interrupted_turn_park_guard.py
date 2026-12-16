"""Guard: unverified interruption evidence must never park a task (#170766).

A worker exit of 130 is ambiguous — it is also the code a shell echoes when
SIGINT reaches it — so a bare ``worker_result`` receipt carrying only
``exit_code: 130`` proves nothing about a deliberate interruption. The crash
sweep may park a running card only when the receipt verifies as a *deliberate*
interrupt: the ``interrupted`` flag present AND the receipt bound to the very
claim (claim_lock + pid) that owned the dead worker. Either verification
 failing must fall through to the ordinary crash accounting:
``('ready', 1, 'crashed')``, one burned retry, card back on the board.
"""

import os
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c


@pytest.fixture
def dead_worker_env(monkeypatch):
    monkeypatch.setattr(kbd, "_worker_alive", lambda *args: False)
    monkeypatch.setattr(kb, "_worker_alive", lambda *args: False)
    monkeypatch.setattr(kbd, "_classify_worker_exit", lambda _pid: ("nonzero_exit", 130))
    monkeypatch.setattr(kbd, "_worker_log_exit_code", lambda *_a, **_k: None)


def _bare_130_result(claim_lock):
    """A bound receipt for exit 130, but with no ``interrupted`` key at all."""
    return {"exit_code": 130, "claim_lock": claim_lock, "pid": os.getpid()}


def _interrupted_mismatched_claim_result(claim_lock):
    """An ``interrupted`` receipt whose claim_lock names a different owner."""
    return {
        "exit_code": 130,
        "claim_lock": f"other-owner{claim_lock}",
        "pid": os.getpid(),
        "interrupted": True,
    }


@pytest.mark.parametrize(
    "worker_result_payload",
    [
        pytest.param(_bare_130_result, id="bare-130-no-interrupted-key"),
        pytest.param(_interrupted_mismatched_claim_result, id="interrupted-but-claim-mismatch"),
    ],
)
def test_unverified_interruption_evidence_never_parks(
    conn, dead_worker_env, worker_result_payload
):
    """A worker_result that fails the interruption verification stays a crash.

    The worker_bound receipt binds pid + claim_lock correctly in both arms —
    only the worker_result evidence is deficient (missing ``interrupted`` flag,
    or a claim_lock that points at another owner) — so the crash sweep must
    treat the exit as an ordinary crash, not park the card for review.
    """
    tid = kb.create_task(conn, title="ambiguous exit", assignee="w")
    task = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}owner")
    kbd._set_worker_pid(conn, tid, os.getpid())
    # Rewind started_at so the launch grace window doesn't skip the check.
    conn.execute("UPDATE tasks SET started_at = started_at - 9999 WHERE id=?", (tid,))
    conn.execute(
        "UPDATE task_runs SET started_at = started_at - 9999 WHERE task_id=?", (tid,)
    )
    with kb.write_txn(conn):
        kb._append_event(
            conn, tid, "worker_bound",
            {"pid": os.getpid(), "claim_lock": task.claim_lock,
             "started_at": "fingerprint"},
            run_id=task.current_run_id,
        )
        kb._append_event(
            conn, tid, "worker_result",
            worker_result_payload(task.claim_lock),
            run_id=task.current_run_id,
        )
    conn.commit()

    crashed = kbd.detect_crashed_workers(conn)
    assert tid in crashed, "crash sweep skipped a dead unverified-interrupt worker"

    row = kb.get_task(conn, tid)
    outcome = conn.execute(
        "SELECT outcome FROM task_runs WHERE id=?", (task.current_run_id,)
    ).fetchone()[0]
    assert (row.status, row.consecutive_failures, outcome) == ("ready", 1, "crashed"), (
        "unverified interruption evidence was parked (or mis-accounted) instead of "
        "falling through to ordinary crash accounting"
    )
