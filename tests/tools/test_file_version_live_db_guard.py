"""_file_version must not hash a database this process holds open (#162877).

Closing any descriptor of a file cancels every POSIX lock this process holds on
it (sqlite.org howtocorrupt.html §2.2). ``_file_version`` opens the live path
in-process to hash it for the full-write baseline; on a live SQLite database
that drops the connection's SHARED lock, so another process's close can then
checkpoint and delete the WAL under the live process. The tracked-connection
registry (``hermes_cli.sqlite_safe_read``) already knows which paths this
process holds open — ``offline_file_access``/``has_live_connection`` decide
when raw byte I/O on a live database is safe — but the baseline hash never
asked it. ``_file_version`` now skips live databases: no baseline is recorded
and ``write_file``'s staleness gate stays conservatively closed, which is
exactly the treatment an un-baselineable file already gets when it vanishes
mid-read.
"""

import os
import sqlite3
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from tools import file_tools_read_tracking as tracking


def _tracked(db: Path):
    from hermes_cli.sqlite_safe_read import track_connection
    track_connection(db)


def _untracked(db: Path):
    from hermes_cli.sqlite_safe_read import untrack_connection
    untrack_connection(db)


def test_file_version_skips_live_tracked_database(tmp_path):
    """A live tracked database gets no version (no in-process hash open); after
    the connection closes the path hashes normally again."""
    db = tmp_path / "state.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (x INTEGER)")
    con.commit()
    _tracked(db)
    try:
        assert tracking._file_version(str(db)) is None
    finally:
        con.close()
        _untracked(db)
    assert tracking._file_version(str(db)) is not None


def test_file_version_untracked_database_still_hashes(tmp_path):
    """Plain files (and untracked databases) keep their baseline hash."""
    plain = tmp_path / "notes.md"
    plain.write_text("hello")
    assert tracking._file_version(str(plain)) is not None


LINUX = sys.platform.startswith("linux") and os.path.exists("/proc/locks")


@pytest.mark.skipif(not LINUX, reason="POSIX lock table is Linux-only (/proc/locks)")
def test_hashing_live_database_cancels_this_process_sqlite_lock(tmp_path):
    """End-to-end proof of the #162877 route: a process holding a SQLite lock
    loses it by calling the unguarded ``_file_version`` (control shows the lock
    survives without the call). The child here imports the module from this
    checkout, exactly like the gateway's tool thread."""
    child_src = textwrap.dedent("""
        import os, sqlite3, sys, time
        from pathlib import Path
        db, ready, call_it = sys.argv[1], sys.argv[2], sys.argv[3] == "call"
        sys.path.insert(0, sys.argv[4])
        from tools import file_tools_read_tracking as tracking
        con = sqlite3.connect(db)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("CREATE TABLE IF NOT EXISTS t (x INTEGER)")
        con.execute("BEGIN")
        con.execute("INSERT INTO t VALUES (1)")  # uncommitted: holds the read mark
        ino = os.stat(db).st_ino
        if call_it:
            tracking._file_version(db)
        shared = False
        for _ in range(50):
            for line in open("/proc/locks"):
                p = line.split()
                if p[1] == "POSIX" and p[4] == str(os.getpid()) and p[5].endswith(":%d" % ino):
                    shared = True
            if shared:
                break
            time.sleep(0.1)
        Path(ready).write_text("locked" if shared else "unlocked")
        time.sleep(3)  # window for the parent to open+close the database
        Path(ready).write_text(("locked" if shared else "unlocked") + "-after")
        con.rollback()
        con.close()
    """)
    checkout = str(Path(__file__).resolve().parents[2])
    for call in (False, True):  # control first: without the call the lock survives
        ready = tmp_path / f"ready-{call}"
        proc = subprocess.Popen(
            [sys.executable, "-c", child_src, str(tmp_path / f"live-{call}.db"),
             str(ready), str(call), checkout],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            if ready.exists():
                break
            time.sleep(0.1)
        state = ready.read_text() if ready.exists() else "missing"
        assert state == "locked", f"child never took a visible POSIX lock ({call=})"
        db = sqlite3.connect(tmp_path / f"live-{call}.db")  # process B: open…
        db.close()                                          # …and close
        for _ in range(100):
            if ready.read_text().endswith("-after"):
                break
            time.sleep(0.1)
        proc.wait(timeout=30)
        after = ready.read_text().replace("-after", "")
        if call:
            assert after == "unlocked", "the hash call must cancel the SQLite lock"
        else:
            assert after == "locked", "control: without the call the lock must survive"
