"""The opt-out flip-back: purged under ``sessions.trigram: false``, then ``true`` again.

``test_fts_trigram_optout.py`` covers the purge and the stable-absence arcs; the flip
back on is the remaining one. A reopened store must rebuild the family AND backfill
the rows dropped by the purge — a resurrection without backfill would silently zero
CJK/substring hits while everything looks present.
"""

import sqlite3

import pytest

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder


def _objects(conn, like):
    return sorted(
        row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE name LIKE ? "
            "AND type IN ('table','view','trigger')", (like,),
        )
    )


def test_flip_back_rebuilds_the_family_and_backfills_purged_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(_schema, "_fts_trigram_opted_out", lambda: False)
    db_path = tmp_path / "state.db"

    holder = StoreHolder(db_path=db_path)
    try:
        conn = holder._conn
        conn.execute("INSERT INTO sessions(id, source, started_at) VALUES('s1','cli',1)")
        conn.execute(
            "INSERT INTO messages(session_id, role, content, timestamp) "
            "VALUES('s1','user',?,1)",
            ("hello CJK你好世界",),
        )
        conn.commit()
    finally:
        holder.close()

    # Opt out: the next open purges the family.
    monkeypatch.setattr(_schema, "_fts_trigram_opted_out", lambda: True)
    holder = StoreHolder(db_path=db_path)
    try:
        conn = holder._conn
        assert _objects(conn, "messages_fts_trigram%") == []
        # Word search keeps answering while the family is gone.
        assert conn.execute(
            "SELECT count(*) FROM messages_fts WHERE messages_fts MATCH 'hello'"
        ).fetchone()[0] == 1
    finally:
        holder.close()

    # Flip back on: the family returns, the pre-purge row must come back with it.
    monkeypatch.setattr(_schema, "_fts_trigram_opted_out", lambda: False)
    holder = StoreHolder(db_path=db_path)
    try:
        conn = holder._conn
        assert len(_objects(conn, "messages_fts_trigram%")) == 9
        assert conn.execute(
            "SELECT count(*) FROM messages_fts_trigram"
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT count(*) FROM messages_fts_trigram "
            "WHERE messages_fts_trigram MATCH '你好世'"
        ).fetchone()[0] == 1
        # The synchronous rebuild covered everything: no deferred markers linger.
        assert conn.execute(
            "SELECT count(*) FROM state_meta WHERE key IN "
            "('fts_rebuild_high_water','fts_rebuild_progress')"
        ).fetchone()[0] == 0
    finally:
        holder.close()
