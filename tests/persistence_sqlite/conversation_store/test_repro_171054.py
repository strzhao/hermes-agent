"""#171054 operator repro: merged non-summary assistant notices reappear after the final reply.

Issue's synthetic repro verbatim (seed = interrupted + two notices, later turn): a non-summary
merge keeps its head uid and the absorbed uid bookkeeping but changes the rows' content, so the
display reads ranked the merged row after the final reply. Both display read surfaces must agree
with the chronological seed: the full transcript (``include_compacted=True``) and the latest
display page (``get_messages(latest=True)``).
"""
import pytest

from persistence.sqlite.conversation._store.messages import (
    append_messages_batch,
    archive_and_compact,
    get_messages,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session
from session_rules.turns import _merge_consecutive_assistants


@pytest.fixture()
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture()
def db(store):
    return store.holder()


def test_merged_notices_do_not_reappear_after_final(db):
    sid = 'repro'
    create_session(db, sid, source='test')
    seed = [('user', 'first'), ('assistant', 'interrupted'),
            ('assistant', 'notice A'), ('assistant', 'notice B'),
            ('user', 'next'), ('assistant', 'final')]
    append_messages_batch(db, sid, [
        dict(role=r, content=c, timestamp=100.0 + i)
        for i, (r, c) in enumerate(seed)
    ])
    history = get_messages_as_conversation(db, sid, include_row_ids=True)
    merged, repairs = _merge_consecutive_assistants(history)
    assert repairs == 2
    archive_and_compact(db, sid, merged)
    # Read surface 1: the full transcript, compacted rows included.
    texts = [m['content'] for m in get_messages_as_conversation(
        db, sid, include_row_ids=True, include_compacted=True)]
    assert texts[-1] == 'final', texts
    assert '\n'.join(texts) == '\n'.join(c for _, c in seed), texts
    # Read surface 2: the latest display page — the same storage must page the final reply last too.
    page_texts = [m['content'] for m in get_messages(
        db, sid, include_compacted=True, latest=True, limit=10)]
    assert page_texts[-1] == 'final', page_texts
    assert '\n'.join(page_texts) == '\n'.join(c for _, c in seed), page_texts
