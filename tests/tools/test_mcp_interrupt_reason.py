"""System-produced interrupts must surface their real cause through the MCP poll
loop (#133539).

``_run_on_mcp_loop`` polls ``is_interrupted()`` while an MCP call is in flight and
used to raise ``InterruptedError("User sent a new message")`` for ANY interrupt —
including system-produced ones (terminal batch timeout, watchdog, lease loss) —
so a system stop was misattributed to the user. The cause must come from the
per-thread interrupt-cause channel, read with the same double-check semantics as
``is_interrupted()`` (current thread ident + ``acting_for_tid``).

The ``_dispatch`` catch that turns the raised error into a tool error must pass
the raised cause through instead of re-hardcoding the user-attributed wording.
"""

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest

from tools.context import acting_for_tid, set_interrupt
from tools.mcp import handlers, runtime

_POLL_TIMEOUT = 30.0
_UNUSED_TID = 9_999_999  # fake acting-for ident: a dict key no real thread holds


@pytest.fixture
def never_completing_call(monkeypatch):
    """Point the poll loop at a real running asyncio loop and hand it an MCP call
    that never completes, so the loop keeps polling until the interrupt trips."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    while not loop.is_running():
        time.sleep(0.01)  # health: allow HX013 -- bounded spin until the fresh loop's is_running() flips, typically subsecond
    monkeypatch.setattr(runtime, "_running_loop", lambda: loop)
    yield lambda: asyncio.sleep(3600)  # health: allow HX013 -- deliberate never-completing stand-in; the poll loop cancels the future, it never sleeps out
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


@pytest.fixture(autouse=True)
def _clean_interrupt_state():
    yield
    set_interrupt(False, threading.current_thread().ident)
    set_interrupt(False, _UNUSED_TID)


def test_system_produced_interrupt_reason_surfaces(never_completing_call):
    """A system producer's reason must reach the InterruptedError text verbatim."""
    set_interrupt(True, threading.current_thread().ident, reason="terminal batch timed out")

    with pytest.raises(InterruptedError) as excinfo:
        runtime._run_on_mcp_loop(never_completing_call, timeout=_POLL_TIMEOUT)

    assert str(excinfo.value) == "terminal batch timed out"


def test_user_interrupt_without_reason_keeps_generic_message(never_completing_call):
    """Counterpart invariant: a reason-less user interrupt keeps the generic text."""
    set_interrupt(True, threading.current_thread().ident)

    with pytest.raises(InterruptedError) as excinfo:
        runtime._run_on_mcp_loop(never_completing_call, timeout=_POLL_TIMEOUT)

    assert str(excinfo.value) == "User sent a new message"


def test_interrupt_reason_reachable_via_acting_for_tid(never_completing_call):
    """The interrupt may sit on the tid a deadline worker acts for — the cause read
    must cover that leg, mirroring ``is_interrupted()``."""
    token = acting_for_tid.set(_UNUSED_TID)
    try:
        set_interrupt(True, _UNUSED_TID, reason="watchdog tore the session down")

        with pytest.raises(InterruptedError) as excinfo:
            runtime._run_on_mcp_loop(never_completing_call, timeout=_POLL_TIMEOUT)
    finally:
        acting_for_tid.reset(token)

    assert str(excinfo.value) == "watchdog tore the session down"


def test_interrupt_reason_accessor_mirrors_is_interrupted_legs():
    """The accessor: None without an interrupt, current-thread leg, acting-for leg."""
    from tools.context import interrupt_reason

    assert interrupt_reason() is None

    set_interrupt(True, threading.current_thread().ident, reason="lease lost")
    try:
        assert interrupt_reason() == "lease lost"
    finally:
        set_interrupt(False, threading.current_thread().ident)

    token = acting_for_tid.set(_UNUSED_TID)
    try:
        set_interrupt(True, _UNUSED_TID, reason="watchdog fired")
        assert interrupt_reason() == "watchdog fired"
    finally:
        acting_for_tid.reset(token)


def test_dispatch_catch_surfaces_raised_reason(never_completing_call):
    """A raised reason must survive the ``_dispatch`` catch: the tool error carries
    the real cause, not the hardcoded user-attributed wording."""
    set_interrupt(True, threading.current_thread().ident, reason="terminal batch timed out")

    result = handlers._dispatch(
        "forge-double",
        SimpleNamespace(),
        "read_query",
        never_completing_call,
        _POLL_TIMEOUT,
        (),
        lambda exc: None,
    )

    assert "terminal batch timed out" in result


def test_dispatch_catch_keeps_legacy_text_without_reason(never_completing_call):
    """Counterpart invariant: a reason-less user interrupt keeps the user-attributed
    wording. The catch passes the raised text through verbatim (the poll loop's
    generic "User sent a new message"), so no attribution is invented or lost."""
    set_interrupt(True, threading.current_thread().ident)

    result = handlers._dispatch(
        "forge-double",
        SimpleNamespace(),
        "read_query",
        never_completing_call,
        _POLL_TIMEOUT,
        (),
        lambda exc: None,
    )

    assert json.loads(result)["error"] == "MCP call interrupted: User sent a new message"
