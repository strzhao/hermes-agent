"""An execute_code cell killed while its nested tool call waits on approval must not
have that approval's effect land afterwards (#139062).

Nested tool calls from a cell dispatch under a liveness token (local kernels bind the
cell's ``CellAuthority``; remote kernels and per-call sandboxes bind a per-cell flag).
When the cell times out, the kernel is killed and the token retired — the agent is told
the cell's state was lost. An approval answered after that point would land its write
with no living cell to attribute it to (the reporter's instance: a ``patch`` on
CLAUDE.md approved 70s after the cell's timeout landed anyway). The shared approval
wait therefore abandons a dead cell's prompt — withdrawn with the cell's death as the
cause, never a user deny — and a grant committed just before the death is observed is
voided rather than acted on.

Relocated from tests/tools/ during the 2026-12 rebase: the approval seam moved to the
``approval/`` package (#155269 window), so the file lives beside its siblings and
imports ``approval.gate`` / ``approval.context`` / ``approval.gateway_wait`` directly.
"""

import threading

import pytest

from approval import gate as mod
from approval import context as approval_context
from approval import gateway_wait as wait_mod

SESSION_KEY = "test-cell-death-approval"
APPROVAL = {"command": "patch CLAUDE.md", "description": "d",
            "pattern_key": "protected_instruction_file",
            "pattern_keys": ["protected_instruction_file"]}


@pytest.fixture
def gateway_session(monkeypatch):
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION_KEY)
    # ``--yolo`` is frozen at import from HERMES_YOLO_MODE; a host shell running yolo must not
    # auto-approve the gate under test (same guard as test_approval_cancelled_attribution).
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 60})
    monkeypatch.setattr(approval_context, "_fire_approval_hook", lambda name, **kw: None)
    yield
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()


def _run_gate_until_pending(liveness):
    """Start the real command gate under *liveness* on a worker thread (the role the
    cell's RPC thread plays); return (thread, holder) once the prompt is pending."""
    notified = threading.Event()
    mod.register_gateway_notify(SESSION_KEY, lambda _data: notified.set())
    holder = {}

    def worker():
        token = approval_context.set_current_cell_token(liveness)
        try:
            holder["result"] = mod.check_all_command_guards("rm -rf .git", "local")
        finally:
            approval_context.reset_current_cell_token(token)

    thread = threading.Thread(target=worker)
    thread.start()
    assert notified.wait(timeout=10), "approval was never enqueued"
    return thread, holder


def test_answer_landing_after_cell_death_finds_nothing_pending(gateway_session):
    """The reporter's timeline: the cell times out while its patch() waits on approval;
    the answer arrives later. The wait must already be withdrawn (fail-closed, the
    cell's death as the cause) and the late answer must hit no pending entry."""
    liveness = approval_context.CellLiveness()
    thread, holder = _run_gate_until_pending(liveness)
    liveness.retire()  # cell timeout: kernel killed, state reported lost
    try:
        thread.join(timeout=10)
        assert not thread.is_alive(), "the approval wait outlived its dead cell"
        result = holder["result"]
        assert result["approved"] is False
        assert result.get("user_consent") is False
        assert result["outcome"] == "cancelled"
        assert "execute_code cell" in result["message"]
        assert "denied by user" not in result["message"].lower()
        # The late answer resolves nothing: the prompt is gone.
        assert mod.resolve_gateway_approval(SESSION_KEY, "once") == 0
    finally:
        mod.resolve_gateway_approval(SESSION_KEY, "deny")  # release a wait that ignored the death
        thread.join(timeout=10)


def test_grant_committed_before_the_death_is_seen_is_voided(monkeypatch):
    """A coalesced leader resolved 'session' while the follower's cell was up; by the
    time the follower's wait thread runs, its cell is dead. Adopting the grant would
    land the effect unattributed."""
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    monkeypatch.setattr(wait_mod._ctx, "_fire_approval_hook", lambda name, **kw: None)
    leader = wait_mod._ApprovalEntry(APPROVAL)
    leader.result = "session"
    leader.event.set()
    mod._gateway_queues[SESSION_KEY] = [leader]

    liveness = approval_context.CellLiveness()
    liveness.retire()
    token = approval_context.set_current_cell_token(liveness)
    try:
        decision = wait_mod._await_gateway_decision(SESSION_KEY, lambda data: None, APPROVAL)
    finally:
        approval_context.reset_current_cell_token(token)
        mod._gateway_queues.pop(SESSION_KEY, None)
        mod._gateway_notify_cbs.pop(SESSION_KEY, None)
    assert decision["choice"] == "deny"
    assert "execute_code cell" in (decision.get("cancelled") or "")


def test_answer_observed_around_the_death_is_voided(monkeypatch):
    """The wait's own poll observes the user's committed answer (``"set"``) but the
    owning cell died in the settle window: the committed grant is voided — a deny
    carrying the cell's death, never a user deny. A live cell token leaves the same
    answer untouched."""
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    monkeypatch.setattr(wait_mod._ctx, "_fire_approval_hook", lambda name, **kw: None)

    def poll_with_answer(event, session_key, *, interrupt_log, timeout_s=None):
        # The user's /approve commits between enqueue and the poll returning.
        assert mod.resolve_gateway_approval(session_key, "once") == 1
        return "set"

    monkeypatch.setattr(wait_mod, "_poll_event", poll_with_answer)

    def decision_under(liveness):
        token = approval_context.set_current_cell_token(liveness)
        try:
            return wait_mod._await_gateway_decision(SESSION_KEY, lambda data: None, APPROVAL)
        finally:
            approval_context.reset_current_cell_token(token)
            mod._gateway_queues.pop(SESSION_KEY, None)
            mod._gateway_notify_cbs.pop(SESSION_KEY, None)

    dead = approval_context.CellLiveness()
    dead.retire()
    decision = decision_under(dead)
    assert decision["choice"] == "deny"
    assert "execute_code cell" in (decision.get("cancelled") or "")

    live = approval_context.CellLiveness()
    decision = decision_under(live)
    assert decision["choice"] == "once"
    assert decision.get("cancelled") is None


def test_live_cell_token_changes_nothing(gateway_session):
    """Healthy path: a live token leaves the approval flow exactly as it was."""
    liveness = approval_context.CellLiveness()
    thread, holder = _run_gate_until_pending(liveness)
    assert mod.resolve_gateway_approval(SESSION_KEY, "once") == 1
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert holder["result"]["approved"] is True


def test_cli_prompt_answer_voided_when_cell_dead(monkeypatch):
    """The CLI surface's blocking prompt cannot be retracted mid-render, but its answer
    is voided before the caller acts on it when the asking cell is already dead."""
    for k in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 60})
    from approval import prompt as prompt_mod
    liveness = approval_context.CellLiveness()
    liveness.retire()
    token = approval_context.set_current_cell_token(liveness)
    try:
        choice = prompt_mod.prompt_dangerous_approval(
            "patch CLAUDE.md", "d", approval_callback=lambda *a, **kw: "once")
    finally:
        approval_context.reset_current_cell_token(token)
    assert choice == "cancelled"
    assert "execute_code cell" in getattr(choice, "cause", choice)


def test_cell_authority_binds_itself_for_the_dispatch(monkeypatch):
    """The local-kernel binding: a dispatch under CellAuthority exposes that authority
    as the context's cell token for the call's whole duration."""
    from tools import code_kernel
    seen = {}

    def fake_dispatch(tool_name, tool_args, task_id, **identity):
        seen["token"] = approval_context._cell_token.get()
        return "ok"

    monkeypatch.setattr(code_kernel, "dispatch_sandbox_call", fake_dispatch)
    authority = code_kernel.CellAuthority("task-x")
    assert authority.dispatch("read_file", {"path": "/tmp/x"}) == "ok"
    assert seen["token"] is authority
