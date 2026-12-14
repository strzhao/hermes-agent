"""``hermes send --file`` must honor the shared read gate before reading.

The agent-side file tools deny project ``.env`` files anywhere and Hermes
credential stores (``auth.json`` et al.) under HERMES_HOME; the send CLI's
``--file`` path reads a user-supplied file straight into the outgoing chat
message, so it gets the same gate (defense-in-depth parity: the delivery /
exfil side can't drift from the read side). All assertions call the real
``_read_message_body`` function -- no source-shape assertions.
"""

import sys
from pathlib import Path

import pytest

from hermes_cli import send_cmd


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_send_file_refuses_project_env_anywhere(tmp_path, capsys):
    env_file = _write(tmp_path / "deploy" / ".env", "SECRET_A=probe\n")
    with pytest.raises(SystemExit) as excinfo:
        send_cmd._read_message_body(None, str(env_file))
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "Access denied" in stderr
    assert ".env" in stderr


def test_send_file_refuses_auth_json_under_hermes_home(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    auth_file = _write(tmp_path / "auth.json", '{"tokens": {"t": "probe"}}')
    with pytest.raises(SystemExit) as excinfo:
        send_cmd._read_message_body(None, str(auth_file))
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "Access denied" in stderr
    assert "credential store" in stderr


def test_send_file_still_reads_plain_text(tmp_path):
    note = _write(tmp_path / "note.md", "hello plain text")
    assert send_cmd._read_message_body(None, str(note)) == "hello plain text"


def test_send_file_stdin_dash_unaffected(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdin", type("S", (), {"read": staticmethod(lambda: "piped body")})())
    assert send_cmd._read_message_body(None, "-") == "piped body"
