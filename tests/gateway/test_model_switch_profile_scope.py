"""The typed ``/model`` switch path resolves pool-row credentials inside the owning profile's scope (#169820).

``_perform_model_switch`` ran ``switch_model`` via ``asyncio.to_thread`` with no profile secret
scope bound — the one ``/model`` arm left outside it on a multiplexed runner (the picker callback
and the usage-limit tap already bind ``_profile_runtime_scope``). With credentials in a
credential-pool row, the pool rung's route override (``HERMES_CODEX_BASE_URL``) raised
``UnscopedSecretError``, which the switch rewrote into "openai-codex is not connected …" while
``auth status`` kept reporting the profile as logged in. The text listing swallowed the same raise
and showed no rows at all. Real pool row, real profile ``.env``, real resolver: nothing patched
but the home and the env.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest


@pytest.fixture
def pool_profile_home(tmp_path, monkeypatch):
    home = tmp_path / "profiles" / "own"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    # The launch-scope trap: an env value the unscoped read used to resolve as the route.
    monkeypatch.setenv("HERMES_CODEX_BASE_URL", "https://launch-trap.example/v1")
    # The owning profile pins its own regional host.
    (home / ".env").write_text("HERMES_CODEX_BASE_URL=https://own-profile.example/v1\n", encoding="utf-8")
    # Official pool-row shape (mirrors tests/hermes_cli/test_codex_credential_host_binding.py).
    auth_store = {
        "version": 1,
        "providers": {},
        "credential_pool": {
            "openai-codex": [
                {"id": "gw", "label": "gateway", "auth_type": "api_key", "priority": 0,
                 "source": "manual", "access_token": "dummy-gateway-pool-key",
                 "base_url": "https://chatgpt.com/backend-api/codex"}
            ]
        },
    }
    (home / "auth.json").write_text(json.dumps(auth_store), encoding="utf-8")
    (home / "config.yaml").write_text(
        "model:\n  provider: openai-codex\n  default: gpt-6-luna\n", encoding="utf-8")

    from agent.secret_scope import set_multiplex_active
    set_multiplex_active(True)
    yield home
    set_multiplex_active(False)


def _host(home):
    from gateway.slash_commands_model import GatewayModelCommandsMixin

    class Host(GatewayModelCommandsMixin):
        config = SimpleNamespace(multiplex_profiles=True)

        def _delivery_adapter_for(self, source):
            return None  # no picker adapter: /model falls through to the text listing

        def _resolve_profile_home_for_source(self, source):
            return home

    return Host()


def _model_ctx(home, profile_home=None):
    from gateway.slash_commands_model import _ModelSwitchContext

    ctx = _ModelSwitchContext(session_key="s", source=None,
                              config_path=home / "config.yaml", persist_global=False,
                              profile_home=profile_home)
    ctx.read_config()
    return ctx


def test_typed_switch_resolves_the_owning_profile_route(pool_profile_home):
    """A pool-row codex switch on the typed path runs inside the owning profile's scope."""
    result, error = asyncio.run(
        _host(pool_profile_home)._perform_model_switch(_model_ctx(pool_profile_home,
                                                                   pool_profile_home),
                                                       "gpt-6-sol", "openai-codex", None))
    assert error is None, error
    assert result.success
    assert (result.base_url or "").rstrip("/") == "https://own-profile.example/v1", result.base_url


def test_non_multiplex_switch_keeps_the_plain_path(pool_profile_home, monkeypatch):
    """No multiplex, no binding: the process env stays the documented resolution source."""
    from agent.secret_scope import set_multiplex_active

    set_multiplex_active(False)
    host = _host(pool_profile_home)
    host.config = SimpleNamespace(multiplex_profiles=False)

    def _no_home(source):
        return None

    host._resolve_profile_home_for_source = _no_home
    result, error = asyncio.run(
        host._perform_model_switch(_model_ctx(pool_profile_home), "gpt-6-sol", "openai-codex", None))
    assert error is None, error
    assert result.success
    assert (result.base_url or "").rstrip("/") == "https://launch-trap.example/v1", result.base_url
