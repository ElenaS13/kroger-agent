"""Shared test setup.

Every test gets fake Kroger credentials in its environment. Importing the
client does not load .env, so the real values never reach the tests, and any
credentials exported in the shell are overridden here.
"""

import pytest

from kroger_agent import replay, trace


@pytest.fixture(autouse=True)
def fake_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KROGER_CLIENT_ID", "test-id")
    monkeypatch.setenv("KROGER_CLIENT_SECRET", "test-secret")


@pytest.fixture(autouse=True)
def live_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """A KROGER_REPLAY in the shell must not bypass the tests' respx mocks."""
    monkeypatch.delenv(replay.REPLAY_ENV, raising=False)


@pytest.fixture(autouse=True)
def no_traces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracing is off in tests; a test turns it on by setting trace.ENABLED."""
    monkeypatch.setattr(trace, "ENABLED", False)
    monkeypatch.delenv(trace.TRACE_DIR_ENV, raising=False)
