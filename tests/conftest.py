"""Shared test setup.

Every test gets fake Kroger credentials in its environment. Importing the
client does not load .env, so the real values never reach the tests, and any
credentials exported in the shell are overridden here.
"""

import pytest


@pytest.fixture(autouse=True)
def fake_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KROGER_CLIENT_ID", "test-id")
    monkeypatch.setenv("KROGER_CLIENT_SECRET", "test-secret")
