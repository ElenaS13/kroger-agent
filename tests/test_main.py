"""Tests for the kroger-agent console script and service.ask.

run_agent_with_deals and the clients are stubbed.
"""

from typing import Any

import anthropic
import httpx
import httpx2
import pytest

import kroger_agent
from kroger_agent import service
from kroger_agent.agent import AgentError, AgentResult

FAKE_KEY = "sk-ant-test-not-a-real-key"


class FakeContext:
    def __enter__(self) -> "FakeContext":
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass


class FakeAnthropic(FakeContext):
    """Stands in for anthropic.Anthropic; only the credential fields are read."""

    api_key: str | None = FAKE_KEY  # None or "" when no key was found
    auth_token: str | None = None  # None when no bearer token was found
    credentials: object | None = None  # None when no `ant` profile was found


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Stub the clients, .env loading and the agent; record the agent's calls."""
    recorded: list[dict[str, Any]] = []

    def fake_run_agent(question: str, zip_code: str, **kwargs: Any) -> AgentResult:
        recorded.append({"question": question, "zip_code": zip_code, **kwargs})
        return AgentResult(answer="Eggs are $2.99.", deals=())

    monkeypatch.setattr(service, "KrogerClient", FakeContext)
    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    monkeypatch.setattr(kroger_agent, "load_dotenv", lambda: True)
    monkeypatch.setattr(service, "run_agent_with_deals", fake_run_agent)
    return recorded


def _fail_with(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def failing(*args: object, **kwargs: object) -> AgentResult:
        raise error

    monkeypatch.setattr(service, "run_agent_with_deals", failing)


def test_prints_answer(
    calls: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    assert kroger_agent.main(["cheapest eggs?", "--zip", "90024"]) == 0
    assert capsys.readouterr().out == "Eggs are $2.99.\n"
    [call] = calls
    assert (call["question"], call["zip_code"]) == ("cheapest eggs?", "90024")


def test_zip_is_required(
    calls: list[dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        kroger_agent.main(["cheapest eggs?"])
    assert exit_info.value.code == 2
    assert "--zip" in capsys.readouterr().err
    assert calls == []


@pytest.mark.parametrize("empty_key", [None, ""])
def test_no_credentials_exits_1_before_any_call(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    empty_key: str | None,
) -> None:
    monkeypatch.setattr(FakeAnthropic, "api_key", empty_key)
    assert kroger_agent.main(["eggs?", "--zip", "90024"]) == 1
    assert capsys.readouterr().err == f"kroger-agent: {service.NO_CREDENTIALS}\n"
    assert calls == []


@pytest.mark.parametrize(
    "field", ["auth_token", "credentials"], ids=["bearer token", "ant profile"]
)
def test_other_credential_sources_count(
    monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]], field: str
) -> None:
    monkeypatch.setattr(FakeAnthropic, "api_key", None)
    monkeypatch.setattr(FakeAnthropic, field, object())
    assert kroger_agent.main(["eggs?", "--zip", "90024"]) == 0
    assert len(calls) == 1


@pytest.mark.parametrize(
    "error",
    [LookupError("No Kroger store found near 00000"), AgentError("No answer.")],
)
def test_own_errors_exit_1_with_their_message(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    error: Exception,
) -> None:
    _fail_with(monkeypatch, error)
    assert kroger_agent.main(["eggs?", "--zip", "00000"]) == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == f"kroger-agent: {error}\n"


_ANTHROPIC_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
_KROGER_REQUEST = httpx.Request("GET", "https://api.kroger.com/v1/locations")
# Every message below carries the fake key and an auth header, to prove main
# prints only the error type and status, never the exception's own text.
_LEAKY = f"x-api-key: {FAKE_KEY} Authorization: Bearer {FAKE_KEY}"


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            anthropic.AuthenticationError(
                _LEAKY,
                response=httpx2.Response(401, request=_ANTHROPIC_REQUEST),
                body=None,
            ),
            "Anthropic API error: AuthenticationError (HTTP 401)",
        ),
        (
            anthropic.InternalServerError(
                _LEAKY,
                response=httpx2.Response(529, request=_ANTHROPIC_REQUEST),
                body=None,
            ),
            "Anthropic API error: InternalServerError (HTTP 529)",
        ),
        (
            anthropic.APITimeoutError(request=_ANTHROPIC_REQUEST),
            "could not reach the Anthropic API (APITimeoutError)",
        ),
        (
            anthropic.APIConnectionError(message=_LEAKY, request=_ANTHROPIC_REQUEST),
            "could not reach the Anthropic API (APIConnectionError)",
        ),
        (
            httpx.HTTPStatusError(
                _LEAKY,
                request=_KROGER_REQUEST,
                response=httpx.Response(500, request=_KROGER_REQUEST),
            ),
            "Kroger API error: HTTP 500",
        ),
        (
            httpx.ConnectError(_LEAKY, request=_KROGER_REQUEST),
            "could not reach the Kroger API (ConnectError)",
        ),
    ],
    ids=[
        "anthropic-401",
        "anthropic-overloaded",
        "anthropic-timeout",
        "anthropic-connection",
        "kroger-500",
        "kroger-network",
    ],
)
def test_api_errors_exit_1_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    expected: str,
) -> None:
    _fail_with(monkeypatch, error)
    assert kroger_agent.main(["eggs?", "--zip", "90024"]) == 1
    out = capsys.readouterr()
    assert out.err == f"kroger-agent: {expected}\n"
    assert FAKE_KEY not in out.out + out.err
    assert "Authorization" not in out.err
    assert "x-api-key" not in out.err


def test_key_error_is_a_bug_and_keeps_its_traceback(
    monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    _fail_with(monkeypatch, KeyError("KROGER_CLIENT_ID"))
    with pytest.raises(KeyError):
        kroger_agent.main(["eggs?", "--zip", "90024"])


def test_main_loads_dotenv_only_when_run(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[bool] = []
    monkeypatch.setattr(kroger_agent, "load_dotenv", lambda: loaded.append(True))
    monkeypatch.setattr(service, "KrogerClient", FakeContext)
    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    monkeypatch.setattr(
        service,
        "run_agent_with_deals",
        lambda *a, **k: AgentResult(answer="ok", deals=()),
    )
    kroger_agent.main(["q", "--zip", "1"])
    assert loaded == [True]
