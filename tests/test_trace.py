"""Tests for run traces. The Anthropic client and KrogerClient are fakes.

A fake clock moves only when a fake client is called, so every latency in a
trace is exact: each Claude call takes 1.5 s and each Kroger search 0.25 s.
"""

import contextlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import anthropic
import httpx
import httpx2
import pytest
from test_agent import (
    STORE,
    FakeKroger,
    FakeMessages,
    _deal,
    _found,
    _reply,
    text,
    thinking,
    tool_use,
    usage,
)

import kroger_agent
from kroger_agent import service, trace
from kroger_agent.agent import MODEL, AgentError, run_agent_with_deals
from kroger_agent.client import KrogerClient
from kroger_agent.models import DealSearch, Location
from kroger_agent.trace import RunTrace, TraceRecorder

FAKE_KEY = "sk-ant-test-not-a-real-key"
NOW = datetime(2026, 12, 14, 18, 30, tzinfo=UTC)
CLAUDE_S = 1.5
KROGER_S = 0.25


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class TimedMessages(FakeMessages):
    def __init__(self, clock: FakeClock, *responses: SimpleNamespace) -> None:
        super().__init__(*responses)
        self.clock = clock

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.clock.now += CLAUDE_S
        return super().create(**kwargs)


class TimedKroger(FakeKroger):
    def __init__(
        self, clock: FakeClock, result: DealSearch | Exception | None = None
    ) -> None:
        super().__init__(result)
        self.clock = clock

    def search_all(self, term: str, location_id: str) -> DealSearch:
        self.clock.now += KROGER_S
        return super().search_all(term, location_id)


class NoStoreKroger(FakeKroger):
    def find_store(self, zip_code: str) -> Location:
        raise LookupError(f"No Kroger store found near {zip_code}")


def _recorder(clock: FakeClock) -> TraceRecorder:
    return TraceRecorder(
        "coffee on sale?", "45202", MODEL, clock=clock, now=lambda: NOW
    )


def _client(messages: FakeMessages) -> anthropic.Anthropic:
    return cast(anthropic.Anthropic, SimpleNamespace(messages=messages))


def _run(
    clock: FakeClock,
    kroger: FakeKroger,
    *responses: SimpleNamespace,
    raises: type[Exception] | None = None,
) -> TraceRecorder:
    """Run the agent with a recorder; `raises` is the error the run must end in."""
    recorder = _recorder(clock)
    with pytest.raises(raises) if raises else contextlib.nullcontext():
        run_agent_with_deals(
            "coffee on sale?",
            "45202",
            client=_client(TimedMessages(clock, *responses)),
            kroger=cast(KrogerClient, kroger),
            recorder=recorder,
        )
    return recorder


def test_successful_run_records_turns_tools_tokens_and_times() -> None:
    clock = FakeClock()
    kroger = TimedKroger(
        clock,
        _found(_deal("Coffee 12oz", "8.00", "6.00"), _deal("Tea", "3.50"), total=42),
    )
    run = _run(
        clock,
        kroger,
        _reply(
            "tool_use",
            thinking(),
            tool_use("t1", "coffee"),
            usage=usage(1000, 50, cache_read=None, cache_creation=800),
        ),
        _reply(
            "end_turn", text("Coffee 12oz is $6.00."), usage=usage(1200, 30, 800, 0)
        ),
    ).build()

    assert run.schema_version == trace.SCHEMA_VERSION
    assert len(run.run_id) == 32
    assert run.started_at == NOW
    assert (run.model, run.question, run.zip_code) == (
        MODEL,
        "coffee on sale?",
        "45202",
    )
    assert (run.store_id, run.store_name) == (STORE.location_id, STORE.name)
    assert (run.answer, run.error_type) == ("Coffee 12oz is $6.00.", None)

    first, second = run.turns
    assert first.stop_reason == "tool_use"
    assert (first.input_tokens, first.output_tokens) == (1000, 50)
    # A cache figure the API didn't send stays None, not 0.
    assert (first.cache_read_tokens, first.cache_creation_tokens) == (None, 800)
    assert first.claude_ms == 1500
    [tool] = first.tools
    assert tool.model_dump() == {
        "name": "search_deals",
        "term": "coffee",
        "is_error": False,
        "error": None,
        "deal_count": 2,
        "total": 42,
        "total_is_minimum": False,
        "capped": False,
        "prices": ("$8.00", "$6.00", "$3.50"),
        "kroger_ms": 250,
    }
    assert second.stop_reason == "end_turn"
    assert second.tools == ()

    assert run.totals.model_dump() == {
        "turns": 2,
        "tool_calls": 1,
        "tool_errors": 0,
        "input_tokens": 2200,
        "output_tokens": 80,
        "cache_read_tokens": 800,
        "cache_creation_tokens": 800,
        "claude_ms": 3000,
        "kroger_ms": 250,
        "latency_ms": 3250,
    }


def test_trace_prices_are_exactly_the_tool_result_prices() -> None:
    """The eval's grounding check reads prices from the trace, so they must
    match what Claude was sent, character for character."""
    clock = FakeClock()
    messages = TimedMessages(
        clock,
        _reply("tool_use", tool_use("t1", "coffee")),
        _reply("end_turn", text("ok")),
    )
    recorder = _recorder(clock)
    kroger = TimedKroger(clock, _found(_deal("Coffee", "8.00", "6.00")))
    run_agent_with_deals(
        "q",
        "45202",
        client=_client(messages),
        kroger=cast(KrogerClient, kroger),
        recorder=recorder,
    )
    sent = json.loads(messages.calls[1]["messages"][-1]["content"][0]["content"])
    [deal] = sent["deals"]
    assert recorder.build().turns[0].tools[0].prices == (deal["regular"], deal["promo"])


def test_failed_tool_calls_are_recorded_as_errors() -> None:
    clock = FakeClock()
    request = httpx.Request("GET", "https://api.kroger.com/v1/products")
    kroger = TimedKroger(
        clock,
        httpx.HTTPStatusError(
            "boom", request=request, response=httpx.Response(500, request=request)
        ),
    )
    run = _run(
        clock,
        kroger,
        _reply(
            "tool_use",
            tool_use("t1", "coffee", name="other_tool"),
            tool_use("t2", ""),  # fails SearchDealsInput: empty term
            tool_use("t3", "coffee"),
        ),
        _reply("end_turn", text("Kroger is down.")),
    ).build()
    unknown, invalid, http = run.turns[0].tools
    assert (unknown.name, unknown.term, unknown.kroger_ms) == ("other_tool", None, None)
    assert unknown.error == "Unknown tool 'other_tool'"
    assert (invalid.term, invalid.kroger_ms) == (None, None)
    assert (http.term, http.kroger_ms, http.error) == (
        "coffee",
        250,
        "Kroger search failed: HTTP 500",
    )
    for t in (unknown, invalid, http):
        assert t.is_error
        assert (t.deal_count, t.total, t.capped, t.prices) == (None, None, None, ())
    assert (run.totals.tool_calls, run.totals.tool_errors) == (3, 3)
    assert run.answer == "Kroger is down."


def test_agent_error_records_the_turn_and_error_type() -> None:
    clock = FakeClock()
    run = _run(
        clock,
        TimedKroger(clock),
        _reply("refusal", stop_details=SimpleNamespace(category="cyber")),
        raises=AgentError,
    ).build()
    assert (run.answer, run.error_type) == (None, "AgentError")
    [turn] = run.turns
    assert turn.stop_reason == "refusal"
    assert run.totals.latency_ms == 1500


def test_api_error_records_its_type_and_no_turn() -> None:
    clock = FakeClock()
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    class Overloaded(FakeMessages):
        def create(self, **kwargs: Any) -> SimpleNamespace:
            raise anthropic.InternalServerError(
                "overloaded", response=httpx2.Response(529, request=request), body=None
            )

    recorder = _recorder(clock)
    with pytest.raises(anthropic.InternalServerError):
        run_agent_with_deals(
            "q",
            "45202",
            client=_client(Overloaded()),
            kroger=cast(KrogerClient, TimedKroger(clock)),
            recorder=recorder,
        )
    run = recorder.build()
    assert (run.error_type, run.turns, run.store_id) == (
        "InternalServerError",
        (),
        STORE.location_id,
    )


def test_no_store_records_lookup_error_and_no_store() -> None:
    clock = FakeClock()
    run = _run(clock, NoStoreKroger(), raises=LookupError).build()
    assert (run.error_type, run.store_id, run.store_name) == ("LookupError", None, None)


def test_first_error_wins() -> None:
    recorder = _recorder(FakeClock())
    recorder.fail(ValueError())
    recorder.fail(service.UserError())
    assert recorder.build().error_type == "ValueError"


def test_run_agent_without_a_recorder_still_works() -> None:
    clock = FakeClock()
    result = run_agent_with_deals(
        "q",
        "45202",
        client=_client(TimedMessages(clock, _reply("end_turn", text("Hi.")))),
        kroger=cast(KrogerClient, TimedKroger(clock)),
    )
    assert result.answer == "Hi."


# --- writing traces through service.ask -------------------------------------


class FakeAnthropic:
    """Stands in for anthropic.Anthropic() inside service.ask."""

    api_key: str | None = FAKE_KEY  # None when no key was found
    auth_token: str | None = None  # None when no bearer token was found
    credentials: object | None = None  # None when no `ant` profile was found
    replies: ClassVar[list[SimpleNamespace]] = []

    def __init__(self) -> None:
        self.messages = FakeMessages(*self.replies)

    def __enter__(self) -> "FakeAnthropic":
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass


class ContextKroger(FakeKroger):
    def __enter__(self) -> "ContextKroger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> type[FakeAnthropic]:
    """Fake clients for service.ask, with secret-looking values in the env."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    monkeypatch.setattr(
        service,
        "KrogerClient",
        lambda: ContextKroger(_found(_deal("Coffee 12oz", "8.00", "6.00"))),
    )
    monkeypatch.setattr(
        FakeAnthropic,
        "replies",
        [
            _reply("tool_use", tool_use("t1", "coffee")),
            _reply("end_turn", text("Coffee 12oz is $6.00.")),
        ],
    )
    return FakeAnthropic


def _lines(trace_dir: Path) -> list[RunTrace]:
    [path] = trace_dir.glob("*.jsonl")
    assert path.name == f"{datetime.now(UTC):%Y-%m-%d}.jsonl"
    return [
        RunTrace.model_validate_json(line) for line in path.read_text().splitlines()
    ]


def test_ask_appends_one_json_line_per_run(
    fakes: type[FakeAnthropic], tmp_path: Path
) -> None:
    for _ in range(2):
        service.ask("coffee on sale?", "45202", trace_dir=tmp_path)
    first, second = _lines(tmp_path)
    assert first.answer == second.answer == "Coffee 12oz is $6.00."
    assert first.run_id != second.run_id


def test_ask_without_trace_dir_writes_nothing(
    fakes: type[FakeAnthropic], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    service.ask("coffee on sale?", "45202")
    assert list(tmp_path.iterdir()) == []


def test_failed_run_still_writes_a_trace_with_the_agents_error(
    fakes: type[FakeAnthropic], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeAnthropic, "replies", [_reply("max_tokens")])
    with pytest.raises(service.UserError):
        service.ask("coffee on sale?", "45202", trace_dir=tmp_path)
    [run] = _lines(tmp_path)
    assert (run.answer, run.error_type) == (None, "AgentError")


def test_missing_credentials_still_write_a_trace(
    fakes: type[FakeAnthropic], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeAnthropic, "api_key", None)
    with pytest.raises(service.UserError):
        service.ask("q", "45202", trace_dir=tmp_path)
    [run] = _lines(tmp_path)
    assert (run.error_type, run.turns) == ("UserError", ())


def test_write_failure_warns_and_never_breaks_the_run(
    fakes: type[FakeAnthropic], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocked = tmp_path / "traces"
    blocked.write_text("a file where the directory should be")
    with caplog.at_level(logging.WARNING, logger="kroger_agent.trace"):
        result = service.ask("coffee on sale?", "45202", trace_dir=blocked)
    assert result.answer == "Coffee 12oz is $6.00."
    [record] = caplog.records
    assert "Could not write the run trace" in record.getMessage()


def test_traces_hold_no_secrets(
    fakes: type[FakeAnthropic], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Secrets are in the env and in an error's text; none reaches a trace."""
    service.ask("coffee on sale?", "45202", trace_dir=tmp_path)
    leaky = f"x-api-key: {FAKE_KEY} Authorization: Bearer test-secret"
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    class Leaky(FakeMessages):
        def create(self, **kwargs: Any) -> SimpleNamespace:
            raise anthropic.AuthenticationError(
                leaky, response=httpx2.Response(401, request=request), body=None
            )

    monkeypatch.setattr(
        FakeAnthropic, "__init__", lambda self: setattr(self, "messages", Leaky())
    )
    with pytest.raises(service.UserError):
        service.ask("coffee on sale?", "45202", trace_dir=tmp_path)

    [path] = tmp_path.glob("*.jsonl")
    content = path.read_text()
    assert len(content.splitlines()) == 2
    for secret in (FAKE_KEY, "test-secret", "test-id", "Bearer", "x-api-key"):
        assert secret not in content
    assert _lines(tmp_path)[1].error_type == "AuthenticationError"


def test_cli_writes_to_trace_dir_only_when_on(
    fakes: type[FakeAnthropic], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, cwd = tmp_path / "home", tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(kroger_agent, "load_dotenv", lambda: True)
    monkeypatch.chdir(cwd)
    assert kroger_agent.main(["coffee on sale?", "--zip", "45202"]) == 0
    assert not home.exists()  # conftest turned tracing off

    monkeypatch.setattr(trace, "ENABLED", True)
    assert kroger_agent.main(["coffee on sale?", "--zip", "45202"]) == 0
    default = home / ".kroger-agent" / "traces"
    [run] = _lines(default)
    assert run.answer == "Coffee 12oz is $6.00."
    assert list(cwd.iterdir()) == []  # never the working directory

    monkeypatch.setenv(trace.TRACE_DIR_ENV, str(tmp_path / "elsewhere"))
    assert kroger_agent.main(["coffee on sale?", "--zip", "45202"]) == 0
    [run] = _lines(tmp_path / "elsewhere")
    assert len(_lines(default)) == 1  # nothing more written there


@pytest.mark.parametrize("env", [None, ""], ids=["unset", "empty"])
def test_default_trace_dir_is_under_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env: str | None
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(trace, "ENABLED", True)
    if env is not None:
        monkeypatch.setenv(trace.TRACE_DIR_ENV, env)
    assert trace.trace_dir() == tmp_path / ".kroger-agent" / "traces"


def test_env_var_overrides_the_trace_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trace, "ENABLED", True)
    monkeypatch.setenv(trace.TRACE_DIR_ENV, "run-traces")
    assert trace.trace_dir() == Path("run-traces")


def test_trace_dir_is_none_when_tracing_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(trace.TRACE_DIR_ENV, "run-traces")
    assert trace.trace_dir() is None  # conftest turned tracing off
