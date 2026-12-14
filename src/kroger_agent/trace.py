"""Run traces: one JSON line per agent run, for evals and debugging.

A trace is built only from fields copied in one by one: never a raw request,
response, header, environment value or exception text, so keys and tokens
can't reach it. Writing a trace never breaks a run: a failure logs a warning.
"""

import logging
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from anthropic.types import Message
from pydantic import BaseModel, ConfigDict

TRACE_DIR_ENV = "KROGER_TRACE_DIR"
# False turns tracing off for the CLI and UI; tests/conftest.py sets that for
# every test, and a test turns it back on with monkeypatch.
ENABLED = True
SCHEMA_VERSION = 1

log = logging.getLogger(__name__)


def default_trace_dir() -> Path:
    """~/.kroger-agent/traces: one place per user, whatever the working
    directory, so traces never land inside a repo someone runs this from."""
    return Path.home() / ".kroger-agent" / "traces"


def trace_dir() -> Path | None:
    """Where the CLI and UI write traces: $KROGER_TRACE_DIR, else the default.

    Read on every call, because the entry points load .env after import. An
    empty value counts as unset, as a blank line in .env.example would give.
    None when tracing is off (ENABLED is False).
    """
    if not ENABLED:
        return None
    return Path(os.environ.get(TRACE_DIR_ENV) or default_trace_dir())


class ToolTrace(BaseModel):
    """One tool call Claude made, and what the tool sent back."""

    model_config = ConfigDict(frozen=True)

    name: str
    term: str | None  # None when the tool is unknown or its input was invalid
    is_error: bool
    error: str | None  # None on success; else the short message sent to Claude
    deal_count: int | None  # None when the call failed
    total: int | None  # None when the call failed or Kroger sent no total
    total_is_minimum: bool | None  # None when the call failed
    capped: bool | None  # None when the call failed
    prices: tuple[str, ...]  # every "$x.xx" sent to Claude; empty when failed
    kroger_ms: int | None  # None when Kroger wasn't called (unknown tool, bad input)


class TurnTrace(BaseModel):
    """One messages.create call and the tool calls its reply asked for."""

    model_config = ConfigDict(frozen=True)

    stop_reason: str | None  # None only if the API sent none
    input_tokens: int
    output_tokens: int  # includes thinking tokens
    cache_read_tokens: int | None  # None when the API didn't report it
    cache_creation_tokens: int | None  # None when the API didn't report it
    claude_ms: int
    tools: tuple[ToolTrace, ...]


class RunTotals(BaseModel):
    """Sums over the turns. Cache tokens the API didn't report count as 0."""

    model_config = ConfigDict(frozen=True)

    turns: int
    tool_calls: int
    tool_errors: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    claude_ms: int
    kroger_ms: int  # tool calls only; the store lookup is in latency_ms
    latency_ms: int  # the whole run, store lookup included


class RunTrace(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int
    run_id: str
    started_at: datetime  # UTC
    model: str
    question: str
    zip_code: str
    store_id: str | None  # None when the run failed before finding a store
    store_name: str | None  # None when the run failed before finding a store
    turns: tuple[TurnTrace, ...]
    answer: str | None  # None when the run failed
    error_type: str | None  # None on success; else the exception's class name
    totals: RunTotals


@dataclass
class _OpenTurn:
    """A turn whose tool calls are still being recorded."""

    reply: TurnTrace
    tools: list[ToolTrace] = field(default_factory=list)


class TraceRecorder:
    """Collects one run's trace while the agent loop runs.

    `clock` is monotonic and times calls; `now` stamps the run's start.
    """

    def __init__(
        self,
        question: str,
        zip_code: str,
        model: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.clock = clock
        self._question = question
        self._zip_code = zip_code
        self._model = model
        self._run_id = uuid.uuid4().hex
        self._started_at = now()
        self._start = clock()
        self._store: tuple[str, str] | None = None  # None until the store is found
        self._turns: list[_OpenTurn] = []
        self._answer: str | None = None  # None until the run succeeds
        self._error_type: str | None = None  # None unless the run failed
        self._latency_ms: int | None = None  # None until the run ends

    def ms_since(self, start: float) -> int:
        return round((self.clock() - start) * 1000)

    def set_store(self, location_id: str, name: str) -> None:
        self._store = (location_id, name)

    def add_turn(self, response: Message, claude_ms: int) -> None:
        usage = response.usage
        self._turns.append(
            _OpenTurn(
                TurnTrace(
                    stop_reason=response.stop_reason,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cache_read_tokens=usage.cache_read_input_tokens,
                    cache_creation_tokens=usage.cache_creation_input_tokens,
                    claude_ms=claude_ms,
                    tools=(),
                )
            )
        )

    def add_tool(self, tool: ToolTrace) -> None:
        """Record a tool call of the latest turn."""
        if not self._turns:
            raise RuntimeError("add_tool called before add_turn")
        self._turns[-1].tools.append(tool)

    def finish(self, answer: str) -> None:
        self._answer = answer
        self._end()

    def fail(self, error: BaseException) -> None:
        """Record the run's error. The first one wins: callers that wrap an
        error (service.ask turns AgentError into UserError) keep the cause."""
        if self._error_type is None and self._answer is None:
            self._error_type = type(error).__name__
            self._end()

    def _end(self) -> None:
        if self._latency_ms is None:
            self._latency_ms = self.ms_since(self._start)

    def build(self) -> RunTrace:
        turns = tuple(
            t.reply.model_copy(update={"tools": tuple(t.tools)}) for t in self._turns
        )
        tools = [tool for t in turns for tool in t.tools]
        latency = self._latency_ms
        totals = RunTotals(
            turns=len(turns),
            tool_calls=len(tools),
            tool_errors=sum(tool.is_error for tool in tools),
            input_tokens=sum(t.input_tokens for t in turns),
            output_tokens=sum(t.output_tokens for t in turns),
            cache_read_tokens=sum(t.cache_read_tokens or 0 for t in turns),
            cache_creation_tokens=sum(t.cache_creation_tokens or 0 for t in turns),
            claude_ms=sum(t.claude_ms for t in turns),
            kroger_ms=sum(tool.kroger_ms or 0 for tool in tools),
            latency_ms=latency if latency is not None else self.ms_since(self._start),
        )
        store_id, store_name = self._store if self._store else (None, None)
        return RunTrace(
            schema_version=SCHEMA_VERSION,
            run_id=self._run_id,
            started_at=self._started_at,
            model=self._model,
            question=self._question,
            zip_code=self._zip_code,
            store_id=store_id,
            store_name=store_name,
            turns=turns,
            answer=self._answer,
            error_type=self._error_type,
            totals=totals,
        )


def trace_path(trace_dir: Path, trace: RunTrace) -> Path:
    return trace_dir / f"{trace.started_at:%Y-%m-%d}.jsonl"


def save(recorder: TraceRecorder, trace_dir: Path) -> Path | None:
    """Append the run's trace as one JSON line; return the file, or None.

    JSONL: an append is one write, a crash loses at most the last line, and
    evals stream the file with RunTrace.model_validate_json line by line.
    Any failure here is logged and swallowed on purpose: a trace must never
    break the run it describes.
    """
    try:
        trace = recorder.build()
        path = trace_path(trace_dir, trace)
        trace_dir.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(trace.model_dump_json() + "\n")
    except Exception as e:
        # The type only, like service.describe: no exception text in logs.
        name = type(e).__name__
        log.warning("Could not write the run trace to %s (%s)", trace_dir, name)
        return None
    return path
