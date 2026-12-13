# 0001: KrogerClient class instead of module globals

- Status: Accepted
- Date: 2026-12-12

## Context

The first client was module-level functions: callers passed the token to each one, and each call opened a new connection. Caching the token needed somewhere to keep state. Module globals were the quick option, but they are hidden shared state that tests must reset, and they give no clear point to close the connection.

## Decision

`KrogerClient` is a context manager that owns one `httpx.Client`, its cached token and an injectable monotonic clock.

## Consequences

Each test gets a fresh client with no global resets, and `with` closes the connection. The clock can be faked to test expiry. Callers must create the client and pass it around.
