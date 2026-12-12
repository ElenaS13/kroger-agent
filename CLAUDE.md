# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Python 3.12 project (managed with `uv`, `uv_build` backend, src layout) that wraps the Kroger public API (`https://api.kroger.com/v1`). Early stage: so far it has only a thin HTTP client.

## Commands

```bash
uv sync                                  # install deps + dev group (mypy, pytest, ruff)
uv run -m kroger_agent.client            # smoke test: token -> nearest store -> product search
uv run kroger-agent                      # console script -> kroger_agent:main (currently a placeholder)
uv run ruff check . && uv run ruff format .
uv run mypy --strict src
uv run pytest                            # no tests yet; single test: uv run pytest path/to/test_x.py::test_name
```

## Standards

- Use `uv` for everything. Run modules with `uv run -m <module>`, never `uv run python -m`, because pyenv conflicts on this machine.
- Put type hints on everything. Code must pass `uv run ruff check`, `uv run ruff format` and `uv run mypy --strict`.
- Write tests with pytest and mock HTTP with `respx`. Tests must never call the real Kroger API.
- Validate every API response with a Pydantic model instead of passing raw `dict`s around.
- Never read, print or commit `.env` or any other secrets.
- Before making a change, explain what it is and why.

## Configuration

Credentials come from `.env` (gitignored), loaded by `python-dotenv` when `client.py` is imported:
- `KROGER_CLIENT_ID`
- `KROGER_CLIENT_SECRET`

## Architecture

- `src/kroger_agent/client.py` holds plain functions using synchronous `httpx`:
  - `get_token()`: OAuth2 **client-credentials** grant with scope `product.compact`. This only allows public product and location data. Cart or user endpoints would need the authorization-code flow and other scopes.
  - `find_store(token, zip_code)`: `/locations`, returns the nearest store. Its `locationId` is needed for product search, because prices and stock are per store.
  - `search(token, term, location_id)`: `/products`, returns up to 5 matches.
- Each call does `raise_for_status()` and returns raw JSON `dict`s. `pydantic` is a dependency but has no models yet.
- Tokens are not cached or refreshed. Every `get_token()` call requests a new one.
- `src/kroger_agent/__init__.py:main` is still the `uv init` placeholder. It is not yet connected to the client.
