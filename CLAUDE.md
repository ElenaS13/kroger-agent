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
uv run mypy --strict src tests
uv run pytest                            # single test: uv run pytest tests/test_client.py::test_name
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

- `src/kroger_agent/client.py` holds plain functions using synchronous `httpx`. Each one calls `raise_for_status()` and then parses the reply with `Model.model_validate_json(r.content)`:
  - `get_token() -> Token`: OAuth2 **client-credentials** grant with scope `product.compact`. This only allows public product and location data. Cart or user endpoints would need the authorization-code flow and other scopes.
  - `find_store(token, zip_code) -> Location`: `/locations`, returns the nearest store. It raises `LookupError` if there is none. The store's `location_id` is needed for product search, because prices and stock are per store.
  - `search(token, term, location_id) -> list[Product]`: `/products`, returns up to 5 matches.
- `src/kroger_agent/models.py` holds frozen Pydantic v2 models with only the fields the client uses. Unknown fields are ignored.
  - API models extend `KrogerModel`, which maps Kroger's camelCase keys to snake_case attributes (`locationId` → `location_id`). `Token` is a plain `BaseModel` because the OAuth reply is already snake_case.
  - `LocationsResponse` and `ProductsResponse` parse the `{"data": [...]}` wrapper.
  - Prices live on `Product.items[].price` (`regular`, `promo`; `promo` is 0 when there's no promotion), stored as `Decimal`. A price can be missing, so `Item.price` is optional. `Product.price` returns the first price found, or `None`.
- Tokens are not cached or refreshed. Every `get_token()` call requests a new one.
- Tests (`tests/`) mock all HTTP with respx's `respx_mock` fixture, which fails on any request that isn't mocked. `tests/conftest.py` sets fake `KROGER_CLIENT_ID`/`KROGER_CLIENT_SECRET` before the client is imported. `load_dotenv()` doesn't override variables that are already set, so the real `.env` values never reach the tests. Keep that file loaded before anything imports `kroger_agent.client`.
- `src/kroger_agent/__init__.py:main` is still the `uv init` placeholder. It is not yet connected to the client.
