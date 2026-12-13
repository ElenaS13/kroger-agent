# kroger-agent

A grocery deals agent: ask in plain language, and it searches Kroger, finds what's on sale, and explains the best value.

> **Status:** early. The Kroger API client works. The `search_all` tool and the agent are next (see [Roadmap](#roadmap)).

## Design: two layers

```
you ──▶ agent (Claude) ──▶ search_all ──▶ KrogerClient ──▶ Kroger API
         plans + explains    deterministic   HTTP, auth, parsing
```

1. **Tool (deterministic).** `search_all(terms, zip_code)` finds the nearest store, searches each term and returns typed `Product`s with `Decimal` prices and promo prices. It has no LLM, so the same input always gives the same output, and every case is tested against mocked HTTP.
2. **Agent.** Claude turns your request into search terms, calls the tool, then ranks the results and explains the best value. It never invents prices: every number it shows comes from the tool.

Why it's split this way: [ADR 0003](docs/adr/0003-two-layer-design.md).

## Quickstart

1. Create an app at [developer.kroger.com](https://developer.kroger.com) and copy its client ID and secret. The client uses the client-credentials grant with scope `product.compact` (public product and store data only).
2. Copy the example env file and fill in your credentials:

   ```bash
   cp .env.example .env
   ```

   `.env` is gitignored, so your credentials stay out of the repo.
3. Install and run the smoke test (token → nearest store → product search):

   ```bash
   uv sync
   uv run -m kroger_agent.client
   ```

## Usage

```python
from dotenv import load_dotenv

from kroger_agent.client import KrogerClient, format_price

load_dotenv()  # importing the client never loads .env; entry points do
with KrogerClient() as kroger:  # closes the connection on exit
    store = kroger.find_store("45202")  # raises LookupError if none nearby
    for product in kroger.search("coffee", store.location_id):
        print(product.description, format_price(product.price))
```

Prices and stock are per store, which is why `search` needs the store's `location_id`. The client reuses its token until shortly before it expires and retries once on a 401 ([ADR 0002](docs/adr/0002-token-caching.md)).

## Development

```bash
uv run ruff check . && uv run ruff format .
uv run mypy --strict src tests scripts
uv run pytest
```

Tests mock all HTTP with `respx` and never call the real Kroger API. Coding standards and the review checklist are in [CLAUDE.md](CLAUDE.md).

## Roadmap

- [x] Kroger client with token caching and typed, validated responses
- [ ] `search_all` tool: several terms, one store, sale prices flagged
- [ ] Agent loop on Claude that calls `search_all`
- [ ] CLI: connect `uv run kroger-agent` to the agent
- [ ] Unit-price comparison (price per ounce, per count)
- [ ] Cart support (needs the authorization-code OAuth flow and more scopes)

## Decisions

Architecture decisions are recorded in [docs/adr/](docs/adr/).
