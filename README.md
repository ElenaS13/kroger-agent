# kroger-agent

A grocery deals agent: ask in plain language, and it searches Kroger, finds what's on sale, and explains the best value.

> **Status:** early. The agent answers deal questions from the command line (see [Quickstart](#quickstart)). Unit-price comparison and cart support are next (see [Roadmap](#roadmap)).

## Design: two layers

```
you ──▶ run_agent (Claude) ──▶ search_deals ──▶ KrogerClient.search_all ──▶ Kroger API
         picks terms, explains   tool wrapper     deterministic: pages, ranks
```

1. **Search (deterministic).** `KrogerClient.search_all(term, location_id)` pages through every match for one term at one store (up to 250 products) and returns a `DealSearch`: `Deal`s ranked biggest discount first, with `Decimal` prices and percent off, plus Kroger's `total` and a `capped` flag. It has no LLM, so the same input always gives the same output, and every case is tested against mocked HTTP.
2. **Agent.** `run_agent(question, zip_code, ...)` finds your nearest store once with `find_store`, then runs a tool-use loop on Claude with one tool, `search_deals(term)`, which wraps `search_all` for that store. Claude picks the search terms and explains the results; it can't choose a different store. It never invents prices: every price it shows comes from a `search_deals` result. The `kroger-agent` command runs this loop and prints the answer.

Why it's split this way: [ADR 0003](docs/adr/0003-two-layer-design.md).

## Quickstart

1. Create an app at [developer.kroger.com](https://developer.kroger.com) and copy its client ID and secret. The client uses the client-credentials grant with scope `product.compact` (public product and store data only).
2. Create an API key at [console.anthropic.com](https://console.anthropic.com). Only the `kroger-agent` command needs it; the Kroger client and smoke test don't.
3. Copy the example env file and fill in `KROGER_CLIENT_ID`, `KROGER_CLIENT_SECRET` and `ANTHROPIC_API_KEY`:

   ```bash
   cp .env.example .env
   ```

   `.env` is gitignored, so your credentials stay out of the repo.
4. Install and run the smoke test (token → nearest store → product search):

   ```bash
   uv sync
   uv run -m kroger_agent.client
   ```
5. Ask a question. Use your ZIP code, because prices are per store:

   ```bash
   uv run kroger-agent "what coffee is on sale?" --zip 45202
   ```
6. Or use the local web UI. Streamlit is an optional extra, so the CLI install stays light:

   ```bash
   uv run --extra ui kroger-agent-ui
   ```

   It opens on http://localhost:8501. Each click on **Ask** runs the agent once, and the button stays disabled until the answer comes back.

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
- [x] `search_all` tool: every match at one store, biggest discounts first
- [x] Agent loop on Claude that calls `search_all`
- [x] CLI: connect `uv run kroger-agent` to the agent
- [ ] Unit-price comparison (price per ounce, per count)
- [ ] Cart support (needs the authorization-code OAuth flow and more scopes)

## Decisions

Architecture decisions are recorded in [docs/adr/](docs/adr/).
