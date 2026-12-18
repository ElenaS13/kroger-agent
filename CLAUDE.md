# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Python 3.12 project (managed with `uv`, `uv_build` backend, src layout) that wraps the Kroger public API (`https://api.kroger.com/v1`). Early stage: a thin HTTP client and a hand-written Claude tool-use loop that answers deal questions.

## Commands

```bash
uv sync                                  # install deps + dev group (mypy, pytest, ruff)
uv run -m kroger_agent.client            # smoke test: token -> nearest store -> product search
uv run kroger-agent "cheapest eggs?" --zip 90024   # ask Claude; calls the real Kroger and Anthropic APIs
uv run evals/run_evals.py [Q1] [--runs N]   # golden evals on recorded Kroger data; calls the real Anthropic API N times per case
uv run --extra ui kroger-agent-ui                 # local Streamlit UI; same real API calls per click
uv run ruff check . && uv run ruff format .
uv run mypy --strict src tests scripts evals
uv run pytest                            # single test: uv run pytest tests/test_client.py::test_name
```

## Standards

- Use `uv` for everything. Run modules with `uv run -m <module>`, never `uv run python -m`, because pyenv conflicts on this machine.
- Put type hints on everything. Code must pass `uv run ruff check`, `uv run ruff format` and `uv run mypy --strict`.
- Write tests with pytest and mock HTTP with `respx`. Tests must never call the real Kroger API.
- Validate every API response with a Pydantic model instead of passing raw `dict`s around.
- Never read, print or commit `.env` or any other secrets.
- Before making a change, explain what it is and why.

## Communication

- Be concise. Lead with the answer; bullets over paragraphs.
- No recaps of what you just did unless asked.
- Explain *why* only for non-obvious decisions, in one line.
- Show diffs, not full files.

## Review checklist

Apply this to every change:

- Money is `Decimal`, never `float`. Display it with `:.2f`.
- No magic values: use `None` or an enum as a sentinel, never `0` or `""`.
- Every optional field has a comment saying when it's missing.
- Models are immutable: `frozen=True`, and tuples instead of lists.
- Every assumption about API data has a test.
- No secrets in code, logs or tests.
- Errors are handled or raised with a clear message, never swallowed.

## Pull requests

- Every PR body ends its description with the section from `.github/pull_request_template.md`: `## Release note (user-facing, plain language)`, then one sentence a non-engineer understands, or `none` for internal changes. `gh pr create --body`/`--body-file` skips the template, so add the section by hand.
- Every PR gets exactly one label: `feature`, `fix`, `breaking`, `internal` or `dependencies`. `.github/release.yml` uses these labels to sort GitHub's generated release notes into sections. `internal` and `dependencies` PRs are left out of the notes.
- When a release is published, `.github/workflows/release-update.yml` runs `scripts/release_update.py`. The script collects the release-note lines of PRs merged since the previous release and asks Claude (`claude-opus-5-5`, server-side refusal fallbacks on) for a short stakeholder update: action needed, what's new, what's fixed. The draft appears **only in the workflow run summary**, together with the notes it came from and any PRs missing a note. A person reviews it and posts it to Slack by hand, because release notes are a promise to users. Don't make it post automatically.
  - The workflow's only secret is the repo secret `ANTHROPIC_API_KEY`. It isn't read when no PR has a user-facing note.
  - Its token is read-only (`contents: read`, `pull-requests: read`).
  - PR text reaches Claude inside `<release_notes>` tags, and the system prompt tells Claude to treat it as data.
  - Notes longer than `MAX_NOTE_CHARS` (500) are never sent to Claude. They're listed in the summary instead, so the input cost stays capped. PR authors can edit a description after it merges, so the human sign-off is the real protection against injected text.

## Configuration

Credentials come from environment variables. Entry points (`kroger_agent:main` and the `__main__` block in `client.py`) call `load_dotenv()` to fill them from `.env` (gitignored). Importing the client never loads `.env`; a test checks this.
- `KROGER_CLIENT_ID`
- `KROGER_CLIENT_SECRET`
- `ANTHROPIC_API_KEY`, for `kroger-agent` only (or sign in with `ant auth login`, which the SDK picks up)
- `KROGER_TRACE_DIR` (optional): where run traces go; default `~/.kroger-agent/traces`. Not a secret.
- `KROGER_REPLAY` (optional): path to a fixture from `scripts/record_fixture.py`. When set, Kroger replies come from that file (see `replay.py`). Unset or empty means live mode.

## Architecture

- `src/kroger_agent/client.py` holds `KrogerClient`, a context manager around one synchronous `httpx.Client` (`with KrogerClient() as kroger:`; the connection closes on exit). Each method calls `raise_for_status()` and then parses the reply with `Model.model_validate_json(r.content)`:
  - `get_token() -> Token`: OAuth2 **client-credentials** grant with scope `product.compact`. This only allows public product and location data. Cart or user endpoints would need the authorization-code flow and other scopes.
  - `find_store(zip_code) -> Location`: `/locations`, returns the nearest store. It raises `LookupError` if there is none. The store's `location_id` is needed for product search, because prices and stock are per store.
  - `search(term, location_id) -> list[Product]`: `/products`, returns up to 5 matches.
  - `search_all(term, location_id) -> DealSearch`: every match, best deal first, plus Kroger's `total` and a `capped` flag. No LLM.
    - Pages through `/products` with `filter.limit=PAGE_SIZE` (50, Kroger's max) and a **0-based** `filter.start`. A live call showed this, though the docs say 1..250. `start` above 250 gets a 400.
    - Stops on a short page, when `meta.pagination.total` is reached, or at `MAX_PAGES` (5, so 250 products). Hitting the cap logs a warning and sets `capped=True`.
    - Term search is fuzzy and its order can shift between pages, so a product seen twice is kept once, by `product_id`.
    - `best_first` sorts: on sale by `pct_off` (highest first), then other priced, then unpriced. Ties sort by description.
- `src/kroger_agent/replay.py` is replay mode. `KrogerClient()` reads `KROGER_REPLAY` when it is built and, if set, gives its `httpx.Client` an `httpx.MockTransport` that answers from the fixture, so parsing and paging run as in live mode.
  - `_get` requests no token and sends no `Authorization` header. The transport answers only `GET /locations` and `GET /products`; anything else raises `ReplayError` (a `LookupError`, so `service.ask` shows its message).
  - A zip or `location_id` other than the fixture's raises `ReplayError`. A different search term only logs a warning, because Claude picks its own terms; every search gets the recorded results.
  - `/products` serves slices of the recorded list by `filter.start`/`filter.limit`; past the end is an empty page. A 50-product fixture therefore ends with `capped=False` while `total` stays Kroger's recorded count.
  - Prices pass through `json.dumps` as JSON numbers, which round-trip exactly, and are parsed into `Decimal` as in live mode.
  - An autouse fixture in `tests/conftest.py` clears `KROGER_REPLAY`, so a value in the shell can't bypass respx.
- `evals/` holds the golden evals. `scripts/record_fixture.py TERM ZIP` saves Kroger's raw `/locations` and `/products` replies to `evals/fixtures/<term>.json`. `evals/cases.yaml` lists the cases, and `evals/run_evals.py` runs each through `service.ask` with `KROGER_REPLAY` set to its fixture (Anthropic is called and billed, Kroger is not), then grades the answer in plain code, with no LLM judge.
  - Each `correct_when` id names a check function in `CORRECT_CHECKS`. Each `wrong_when` trap lists products in `picks` / `called_on_sale` / `unlabeled_flavor`. Products have an ID and a regex in the case's `products`. `expected.equivalent_ids` lists products that are just as right as `expected.product_id` (Q4's salted and unsalted sticks): the pick checks accept any of them, and setup checks each has the pick's prices and size. `alternative_offered` is the one `correct_when` rule that names products, in `alternatives_include`: it passes when one is among `AgentResult.alternatives` (Q3's normal carton). Pydantic (`extra="forbid"`) rejects unknown ids, keys and product names.
  - Facts come from data: the pick, its price, regular price, sale flag and unit price are read from `AgentResult.pick`, and `picks` traps compare its `product_id`. No pick (null, or a plain-text answer) fails every `correct_when` rule. The fact checks (`pick_price`, `pick_on_sale`, `pick_unit_price`) fail unless the pick is the expected product, because another product can share its prices.
  - Text checks are only for claims that live in the wording: `answer_states_pick` (the text quotes the pick's `$` price, its regular price when on sale, and its `x.xx¢`, exactly), `answer_is_grounded` (every `$` or `¢` figure is one sent to Claude as written: `$x.xx` a sent regular or promo price, `x.xx¢` a sent per-ounce price, where "fl oz" or "ct"/"egg" must be that deal's unit but a plain "oz"/"ounce" matches either ounce, since Kroger writes some liquids in plain oz; `$3.51¢` and dollars per ounce always fail; percentages and sizes aren't money), `called_on_sale` (a block naming only that product has a sale word not right after a negation like "no sale") and `unlabeled_flavor` (a block naming the product, or the paragraph its list sits under, must say "flavor"). Blocks are paragraphs, list items and table rows. Every product needs a regex, so a block naming two products isn't read as naming one.
  - Setup checks use `AgentResult.deals`: every tracked product was sent to Claude, each regex matches only its own product's description plus size (some products differ only by size), and the expected prices and size match. A trap product the agent didn't send passes (its traps can't fire) if its regex matches nothing sent. A missing pick fails: the agent never showed Claude the answer. Any other setup failure means the case or fixture is wrong.
  - `--runs N` runs each case N times, prints each run's failed rules and, for a failed run, the answer, then each rule's pass rate. An agent error fails every rule for that run. `--show-all` prints passing runs' answers too.
  - `tests/test_run_evals.py` tests the grader on made-up `AgentResult`s. It never runs the agent.
- `src/kroger_agent/models.py` holds frozen Pydantic v2 models with only the fields the client uses. Unknown fields are ignored.
  - API models extend `KrogerModel`, which maps Kroger's camelCase keys to snake_case attributes (`locationId` → `location_id`). `Token` is a plain `BaseModel` because the OAuth reply is already snake_case. Its `access_token` is a `SecretStr` with `hide_input_in_errors=True`, so it never appears in reprs or validation errors. Read it only through `client._auth_headers()`.
  - `LocationsResponse` and `ProductsResponse` parse the `{"data": [...]}` wrapper. `ProductsResponse.meta.pagination` is optional, because Kroger's doc examples show `"meta": {}`. Only `total` is modeled, so odd `start`/`limit` values can't fail a search.
  - `Product.product_id` is required, because removing duplicates depends on it. A product without it fails validation, in `search()` too.
  - `DealSearch` (frozen) holds `deals`, `total` (Kroger's `pagination.total` from the last page read, or `None` when Kroger sent none) and `capped`. Kroger's count stops at `KROGER_MAX_TOTAL` (1000), so `total_is_minimum` is true at that value.
  - `Deal` is a frozen plain `BaseModel` that `search_all` builds with `Deal.from_product`; it is not parsed from the API, so it has no camelCase aliases. Its `regular`, `promo` and `pct_off` fields are `Decimal | None`.
    - `size` is Kroger's size text from the priced item (else the first item), and `quantity` is `units.parse_size(size)`; both `None` when missing or unreadable. `price_now` is the promo when on sale, else regular. `per_unit` is `price_now / quantity.amount` in dollars (per ounce, or per item for a count), `None` without both. `cents_per_unit` is `per_unit` in cents rounded half-up to 0.01: the one rounding shared by what Claude sees, the structured pick and the eval.
    - A promo that is 0 or not below the regular price means not on sale, so `promo` and `pct_off` are `None`.
    - `pct_off` is rounded half-up to 0.1. With no price at the store, all three are `None`. `on_sale` is `pct_off is not None`.
  - Prices live on `Product.items[].price` (`regular`, `promo`), stored as `Decimal`. `regular` must be > 0 and `promo` >= 0; Kroger's promo `0` ("no promotion") is turned into `None`. `items` is a tuple. A price can be missing, so `Item.price` is optional. `Item.size` is optional too. `Product.priced_item` is the first item with a price; `Product.price` is its price, or `None`.
- `src/kroger_agent/units.py:parse_size` turns Kroger's size text into a `Quantity` in ounces or items. It reads gal/gallon, qt/quart, pt/pint, fl oz, oz, lb (plurals, `lb's`), fractions (`1/2 gal`), decimals, counts (`12 ct`, `18 ct.`, `6 count`, `4 sticks`, `12 bottles`) and packs. A size is `[N items /] AMOUNT UNIT [/ M pk]`:
  - A volume after items is each item's: `6 ct / 8 fl oz` = 48 fl oz.
  - A weight after items is the total: `4 sticks / 16 oz` = 16 oz, `12 ct / 24 oz` = 24 oz. That matches every such size in the fixtures, and keeps butter sticks comparable with 16 oz boxes.
  - A trailing `M pk` multiplies: `4 sticks / 16 oz / 2 pk` = 32 oz. Items alone (`12 ct`) are a count, priced per item.
  - `Unit.FL_OZ` (volume), `Unit.OZ` (weight) and `Unit.COUNT` (`ct`, items) are never compared. A bare `oz` is weight, though Kroger writes some liquids that way.
  - Anything else (`ml`, `each`, zero amounts) gives `None`, so no unit price, never a guess. `tests/test_units.py` lists the formats seen in real replies.
- Token caching: `KrogerClient` reuses its token until `expires_in - min(60, expires_in // 2)` seconds after it was requested. The margin is capped at half so short-lived tokens aren't refreshed on every call.
  - Times use an injectable monotonic `clock` (default `time.monotonic`). Expiry is relative to Kroger's `expires_in`, so clock skew with Kroger doesn't matter.
  - On a 401, `_get` drops the cached token, gets a new one and retries **once**. A second 401 raises.
  - Tests pass a `FakeClock` and move `clock.now` instead of waiting.
- Tests (`tests/`) mock all HTTP with respx's `respx_mock` fixture, which fails on any request that isn't mocked. An autouse fixture in `tests/conftest.py` sets fake `KROGER_CLIENT_ID`/`KROGER_CLIENT_SECRET` for every test with `monkeypatch`. Because nothing loads `.env` on import, the real values never reach the tests.
- `.pre-commit-config.yaml` pins remote hooks to full commit SHAs, with the version in a `# frozen:` comment. `tests/test_precommit_config.py` fails if a `rev:` is a tag. Update with `uv run pre-commit autoupdate --freeze`, then check the result: it picks the newest tag reachable from each repo's default branch, which can be older than the newest release.
  - `check-added-large-files` (500 KB) skips `evals/fixtures/`, because fixtures are Kroger's raw replies and can't be trimmed. The local mypy hook checks `src tests scripts evals`, like CI.
- `scripts/` holds repo tooling that isn't part of the `kroger_agent` package. pytest finds it through `pythonpath = ["scripts", "evals"]` in `pyproject.toml`, and mypy checks it. Tests for `release_update.py` mock GitHub with respx. They replace the Anthropic client with a fake object, because the SDK sends through `httpx2`, which respx doesn't intercept.
- CI (`.github/workflows/ci.yml`) runs on PRs and pushes to `main` with a read-only token and no secrets. It runs `uv sync --locked`, the four local checks (ruff check, ruff format --check, mypy --strict, pytest) and `pip-audit` on the exported lock file. Every `uses:` must be `owner/repo@<40-char SHA>  # vX.Y.Z`; `tests/test_github_actions.py` fails otherwise. Dependabot (`.github/dependabot.yml`) updates uv deps and the action pins weekly.
- Two AI review workflows run on every PR from this repo. Both skip forks and Dependabot PRs, which get no secrets. Both use the `ANTHROPIC_API_KEY` secret with `claude-opus-5-5`, a read-only contents token plus `pull-requests: write` to post comments, and cancel the older run on a new push.
  - `claude-review.yml` (`anthropics/claude-code-action`) checks the diff against this file's Standards and Review checklist, and posts inline comments. It uses `github_token` instead of the Claude GitHub App, so it needs no `id-token` permission. It is limited by `--max-turns 15` and can't push or approve.
  - `security-review.yml` (`anthropics/claude-code-security-review`) has no turn or token limit, only `claudecode-timeout: 15`. Its README says it isn't hardened against prompt injection, which is another reason it skips untrusted PRs.
    - It reports success even when its scan fails. The workflow's "Fail if the security scan errored" step reads `claudecode-results.json` and fails the job if the file is missing or holds an `error`.
    - By default it scans only a PR's first commit: a cached marker from any earlier commit turns later scans off, even if that first scan failed. The workflow sets `run-every-commit: true` so every push is scanned. That costs more per PR and may repeat comments on findings that are still there. Don't remove it, or later pushes go unreviewed and the "missing results" check fails every time.
  - The security-review project publishes no releases, so its pin is a `main` commit with a `# main @ YYYY-MM-DD` comment. `tests/test_github_actions.py` allows that only for actions in `UNTAGGED_ACTIONS`. Dependabot can't update that pin, so refresh it by hand.
  - Both read CLAUDE.md from the PR's own checkout, so a PR can change the rules it's reviewed against. Review changes to CLAUDE.md yourself.
- `src/kroger_agent/agent.py` holds `run_agent_with_deals(question, zip_code, *, client, kroger) -> AgentResult`, a hand-written tool-use loop on `client.messages.create` (no framework, no Tool Runner). `run_agent` (same arguments) returns just `.answer`.
  - Claude finishes by calling `give_answer(answer, pick, alternatives)` (`strict: true`) on its own. `pick` and `alternatives` are refs ("p1", "p2", …) that `Catalog` gives each product the first time it's sent. The loop resolves them to the `Deal`s it sent, so `AgentResult.pick` and `.alternatives` are `PickedDeal`s (product_id, size, `price`, `regular_price`, `on_sale`, `cents_per_unit`, `unit`) built from Kroger's data, never from Claude's text. Claude never sees product IDs.
    - An unknown or repeated ref, invalid input, or `give_answer` in the same turn as a search goes back as an `is_error` result, and Claude can retry. A valid call ends the loop with no `tool_result` sent, since no request follows.
    - A plain-text `end_turn` is still accepted, with `pick=None` and no alternatives. `pick` is also `None` when Claude says nothing fits.
  - `AgentResult.deals` holds every `Deal` sent to Claude in a successful `search_deals` result (up to `MAX_DEALS` per search), each `product_id` once, sorted by `best_first`. It can hold more items than the answer mentions.
  - `MODEL` (`claude-haiku-5-5`) is the one place to switch models. Haiku 5.5 has no server-side refusal fallback, so requests send no `fallbacks`; add `fallbacks="default"` if `MODEL` moves to Sonnet/Opus 5.5. No `tool_choice` is sent, because forcing a tool returns a 400 on Opus/Sonnet 5.5.
  - Two tools. `search_deals(term)` (`strict: true`) wraps `search_all`. `rank_for_term` picks the `MAX_DEALS` sent: most words of the term in the description first (plural `s` ignored), then lowest `per_unit`; unpriced or unsized deals go last within their relevance, and ties keep `best_first` order. `per_unit` is compared only within one unit: within a relevance, the unit most deals have comes first (equal counts keep `Unit`'s order), so for "eggs" the cartons (per ct) come before an egg nog that is cheaper per fl oz. It ranks in the agent, not by Kroger's fuzzy order, which in replay belongs to the recorded term. The store is found once from the zip, so Claude can't pick a `location_id`.
  - Each turn appends the whole `response.content`, because thinking (on by default) must go back unchanged. All `tool_result`s of a turn go back in one user message.
  - `refusal`, `max_tokens`, any other stop reason, an empty answer, or `MAX_TURNS` (8) calls raise `AgentError`.
  - Tool failures (unknown tool, invalid input, Kroger HTTP or network errors) go back as `is_error` results with a short message, never raised mid-loop.
  - Results carry Kroger's `total`, `total_is_minimum`, `capped`, and up to `MAX_DEALS` (10) `SentDeal`s (a `DealSummary` plus its `ref`): description, money as `"$1.99"` strings (`:.2f`), `size`, and `unit_price` as cents at the current price (`"3.51¢/fl oz"`, `"19.97¢/ct"`, `None` when unpriced or unsized), with no `product_id` and no floats.
  - The system prompt says: every price must come from a `search_deals` result; when `capped`, say "showing top results", the closest matches with the lowest unit price among the first `MAX_PAGES * PAGE_SIZE` (250) matches, never "first results"; say "at least <total>" when `total_is_minimum`; state no count when `total` is null; lead with one pick, the matching deal with the lowest `unit_price`, with its size, current price, whether it's a sale price and its `unit_price` as given; a big discount alone doesn't make the pick; compare `unit_price` only within one unit and never compute one; write a unit price only as the given cents figure, never in dollars or with a `$`; a plain product name means the standard version most shoppers mean ("Oreos" is original, "eggs" is large chicken eggs in the shell), and a cheaper other version may follow the pick only labeled as what it is (a different flavor, medium eggs); refs never appear in the answer; finish with one `give_answer` call on its own.
- `src/kroger_agent/service.py:ask(question, zip_code) -> AgentResult` is the one entry the CLI and UI share, so their error handling can't drift. Callers load `.env` first.
  - Before any call it checks the client's `api_key`, `auth_token` and `credentials`. With none set it raises `UserError(NO_CREDENTIALS)`, because the SDK would raise a bare `TypeError` on the first request.
  - `LookupError`, `AgentError`, `anthropic.AnthropicError` and `httpx.HTTPError` become a `UserError` whose text is one safe line. For API errors, `describe` gives only the error type and HTTP status, never the exception text, so keys and headers can't leak. `KeyError` is re-raised with its traceback, since it's a `LookupError` but means a bug or a missing env var.
- `src/kroger_agent/trace.py` holds run traces. `ask(..., trace_dir=...)` appends one `RunTrace` JSON line per run, failed runs included (`error_type` = class name only), to `<trace dir>/YYYY-MM-DD.jsonl` (UTC). The default is `~/.kroger-agent/traces`, outside any repo, so running from another folder never leaves traces there. A custom `KROGER_TRACE_DIR` inside a repo isn't git-ignored.
  - `run_agent_with_deals` takes an optional `recorder: TraceRecorder`. Per turn it stores `usage` tokens (cache tokens `None` when unreported) and `claude_ms`; per tool call the term, error, deal count, `total`/`capped`, every `"$x.xx"` sent to Claude (the eval's grounding check reads these) and `kroger_ms`. `totals.latency_ms` includes the store lookup.
  - Fields are copied one by one, never a raw response, header, env value or exception text; `tests/test_trace.py` checks no secret reaches a file. `trace.save` logs a warning on any failure and never breaks a run.
  - The CLI and UI pass `trace.trace_dir()`: `$KROGER_TRACE_DIR`, else `default_trace_dir()` (an empty value counts as unset). It's read on every call, because `.env` loads after import. An autouse fixture in `tests/conftest.py` sets `trace.ENABLED = False` and clears the env var, so tests write nothing unless one turns it on.
- `src/kroger_agent/__init__.py:main` is the `kroger-agent` console script: `QUESTION --zip ZIP`, prints the answer. On `UserError` it prints the message to stderr and exits 1. `anthropic` is a runtime dependency for this.
- `src/kroger_agent/ui.py` is the local Streamlit UI, and `kroger-agent-ui` (`ui:main`) serves it with `st.App(...).run()`. It holds no agent, Kroger or prompt logic: it calls `service.ask` and draws `AgentResult`.
  - Streamlit is in the `ui` extra for users and in the `dev` group, so `uv sync`, CI's mypy and pytest, and pip-audit cover it. The floor `>=1.58` is the first release whose `st.App` takes `on_script_error` (`st.App` itself arrived in 1.57).
  - `streamlit` is imported inside functions, so `main()` can print an install hint and the pure helpers work without it. Streamlit runs the file as `__main__`, and `page()` runs under that guard.
  - One click = one run: the Ask button's `on_click` callback validates input and sets `running`, and callbacks run before the rerun, so the button and both inputs are already disabled while `ask` runs. Inputs are disabled too, because editing one mid-run would rerun the script and repeat the call.
  - `UserError` shows its one line. Any other `Exception` is logged with its traceback to the terminal, and the page shows `UNEXPECTED`. Streamlit's rerun/stop signals are `BaseException`, so they pass through. `on_script_error` is the backstop and hides Streamlit's traceback.
  - Text from the catalog goes through `escape_markdown` (no links or emphasis). Claude's answer goes through `answer_markdown`, which escapes `\ [ ] < > $`: lists and bold still work, but links, images (which the browser would fetch) and `$...$` math don't. Catalog text Claude read could steer it into writing them.
    - Streamlit's Markdown (GFM) also links bare URLs, `www.` hosts and email addresses, and a backslash escape doesn't stop it (checked in Chrome). Both functions put those in code spans, which are never linked; closing punctuation stays outside. Only a browser shows whether a link renders, so check any change to this in one, not just with AppTest.
  - Tests use `AppTest.from_file` (no browser) and stub `service.ask` and `dotenv.load_dotenv`. The page imports both by name on every run, so patching the module attributes works.
- Tests for `agent.py` and `main` replace the Anthropic client with a fake object (the SDK's `httpx2` isn't intercepted by respx) and stub `KrogerClient`.
