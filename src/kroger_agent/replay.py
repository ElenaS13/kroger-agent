"""Serve recorded Kroger replies instead of calling the API.

When KROGER_REPLAY names a fixture written by scripts/record_fixture.py,
KrogerClient sends its requests to `transport()` instead of the network.
"""

import json
import logging
import os
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

REPLAY_ENV = "KROGER_REPLAY"
JSON_HEADERS = {"content-type": "application/json"}

log = logging.getLogger(__name__)


class ReplayError(LookupError):
    """The fixture is unreadable, malformed, or has no reply for a request."""


class RecordedProducts(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[JsonValue, ...]  # the recorded products, in Kroger's order
    meta: JsonValue = None  # None when Kroger sent no meta


class ReplayFixture(BaseModel):
    """The parts of a recorded fixture replay needs; other fields are ignored."""

    model_config = ConfigDict(frozen=True)

    zip: str
    location_id: str
    term: str
    # Kept as JSON values and served back with json.dumps. Prices pass through
    # a float here, but JSON numbers round-trip exactly (4.49 stays 4.49), and
    # KrogerClient parses the served text into Decimal as in live mode.
    locations: JsonValue
    products: RecordedProducts


def replay_path() -> Path | None:
    """The fixture KROGER_REPLAY names, or None (live mode). Empty counts as unset."""
    value = os.environ.get(REPLAY_ENV)
    return Path(value) if value else None


def load(path: Path) -> ReplayFixture:
    try:
        return ReplayFixture.model_validate_json(path.read_bytes())
    except OSError as e:
        raise ReplayError(f"Cannot read {REPLAY_ENV} file {path}: {e.strerror}") from e
    except ValidationError as e:
        raise ReplayError(
            f"{path} is not a replay fixture ({e.error_count()} error(s))"
        ) from e


def _check(sent: str | None, recorded: str, name: str) -> None:
    if sent != recorded:
        raise ReplayError(f"Replay fixture is for {name} {recorded}, not {sent}")


def transport(fixture: ReplayFixture) -> httpx.MockTransport:
    """Answers GET /locations and /products from `fixture`; anything else raises."""
    locations = json.dumps(fixture.locations).encode()
    products = fixture.products

    def handle(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        match request.method, request.url.path:
            case "GET", "/v1/locations":
                _check(params.get("filter.zipCode.near"), fixture.zip, "zip")
                return httpx.Response(200, content=locations, headers=JSON_HEADERS)
            case "GET", "/v1/products":
                _check(params.get("filter.locationId"), fixture.location_id, "location")
                term = params.get("filter.term")
                if term != fixture.term:
                    log.warning(
                        "Replaying the %r results for search %r", fixture.term, term
                    )
                # Slice the recorded list as Kroger pages it; past the end is empty.
                start = int(params.get("filter.start", "0"))
                limit = int(params.get("filter.limit", str(len(products.data))))
                page: dict[str, JsonValue] = {
                    "data": list(products.data[start : start + limit])
                }
                if products.meta is not None:
                    page["meta"] = products.meta
                body = json.dumps(page).encode()
                return httpx.Response(200, content=body, headers=JSON_HEADERS)
        raise ReplayError(
            f"Replay has no reply for {request.method} {request.url.path}"
        )

    return httpx.MockTransport(handle)
