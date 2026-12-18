import logging
import os
import time
from collections.abc import Callable, Iterable
from decimal import Decimal
from operator import attrgetter
from typing import NamedTuple, Self

import httpx
from dotenv import load_dotenv

from kroger_agent import replay
from kroger_agent.models import (
    Deal,
    DealSearch,
    Location,
    LocationsResponse,
    Price,
    Product,
    ProductsResponse,
    Token,
)

BASE = "https://api.kroger.com/v1"
MAX_REFRESH_MARGIN = 60  # seconds before expiry to fetch a new token
PAGE_SIZE = 50  # Kroger's maximum filter.limit
# Caps one search at 250 products. The last page starts at 200; Kroger rejects
# filter.start above 250 with a 400.
MAX_PAGES = 5

log = logging.getLogger(__name__)


def _auth_headers(token: Token) -> dict[str, str]:
    """The only place the token's secret value is read."""
    return {"Authorization": f"Bearer {token.access_token.get_secret_value()}"}


class _CachedToken(NamedTuple):
    token: Token
    refresh_at: float  # clock() value at which the token is no longer reused


class KrogerClient:
    """Kroger API client that reuses its app token until shortly before expiry.

    Use as a context manager so the HTTP connection is closed. Credentials come
    from KROGER_CLIENT_ID/SECRET in the environment; importing this module does
    not load .env, entry points call load_dotenv(). `clock` must be monotonic
    seconds; tests pass a fake one to simulate expiry without waiting.

    With KROGER_REPLAY set to a recorded fixture, /locations and /products are
    answered from that file: no network call and no token request.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        path = replay.replay_path()  # read here, not on import: .env loads later
        self._replaying = path is not None
        if path is None:
            self._http = httpx.Client(base_url=BASE)
        else:
            log.warning("Replay mode: Kroger replies come from %s", path)
            transport = replay.transport(replay.load(path))
            self._http = httpx.Client(base_url=BASE, transport=transport)
        self._clock = clock
        self._cached: _CachedToken | None = None  # None until the first token

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def get_token(self) -> Token:
        """The cached token, or a new one once the cached one is near expiry."""
        if self._cached is not None and self._clock() < self._cached.refresh_at:
            return self._cached.token
        requested_at = self._clock()  # before the request, so expiry errs early
        r = self._http.post(
            "/connect/oauth2/token",
            auth=(os.environ["KROGER_CLIENT_ID"], os.environ["KROGER_CLIENT_SECRET"]),
            data={"grant_type": "client_credentials", "scope": "product.compact"},
        )
        r.raise_for_status()
        token = Token.model_validate_json(r.content)
        # Short-lived tokens would otherwise be refreshed on every call.
        margin = min(MAX_REFRESH_MARGIN, token.expires_in // 2)
        self._cached = _CachedToken(token, requested_at + token.expires_in - margin)
        return token

    def _get(self, path: str, params: dict[str, str | int]) -> httpx.Response:
        """GET with the app token; on a 401, get a new token and retry once."""
        if self._replaying:  # the fixture needs no token, so none is requested
            r = self._http.get(path, params=params)
            r.raise_for_status()
            return r
        r = self._http.get(path, headers=_auth_headers(self.get_token()), params=params)
        if r.status_code == httpx.codes.UNAUTHORIZED:
            self._cached = None
            r = self._http.get(
                path, headers=_auth_headers(self.get_token()), params=params
            )
        r.raise_for_status()
        return r

    def find_store(self, zip_code: str) -> Location:
        r = self._get(
            "/locations", {"filter.zipCode.near": zip_code, "filter.limit": 1}
        )
        stores = LocationsResponse.model_validate_json(r.content).data
        if not stores:
            raise LookupError(f"No Kroger store found near {zip_code}")
        return stores[0]

    def search(self, term: str, location_id: str) -> list[Product]:
        r = self._get(
            "/products",
            {
                "filter.term": term,
                "filter.locationId": location_id,
                "filter.limit": 5,
            },
        )
        return ProductsResponse.model_validate_json(r.content).data

    def search_all(self, term: str, location_id: str) -> DealSearch:
        """Every match for `term` at the store, up to MAX_PAGES pages, best deals first.

        Pages are requested with a 0-based `filter.start` offset. Kroger's docs
        say 1..250, but a live call with 0 returned the first result. Term search is
        fuzzy and its order can shift between requests, so a product seen on
        two pages is kept once. The result also carries Kroger's match count and
        whether the page cap cut the search short.
        """
        seen: dict[str, Deal] = {}
        total: int | None = None  # None until a page carries pagination
        capped = False
        for page in range(MAX_PAGES):
            start = page * PAGE_SIZE
            r = self._get(
                "/products",
                {
                    "filter.term": term,
                    "filter.locationId": location_id,
                    "filter.limit": PAGE_SIZE,
                    "filter.start": start,
                },
            )
            reply = ProductsResponse.model_validate_json(r.content)
            for product in reply.data:
                seen.setdefault(product.product_id, Deal.from_product(product))
            pagination = reply.meta.pagination if reply.meta else None
            if pagination is not None:
                total = pagination.total
            if len(reply.data) < PAGE_SIZE or (
                pagination is not None and start + PAGE_SIZE >= pagination.total
            ):
                break
        else:
            capped = True
            log.warning(
                "search_all(%r) stopped at the %d-page cap; more results exist",
                term,
                MAX_PAGES,
            )
        return DealSearch(deals=best_first(seen.values()), total=total, capped=capped)


def best_first(deals: Iterable[Deal]) -> tuple[Deal, ...]:
    """On sale by % off (highest first), then other priced, then unpriced.

    Ties sort by description so the order is the same on every run.
    """
    on_sale: list[tuple[Decimal, Deal]] = []
    priced: list[Deal] = []
    unpriced: list[Deal] = []
    for d in deals:
        if d.pct_off is not None:
            on_sale.append((d.pct_off, d))
        elif d.regular is not None:
            priced.append(d)
        else:
            unpriced.append(d)
    on_sale.sort(key=lambda pair: (-pair[0], pair[1].description))
    by_name = attrgetter("description")
    return (
        *(d for _, d in on_sale),
        *sorted(priced, key=by_name),
        *sorted(unpriced, key=by_name),
    )


def format_price(price: Price | None) -> str:
    """Format a regular price for display, e.g. "$5.00", or "no price"."""
    return f"${price.regular:.2f}" if price else "no price"


if __name__ == "__main__":
    load_dotenv()
    with KrogerClient() as kroger:
        store = kroger.find_store("90024")  # put your zip here
        print("Store:", store.name)
        for p in kroger.search("milk", store.location_id):
            print("-", p.description, format_price(p.price))
