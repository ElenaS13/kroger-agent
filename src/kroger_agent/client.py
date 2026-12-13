import os
import time
from collections.abc import Callable
from typing import NamedTuple, Self

import httpx
from dotenv import load_dotenv

from kroger_agent.models import (
    Location,
    LocationsResponse,
    Price,
    Product,
    ProductsResponse,
    Token,
)

BASE = "https://api.kroger.com/v1"
MAX_REFRESH_MARGIN = 60  # seconds before expiry to fetch a new token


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
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._http = httpx.Client(base_url=BASE)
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
