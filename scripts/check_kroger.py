"""Check Kroger API access end to end: token -> nearest store -> "milk" search.

Usage: uv run scripts/check_kroger.py ZIP
"""

import os
import sys

import httpx
from dotenv import load_dotenv

from kroger_agent.models import LocationsResponse, Price, ProductsResponse, Token

BASE = "https://api.kroger.com/v1"
TERM = "milk"
SHOW = 3


def get_token(http: httpx.Client) -> Token:
    """Client-credentials grant: app-only token for public product/location data."""
    r = http.post(
        "/connect/oauth2/token",
        # HTTP Basic auth with id:secret; httpx encodes it, we never print it.
        auth=(os.environ["KROGER_CLIENT_ID"], os.environ["KROGER_CLIENT_SECRET"]),
        data={"grant_type": "client_credentials", "scope": "product.compact"},
    )
    r.raise_for_status()
    return Token.model_validate_json(r.content)  # access_token is a SecretStr


def format_price(price: Price | None) -> str:
    if price is None:
        return "no price at this store"
    text = f"${price.regular:.2f}"
    if price.promo is not None and price.promo < price.regular:
        text += f" (sale ${price.promo:.2f})"
    return text


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: uv run scripts/check_kroger.py ZIP")
    zip_code = sys.argv[1]

    load_dotenv()  # fills KROGER_CLIENT_ID / KROGER_CLIENT_SECRET from .env

    with httpx.Client(base_url=BASE, timeout=10) as http:
        token = get_token(http)
        headers = {"Authorization": f"Bearer {token.access_token.get_secret_value()}"}

        # Prices and stock are per store, so find the nearest one first.
        r = http.get(
            "/locations",
            headers=headers,
            params={"filter.zipCode.near": zip_code, "filter.limit": 1},
        )
        r.raise_for_status()
        stores = LocationsResponse.model_validate_json(r.content).data
        if not stores:
            sys.exit(f"No Kroger store found near {zip_code}")
        store = stores[0]
        print(f"Store: {store.name}")

        r = http.get(
            "/products",
            headers=headers,
            params={
                "filter.term": TERM,
                "filter.locationId": store.location_id,
                "filter.limit": SHOW,
            },
        )
        r.raise_for_status()
        for p in ProductsResponse.model_validate_json(r.content).data:
            print(f"- {p.description}: {format_price(p.price)}")


if __name__ == "__main__":
    main()
