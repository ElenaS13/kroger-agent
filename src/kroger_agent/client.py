import os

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


def get_token() -> Token:
    """Get an app token using KROGER_CLIENT_ID/SECRET from the environment.

    Importing this module does not load .env; entry points call load_dotenv().
    """
    r = httpx.post(
        f"{BASE}/connect/oauth2/token",
        auth=(os.environ["KROGER_CLIENT_ID"], os.environ["KROGER_CLIENT_SECRET"]),
        data={"grant_type": "client_credentials", "scope": "product.compact"},
    )
    r.raise_for_status()
    return Token.model_validate_json(r.content)


def _auth_headers(token: Token) -> dict[str, str]:
    """The only place the token's secret value is read."""
    return {"Authorization": f"Bearer {token.access_token.get_secret_value()}"}


def find_store(token: Token, zip_code: str) -> Location:
    r = httpx.get(
        f"{BASE}/locations",
        headers=_auth_headers(token),
        params={"filter.zipCode.near": zip_code, "filter.limit": 1},
    )
    r.raise_for_status()
    stores = LocationsResponse.model_validate_json(r.content).data
    if not stores:
        raise LookupError(f"No Kroger store found near {zip_code}")
    return stores[0]


def search(token: Token, term: str, location_id: str) -> list[Product]:
    r = httpx.get(
        f"{BASE}/products",
        headers=_auth_headers(token),
        params={
            "filter.term": term,
            "filter.locationId": location_id,
            "filter.limit": 5,
        },
    )
    r.raise_for_status()
    return ProductsResponse.model_validate_json(r.content).data


def format_price(price: Price | None) -> str:
    """Format a regular price for display, e.g. "$5.00", or "no price"."""
    return f"${price.regular:.2f}" if price else "no price"


if __name__ == "__main__":
    load_dotenv()
    t = get_token()
    store = find_store(t, "90024")  # put your zip here
    print("Store:", store.name)
    for p in search(t, "milk", store.location_id):
        print("-", p.description, format_price(p.price))
