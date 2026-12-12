import os

import httpx
from dotenv import load_dotenv

from kroger_agent.models import (
    Location,
    LocationsResponse,
    Product,
    ProductsResponse,
    Token,
)

load_dotenv()
BASE = "https://api.kroger.com/v1"


def get_token() -> Token:
    r = httpx.post(
        f"{BASE}/connect/oauth2/token",
        auth=(os.environ["KROGER_CLIENT_ID"], os.environ["KROGER_CLIENT_SECRET"]),
        data={"grant_type": "client_credentials", "scope": "product.compact"},
    )
    r.raise_for_status()
    return Token.model_validate_json(r.content)


def find_store(token: Token, zip_code: str) -> Location:
    r = httpx.get(
        f"{BASE}/locations",
        headers={"Authorization": f"Bearer {token.access_token}"},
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
        headers={"Authorization": f"Bearer {token.access_token}"},
        params={
            "filter.term": term,
            "filter.locationId": location_id,
            "filter.limit": 5,
        },
    )
    r.raise_for_status()
    return ProductsResponse.model_validate_json(r.content).data


if __name__ == "__main__":
    t = get_token()
    store = find_store(t, "90024")  # put your zip here
    print("Store:", store.name)
    for p in search(t, "milk", store.location_id):
        price = f"${p.price.regular}" if p.price else "no price"
        print("-", p.description, price)
