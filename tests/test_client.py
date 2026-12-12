"""Tests for the Kroger API client. All HTTP is mocked with respx."""

import base64
from decimal import Decimal
from urllib.parse import parse_qs

import httpx
import pytest
import respx
from pydantic import ValidationError

from kroger_agent.client import BASE, find_store, get_token, search
from kroger_agent.models import Token

TOKEN = Token(access_token="test-token")


def test_get_token_uses_client_credentials(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(f"{BASE}/connect/oauth2/token").respond(
        json={"access_token": "abc", "token_type": "bearer", "expires_in": 1800}
    )

    token = get_token()

    assert token.access_token == "abc"
    request = route.calls.last.request
    expected = base64.b64encode(b"test-id:test-secret").decode()
    assert request.headers["Authorization"] == f"Basic {expected}"
    assert parse_qs(request.content.decode()) == {
        "grant_type": ["client_credentials"],
        "scope": ["product.compact"],
    }


def test_get_token_raises_on_http_error(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(f"{BASE}/connect/oauth2/token").respond(
        401, json={"error": "invalid_client"}
    )

    with pytest.raises(httpx.HTTPStatusError):
        get_token()


def test_find_store_returns_nearest_location(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.get(f"{BASE}/locations").respond(
        json={"data": [{"locationId": "70300022", "name": "Ralphs", "chain": "X"}]}
    )

    store = find_store(TOKEN, "90024")

    assert store.location_id == "70300022"
    assert store.name == "Ralphs"
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer test-token"
    assert request.url.params["filter.zipCode.near"] == "90024"
    assert request.url.params["filter.limit"] == "1"


def test_find_store_raises_when_no_store(respx_mock: respx.MockRouter) -> None:
    respx_mock.get(f"{BASE}/locations").respond(json={"data": []})

    with pytest.raises(LookupError, match="90024"):
        find_store(TOKEN, "90024")


def test_find_store_rejects_malformed_response(respx_mock: respx.MockRouter) -> None:
    respx_mock.get(f"{BASE}/locations").respond(
        json={"data": [{"locationId": "70300022"}]}  # "name" is missing
    )

    with pytest.raises(ValidationError):
        find_store(TOKEN, "90024")


def test_search_parses_products_and_prices(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.get(f"{BASE}/products").respond(
        json={
            "data": [
                {
                    "description": "Whole Milk",
                    "items": [{"price": {"regular": 4.99, "promo": 3.99}}],
                },
                {"description": "Oat Milk", "items": [{"itemId": "1"}]},
                {
                    "description": "2% Milk",
                    "items": [{}, {"price": {"regular": 3.19, "promo": 0}}],
                },
            ]
        }
    )

    products = search(TOKEN, "milk", "70300022")

    assert [p.description for p in products] == ["Whole Milk", "Oat Milk", "2% Milk"]
    on_promo, no_price, second_item = (p.price for p in products)
    assert on_promo is not None
    assert on_promo.regular == Decimal("4.99")
    assert on_promo.promo == Decimal("3.99")
    assert no_price is None
    assert second_item is not None
    assert second_item.regular == Decimal("3.19")
    assert second_item.promo == Decimal(0)

    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer test-token"
    assert request.url.params["filter.term"] == "milk"
    assert request.url.params["filter.locationId"] == "70300022"
    assert request.url.params["filter.limit"] == "5"
