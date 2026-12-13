"""Tests for the Kroger API client. All HTTP is mocked with respx."""

import base64
import importlib
from collections.abc import Iterator
from decimal import Decimal
from urllib.parse import parse_qs

import dotenv
import httpx
import pytest
import respx
from pydantic import ValidationError

import kroger_agent.client
from kroger_agent.client import BASE, KrogerClient, format_price
from kroger_agent.models import Price

TOKEN_URL = f"{BASE}/connect/oauth2/token"
TOKEN_REPLY = {"access_token": "test-token", "token_type": "bearer", "expires_in": 1800}


class FakeClock:
    """Monotonic clock the tests move by hand, so expiry needs no waiting."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def kroger(clock: FakeClock) -> Iterator[KrogerClient]:
    with KrogerClient(clock=clock) as client:
        yield client


def _mock_token(router: respx.MockRouter, expires_in: int = 1800) -> respx.Route:
    return router.post(TOKEN_URL).respond(
        json={**TOKEN_REPLY, "expires_in": expires_in}
    )


def test_get_token_uses_client_credentials(
    respx_mock: respx.MockRouter, kroger: KrogerClient
) -> None:
    route = _mock_token(respx_mock)

    token = kroger.get_token()

    assert token.access_token.get_secret_value() == "test-token"
    assert token.expires_in == 1800
    request = route.calls.last.request
    expected = base64.b64encode(b"test-id:test-secret").decode()
    assert request.headers["Authorization"] == f"Basic {expected}"
    assert parse_qs(request.content.decode()) == {
        "grant_type": ["client_credentials"],
        "scope": ["product.compact"],
    }


def test_get_token_raises_on_http_error(
    respx_mock: respx.MockRouter, kroger: KrogerClient
) -> None:
    respx_mock.post(TOKEN_URL).respond(401, json={"error": "invalid_client"})

    with pytest.raises(httpx.HTTPStatusError):
        kroger.get_token()


def test_find_store_returns_nearest_location(
    respx_mock: respx.MockRouter, kroger: KrogerClient
) -> None:
    _mock_token(respx_mock)
    route = respx_mock.get(f"{BASE}/locations").respond(
        json={"data": [{"locationId": "70300022", "name": "Ralphs", "chain": "X"}]}
    )

    store = kroger.find_store("90024")

    assert store.location_id == "70300022"
    assert store.name == "Ralphs"
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer test-token"
    assert request.url.params["filter.zipCode.near"] == "90024"
    assert request.url.params["filter.limit"] == "1"


def test_find_store_raises_when_no_store(
    respx_mock: respx.MockRouter, kroger: KrogerClient
) -> None:
    _mock_token(respx_mock)
    respx_mock.get(f"{BASE}/locations").respond(json={"data": []})

    with pytest.raises(LookupError, match="90024"):
        kroger.find_store("90024")


def test_find_store_rejects_malformed_response(
    respx_mock: respx.MockRouter, kroger: KrogerClient
) -> None:
    _mock_token(respx_mock)
    respx_mock.get(f"{BASE}/locations").respond(
        json={"data": [{"locationId": "70300022"}]}  # "name" is missing
    )

    with pytest.raises(ValidationError):
        kroger.find_store("90024")


def test_search_parses_products_and_prices(
    respx_mock: respx.MockRouter, kroger: KrogerClient
) -> None:
    _mock_token(respx_mock)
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

    products = kroger.search("milk", "70300022")

    assert [p.description for p in products] == ["Whole Milk", "Oat Milk", "2% Milk"]
    on_promo, no_price, second_item = (p.price for p in products)
    assert on_promo is not None
    assert on_promo.regular == Decimal("4.99")
    assert on_promo.promo == Decimal("3.99")
    assert no_price is None
    assert second_item is not None
    assert second_item.regular == Decimal("3.19")
    assert second_item.promo is None  # Kroger's 0 means "no promotion"

    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer test-token"
    assert request.url.params["filter.term"] == "milk"
    assert request.url.params["filter.locationId"] == "70300022"
    assert request.url.params["filter.limit"] == "5"


@pytest.mark.parametrize(
    ("price", "expected"),
    [
        (Price(regular=Decimal(5)), "$5.00"),
        (Price(regular=Decimal("4.99")), "$4.99"),
        (Price(regular=Decimal("3.5")), "$3.50"),
        (None, "no price"),
    ],
)
def test_format_price_always_shows_two_decimals(
    price: Price | None, expected: str
) -> None:
    assert format_price(price) == expected


def test_importing_client_does_not_load_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_load_dotenv(*args: object, **kwargs: object) -> bool:
        calls.append("called")
        return True

    with monkeypatch.context() as m:
        m.setattr(dotenv, "load_dotenv", fake_load_dotenv)
        importlib.reload(kroger_agent.client)
    importlib.reload(kroger_agent.client)  # restore the real load_dotenv binding

    assert calls == []


# --- token caching ------------------------------------------------------------

LOCATIONS_REPLY = {"data": [{"locationId": "70300022", "name": "Ralphs"}]}


def test_token_is_reused_until_shortly_before_expiry(
    respx_mock: respx.MockRouter, kroger: KrogerClient, clock: FakeClock
) -> None:
    token_route = _mock_token(respx_mock, expires_in=1800)  # margin: 60s

    kroger.get_token()
    clock.now += 1739.9
    kroger.get_token()
    assert token_route.call_count == 1

    clock.now += 0.1  # 1740s after the first token: within the 60s margin
    kroger.get_token()
    assert token_route.call_count == 2


def test_margin_is_capped_at_half_of_a_short_expires_in(
    respx_mock: respx.MockRouter, kroger: KrogerClient, clock: FakeClock
) -> None:
    token_route = _mock_token(respx_mock, expires_in=10)  # margin: min(60, 5) = 5s

    kroger.get_token()
    clock.now += 4.9
    kroger.get_token()
    assert token_route.call_count == 1

    clock.now += 0.1
    kroger.get_token()
    assert token_route.call_count == 2


def test_calls_share_one_token(
    respx_mock: respx.MockRouter, kroger: KrogerClient
) -> None:
    token_route = _mock_token(respx_mock)
    respx_mock.get(f"{BASE}/locations").respond(json=LOCATIONS_REPLY)
    respx_mock.get(f"{BASE}/products").respond(json={"data": []})

    store = kroger.find_store("90024")
    kroger.search("milk", store.location_id)

    assert token_route.call_count == 1


def test_401_gets_a_new_token_and_retries_once(
    respx_mock: respx.MockRouter, kroger: KrogerClient
) -> None:
    token_route = _mock_token(respx_mock)
    locations = respx_mock.get(f"{BASE}/locations")
    locations.side_effect = [
        httpx.Response(401),
        httpx.Response(200, json=LOCATIONS_REPLY),
    ]

    store = kroger.find_store("90024")

    assert store.name == "Ralphs"
    assert token_route.call_count == 2
    assert locations.call_count == 2


def test_second_401_raises_instead_of_looping(
    respx_mock: respx.MockRouter, kroger: KrogerClient
) -> None:
    token_route = _mock_token(respx_mock)
    locations = respx_mock.get(f"{BASE}/locations").respond(401)

    with pytest.raises(httpx.HTTPStatusError):
        kroger.find_store("90024")

    assert token_route.call_count == 2
    assert locations.call_count == 2


def test_context_manager_closes_the_http_client(clock: FakeClock) -> None:
    with KrogerClient(clock=clock) as client:
        assert not client._http.is_closed

    assert client._http.is_closed
