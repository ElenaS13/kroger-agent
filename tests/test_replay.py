from decimal import Decimal
from pathlib import Path

import pytest
import respx
from record_fixture import build_fixture

from kroger_agent.client import KrogerClient
from kroger_agent.replay import REPLAY_ENV

# Two products from evals/fixtures/2-milk.json, trimmed to the fields the client reads.
LOCATIONS = b'{"data": [{"locationId": "70300759", "name": "Ralphs Fresh Fare"}]}'
PRODUCTS = (
    b'{"data": ['
    b'{"productId": "0001111041376", "description": "Ralphs\xc2\xae 2%'
    b' Reduced Fat Milk Gallon", "items": [{"price": {"regular": 4.99,'
    b' "promo": 4.49}}]},'
    b'{"productId": "0001111041375", "description": "Ralphs\xc2\xae 2%'
    b' Reduced Fat Milk Half Gallon", "items": [{"price": {"regular": 3.19,'
    b' "promo": 0}}]}'
    b'], "meta": {"pagination": {"total": 1000}}}'
)


def test_replay_returns_ralphs_gallon_on_sale_without_network(
    respx_mock: respx.MockRouter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = tmp_path / "milk.json"
    fixture.write_text(
        build_fixture(  # the recorder's own format, so the two can't drift
            term="milk",
            zip_code="90024",
            location_id="70300759",
            recorded_on="2026-12-18",
            locations_raw=LOCATIONS,
            products_raw=PRODUCTS,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(REPLAY_ENV, str(fixture))
    # Without credentials, any token request would fail with KeyError.
    monkeypatch.delenv("KROGER_CLIENT_ID")
    monkeypatch.delenv("KROGER_CLIENT_SECRET")

    with KrogerClient() as kroger:
        store = kroger.find_store("90024")
        found = kroger.search_all("milk", store.location_id)

    gallon = next(d for d in found.deals if d.product_id == "0001111041376")
    assert gallon.description == "Ralphs® 2% Reduced Fat Milk Gallon"
    assert gallon.promo == Decimal("4.49")
    assert gallon.regular == Decimal("4.99")
    assert gallon.on_sale
    assert found.total == 1000
    # respx_mock fails any request it didn't mock, and none were made.
    assert not respx_mock.calls
