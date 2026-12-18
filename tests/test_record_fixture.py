import json
from pathlib import Path

import pytest
import respx
from check_kroger import BASE
from record_fixture import build_fixture, fixture_name, record

TOKEN = "fake-token-value-123"
LOCATIONS = b'{"data": [{"locationId": "70100123", "name": "Ralphs"}]}'
# 2.50 would become 2.5 if the reply were re-serialized.
PRODUCTS = (
    b'{"data": [{"productId": "1", "description": "Milk",'
    b' "items": [{"price": {"regular": 2.50, "promo": 0}}]}],'
    b' "meta": {"pagination": {"total": 1}}}'
)


def mock_kroger(respx_mock: respx.MockRouter, locations: bytes = LOCATIONS) -> None:
    respx_mock.post(f"{BASE}/connect/oauth2/token").respond(
        json={"access_token": TOKEN, "expires_in": 1800}
    )
    respx_mock.get(f"{BASE}/locations").respond(content=locations)
    respx_mock.get(f"{BASE}/products").respond(content=PRODUCTS)


@pytest.mark.parametrize(
    ("term", "name"),
    [("milk", "milk.json"), ("Whole Milk", "whole-milk.json"), ("../x", "x.json")],
)
def test_fixture_name_is_a_safe_slug(term: str, name: str) -> None:
    assert fixture_name(term) == name


def test_fixture_name_rejects_term_without_letters() -> None:
    with pytest.raises(ValueError, match="no letters"):
        fixture_name("!!!")


def test_record_saves_raw_replies_and_metadata(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    mock_kroger(respx_mock)

    path = record("Whole Milk", "90024", tmp_path)

    text = path.read_text(encoding="utf-8")
    assert path == tmp_path / "whole-milk.json"
    assert PRODUCTS.decode() in text  # byte for byte, 2.50 kept
    assert LOCATIONS.decode() in text
    assert TOKEN not in text
    data = json.loads(text)
    assert data["zip"] == "90024"
    assert data["term"] == "Whole Milk"
    assert data["location_id"] == "70100123"
    assert len(data["recorded_on"]) == len("2026-12-18")


def test_record_sends_store_id_to_products(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    mock_kroger(respx_mock)

    record("milk", "90024", tmp_path)

    sent = respx_mock.calls.last.request.url.params
    assert sent["filter.locationId"] == "70100123"
    assert sent["filter.term"] == "milk"


def test_record_refuses_to_overwrite_without_force(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    (tmp_path / "milk.json").write_text("old", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--force"):
        record("milk", "90024", tmp_path)  # no HTTP mocked: fails before any call

    mock_kroger(respx_mock)
    record("milk", "90024", tmp_path, force=True)
    assert (tmp_path / "milk.json").read_text(encoding="utf-8") != "old"


def test_record_raises_and_writes_nothing_when_no_store(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    mock_kroger(respx_mock, locations=b'{"data": []}')

    with pytest.raises(LookupError, match="90024"):
        record("milk", "90024", tmp_path)
    assert not any(tmp_path.iterdir())


def test_record_refuses_reply_that_echoes_the_token(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    echo = f'{{"data": [{{"locationId": "{TOKEN}", "name": "x"}}]}}'.encode()
    mock_kroger(respx_mock, locations=echo)

    with pytest.raises(RuntimeError, match="token"):
        record("milk", "90024", tmp_path)
    assert not any(tmp_path.iterdir())


def test_build_fixture_rejects_non_json_reply() -> None:
    with pytest.raises(ValueError, match="products"):
        build_fixture(
            term="milk",
            zip_code="90024",
            location_id="1",
            recorded_on="2026-12-18",
            locations_raw=LOCATIONS,
            products_raw=b"<html>",
        )
