"""Tests for the Pydantic models, parsed from small fake JSON payloads."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from kroger_agent.models import (
    Deal,
    DealSearch,
    Price,
    Product,
    ProductsResponse,
    Token,
)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (b'{"regular": 4.99, "promo": 3.99}', Decimal("3.99")),
        (b'{"regular": 4.99, "promo": 0}', None),
        (b'{"regular": 4.99, "promo": 0.0}', None),
        (b'{"regular": 4.99}', None),
    ],
)
def test_promo_zero_or_missing_is_none(
    payload: bytes, expected: Decimal | None
) -> None:
    assert Price.model_validate_json(payload).promo == expected


def test_product_items_are_an_immutable_tuple() -> None:
    product = Product.model_validate_json(
        b'{"productId": "1", "description": "Milk",'
        b' "items": [{"price": {"regular": 4.99}}]}'
    )

    assert isinstance(product.items, tuple)
    with pytest.raises(ValidationError):
        product.items = ()


def test_product_items_default_to_empty_tuple() -> None:
    product = Product.model_validate_json(b'{"productId": "1", "description": "Milk"}')

    assert product.items == ()
    assert product.price is None


def test_token_is_hidden_in_repr_and_errors() -> None:
    token = Token.model_validate_json(
        b'{"access_token": "fake-token-value", "expires_in": 1800}'
    )

    assert token.access_token.get_secret_value() == "fake-token-value"
    assert "fake-token-value" not in repr(token)
    assert "fake-token-value" not in str(token)

    with pytest.raises(ValidationError) as excinfo:
        Token.model_validate_json(b'{"acces_token": "fake-token-value"}')  # typo
    assert "fake-token-value" not in str(excinfo.value)


@pytest.mark.parametrize(
    "payload",
    [
        b'{"regular": 0}',
        b'{"regular": -4.99}',
        b'{"regular": 4.99, "promo": -1}',
    ],
)
def test_price_rejects_zero_or_negative_amounts(payload: bytes) -> None:
    with pytest.raises(ValidationError):
        Price.model_validate_json(payload)


@pytest.mark.parametrize("expires_in", [0, -1])
def test_token_rejects_non_positive_expires_in(expires_in: int) -> None:
    payload = f'{{"access_token": "fake-token-value", "expires_in": {expires_in}}}'
    with pytest.raises(ValidationError):
        Token.model_validate_json(payload)


def test_product_requires_product_id() -> None:
    """search_all removes duplicates by productId, so it must always be there."""
    with pytest.raises(ValidationError):
        Product.model_validate_json(b'{"description": "Milk"}')


@pytest.mark.parametrize(
    ("meta", "expected_total"),
    [
        (b'{"pagination": {"start": 0, "limit": 50, "total": 1000}}', 1000),
        (b"{}", None),  # Kroger's doc examples show an empty meta
        # Only total is read, so odd or missing start/limit must not fail a search
        (b'{"pagination": {"start": 0, "limit": 0, "total": 0, "x": 1}}', 0),
        (b'{"pagination": {"total": 7}}', 7),
    ],
)
def test_products_meta_pagination_is_optional(
    meta: bytes, expected_total: int | None
) -> None:
    reply = ProductsResponse.model_validate_json(b'{"data": [], "meta": ' + meta + b"}")

    assert reply.meta is not None
    pagination = reply.meta.pagination
    assert (pagination.total if pagination else None) == expected_total


def test_products_meta_can_be_absent() -> None:
    assert ProductsResponse.model_validate_json(b'{"data": []}').meta is None


def _deal(price: str) -> Deal:
    items = f'[{{"price": {price}}}]' if price else "[]"
    return Deal.from_product(
        Product.model_validate_json(
            f'{{"productId": "1", "description": "Milk", "items": {items}}}'
        )
    )


@pytest.mark.parametrize(
    ("price", "regular", "promo", "pct_off"),
    [
        ('{"regular": 4.00, "promo": 3.00}', "4.00", "3.00", "25.0"),
        ('{"regular": 3.00, "promo": 2.00}', "3.00", "2.00", "33.3"),  # rounded
        ('{"regular": 3.00, "promo": 1.00}', "3.00", "1.00", "66.7"),  # half up
        ('{"regular": 4.99, "promo": 0}', "4.99", None, None),  # 0: no promo
        ('{"regular": 4.99}', "4.99", None, None),
        ('{"regular": 4.99, "promo": 4.99}', "4.99", None, None),  # not lower
        ('{"regular": 4.99, "promo": 5.49}', "4.99", None, None),  # higher
        ("", None, None, None),  # no price at this store
    ],
)
def test_deal_prices_and_pct_off(
    price: str, regular: str | None, promo: str | None, pct_off: str | None
) -> None:
    deal = _deal(price)

    def dec(value: str | None) -> Decimal | None:
        return Decimal(value) if value is not None else None

    assert (deal.regular, deal.promo, deal.pct_off) == (
        dec(regular),
        dec(promo),
        dec(pct_off),
    )
    assert deal.on_sale is (pct_off is not None)
    assert all(
        isinstance(v, Decimal)
        for v in (deal.regular, deal.promo, deal.pct_off)
        if v is not None
    )


@pytest.mark.parametrize(
    ("total", "is_minimum"),
    [(None, False), (0, False), (999, False), (1000, True), (1001, True)],
)
def test_deal_search_total_is_minimum_at_krogers_limit(
    total: int | None, is_minimum: bool
) -> None:
    found = DealSearch(deals=(), total=total, capped=False)
    assert found.total_is_minimum is is_minimum


def _sized_deal(items: str) -> Deal:
    return Deal.from_product(
        Product.model_validate_json(
            f'{{"productId": "1", "description": "Milk", "items": {items}}}'
        )
    )


@pytest.mark.parametrize(
    ("items", "size", "per_unit"),
    [
        # Sale price per ounce: 4.49 / 128 fl oz.
        (
            '[{"size": "1 gal", "price": {"regular": 4.99, "promo": 4.49}}]',
            "1 gal",
            Decimal("4.49") / 128,
        ),
        # Not on sale: regular price per ounce.
        (
            '[{"size": "1/2 gal", "price": {"regular": 3.19, "promo": 0}}]',
            "1/2 gal",
            Decimal("3.19") / 64,
        ),
        # Size Kroger sent but parse_size can't read: no per-ounce price.
        ('[{"size": "1 each", "price": {"regular": 3.19}}]', "1 each", None),
        # A count: price per item, 3.19 / 12 eggs.
        (
            '[{"size": "12 ct", "price": {"regular": 3.19}}]',
            "12 ct",
            Decimal("3.19") / 12,
        ),
        # No size at all.
        ('[{"price": {"regular": 3.19}}]', None, None),
        # No price: size kept, no per-ounce price.
        ('[{"size": "1 gal"}]', "1 gal", None),
        # The size comes from the priced item, not the first item.
        (
            '[{"size": "1 pt"}, {"size": "1 qt", "price": {"regular": 2.00}}]',
            "1 qt",
            Decimal("2.00") / 32,
        ),
    ],
)
def test_deal_size_and_per_ounce_price(
    items: str, size: str | None, per_unit: Decimal | None
) -> None:
    deal = _sized_deal(items)

    assert deal.size == size
    assert deal.per_unit == per_unit
    assert deal.per_unit is None or isinstance(deal.per_unit, Decimal)


def test_item_size_is_optional() -> None:
    product = Product.model_validate_json(
        b'{"productId": "1", "description": "Milk", "items": [{}]}'
    )

    assert product.items[0].size is None


@pytest.mark.parametrize(
    ("items", "cents"),
    [
        # 2.99 / 8.9 oz = 33.5955...¢: rounds to 33.60, as Q2's pick.
        ('[{"size": "8.9 oz", "price": {"regular": 4.49, "promo": 2.99}}]', "33.60"),
        # 0.09 / 8 oz = 1.125¢ exactly: half-up gives 1.13 (half-even would 1.12).
        ('[{"size": "8 oz", "price": {"regular": 0.09}}]', "1.13"),
        # No size: no per-ounce price, so no cents either.
        ('[{"price": {"regular": 3.19}}]', None),
    ],
)
def test_deal_cents_per_unit_rounds_half_up(items: str, cents: str | None) -> None:
    deal = _sized_deal(items)

    assert deal.cents_per_unit == (None if cents is None else Decimal(cents))
