"""Tests for the Pydantic models, parsed from small fake JSON payloads."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from kroger_agent.models import Price, Product, Token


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
        b'{"description": "Milk", "items": [{"price": {"regular": 4.99}}]}'
    )

    assert isinstance(product.items, tuple)
    with pytest.raises(ValidationError):
        product.items = ()


def test_product_items_default_to_empty_tuple() -> None:
    product = Product.model_validate_json(b'{"description": "Milk"}')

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
