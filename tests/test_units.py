from decimal import Decimal

import pytest

from kroger_agent.units import Quantity, Unit, parse_size


# Every format below was seen in Kroger replies (evals/fixtures/*.json).
@pytest.mark.parametrize(
    ("size", "amount", "unit"),
    [
        ("1 gal", "128", Unit.FL_OZ),
        ("1 gallon", "128", Unit.FL_OZ),
        ("1/2 gal", "64", Unit.FL_OZ),
        ("1/2 gallon", "64", Unit.FL_OZ),
        ("0.5 gal", "64", Unit.FL_OZ),
        ("0.5 gallon", "64", Unit.FL_OZ),
        ("1 qt", "32", Unit.FL_OZ),
        ("1 quart", "32", Unit.FL_OZ),
        ("1 pt", "16", Unit.FL_OZ),
        ("59 fl oz", "59", Unit.FL_OZ),
        ("6 ct / 8 fl oz", "48", Unit.FL_OZ),
        ("12 ct / 8 fl oz", "96", Unit.FL_OZ),
        ("28.2 oz", "28.2", Unit.OZ),
        ("64 oz", "64", Unit.OZ),  # bare oz is weight, never assumed fluid
        ("3.52 lb's", "56.32", Unit.OZ),
        ("1 box / 5.3 oz", "5.3", Unit.OZ),
        ("  1  GAL ", "128", Unit.FL_OZ),
    ],
)
def test_parse_size_in_ounces(size: str, amount: str, unit: Unit) -> None:
    assert parse_size(size) == Quantity(amount=Decimal(amount), unit=unit)


@pytest.mark.parametrize(
    "size", ["12 ct", "1 each", "500 ml", "1 l", "gal", "0 gal", "1/0 gal", "large"]
)
def test_parse_size_returns_none_rather_than_guessing(size: str) -> None:
    assert parse_size(size) is None
