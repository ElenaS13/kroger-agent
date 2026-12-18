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
        ("12 bottles / 8 fl oz", "96", Unit.FL_OZ),  # volume: each item's
        # Butter (evals/fixtures/butter.json): a weight after items is the total.
        ("4 sticks / 16 oz", "16", Unit.OZ),
        ("8 sticks / 16 oz", "16", Unit.OZ),
        ("4 ct / 16 oz", "16", Unit.OZ),
        ("4 sticks / 16 oz / 2 pk", "32", Unit.OZ),
        ("1 lbs", "16", Unit.OZ),
        # 12 eggs weighing 24 oz in all, not twelve 24 oz items (288 oz).
        ("12 ct / 24 oz", "24", Unit.OZ),
        ("  1  GAL ", "128", Unit.FL_OZ),
    ],
)
def test_parse_size_in_ounces(size: str, amount: str, unit: Unit) -> None:
    assert parse_size(size) == Quantity(amount=Decimal(amount), unit=unit)


# Egg sizes from evals/fixtures/eggs.json: a count of items, priced per item.
@pytest.mark.parametrize(
    ("size", "count"),
    [
        ("12 ct", 12),
        ("18 ct", 18),
        ("30 ct", 30),
        ("60 ct", 60),
        ("2 ct", 2),
        ("18 ct.", 18),
        ("6 count", 6),
    ],
)
def test_parse_size_counts_items(size: str, count: int) -> None:
    assert parse_size(size) == Quantity(amount=Decimal(count), unit=Unit.COUNT)


def test_count_pack_of_volumes_is_still_each_items_volume() -> None:
    # Milk boxes in evals/fixtures/2-milk.json: six 8 fl oz cartons.
    assert parse_size("6 ct / 8 fl oz") == Quantity(amount=Decimal(48), unit=Unit.FL_OZ)


@pytest.mark.parametrize(
    "size",
    [
        "0 ct",
        "ct",
        "4 sticks / 0 oz",
        "1 / 2 / 3",
        "1 each",
        "500 ml",
        "1 l",
        "gal",
        "0 gal",
        "1/0 gal",
        "large",
    ],
)
def test_parse_size_returns_none_rather_than_guessing(size: str) -> None:
    assert parse_size(size) is None
