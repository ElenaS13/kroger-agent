"""Product sizes from Kroger's `size` text, for unit prices.

A size is an amount in ounces (fl oz or oz) or a count of items ("12 ct").
"""

import re
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Unit(StrEnum):
    FL_OZ = "fl oz"  # volume
    # Weight. Kroger writes some liquids as plain "oz" too, so OZ is never
    # compared with FL_OZ: a bare "oz" is not assumed to be fluid.
    OZ = "oz"
    COUNT = "ct"  # items, e.g. eggs; never compared with an ounce unit


# Ounces in one of each unit Kroger writes, keyed by the normalized unit word.
UNITS: dict[str, tuple[Unit, Decimal]] = {
    "gal": (Unit.FL_OZ, Decimal(128)),
    "gallon": (Unit.FL_OZ, Decimal(128)),
    "qt": (Unit.FL_OZ, Decimal(32)),
    "quart": (Unit.FL_OZ, Decimal(32)),
    "pt": (Unit.FL_OZ, Decimal(16)),
    "pint": (Unit.FL_OZ, Decimal(16)),
    "fl oz": (Unit.FL_OZ, Decimal(1)),
    "oz": (Unit.OZ, Decimal(1)),
    "lb": (Unit.OZ, Decimal(16)),
}

AMOUNT = r"(\d+/\d+|\d+(?:\.\d+)?)"
SIMPLE = re.compile(rf"{AMOUNT} ?([a-z][a-z.' ]*)")
# Parts of a size are split at " / " after a word, never inside "1/2 gal".
PART_SPLIT = re.compile(r"(?<=[a-z.]) ?/ ?")
# How many items: "12 ct", "18 ct.", "6 count", "4 sticks", "12 bottles", "1 box".
ITEMS = re.compile(
    r"(\d+) ?(?:ct|count|sticks?|bottles?|cans?|pk|packs?|box(?:es)?)\.?"
)
# A trailing multiplier: the "2 pk" of "4 sticks / 16 oz / 2 pk".
MULTIPLIER = re.compile(r"(\d+) ?(?:pk|packs?)\.?")


class Quantity(BaseModel):
    model_config = ConfigDict(frozen=True)

    amount: Decimal = Field(gt=0)  # in `unit`
    unit: Unit


def _number(text: str) -> Decimal | None:
    """ "1/2" or "0.5" as a Decimal; None for a zero denominator."""
    if "/" in text:
        top, bottom = text.split("/")
        return Decimal(top) / Decimal(bottom) if int(bottom) else None
    return Decimal(text)


def _unit_key(word: str) -> str:
    key = " ".join(re.sub(r"[.']", "", word).split())
    if key not in UNITS and key.endswith("s") and key[:-1] in UNITS:
        key = key[:-1]  # "gallons", "lbs", "lb's"
    return key


def parse_size(text: str) -> Quantity | None:
    """The size in ounces or items, or None when the text isn't one this understands.

    None, never a guess: an unknown unit ("ml", "each") or shape gives no unit
    price rather than a wrong one.

    A size is "[N items /] AMOUNT UNIT [/ M pk]", or just "N items":
    - A volume after items is each item's: "6 ct / 8 fl oz" is six 8 fl oz
      cartons, 48 fl oz.
    - A weight after items is the total: "4 sticks / 16 oz" is a pound of
      butter, and "12 ct / 24 oz" a dozen eggs weighing 24 oz.
    - A trailing "M pk" multiplies it all: "4 sticks / 16 oz / 2 pk" is 32 oz.
    - Items alone ("12 ct") are a count, priced per item.
    """
    parts = PART_SPLIT.split(" ".join(text.lower().split()))
    multiplier = Decimal(1)
    if len(parts) > 1 and (m := MULTIPLIER.fullmatch(parts[-1])):
        multiplier, parts = Decimal(m[1]), parts[:-1]
    items: Decimal | None = None  # N of "N items / X"; None when not given
    if m := ITEMS.fullmatch(parts[0]):
        items, parts = Decimal(m[1]), parts[1:]
    if items == 0 or multiplier == 0 or len(parts) > 1:
        return None
    if not parts:  # "12 ct": a count, unless it was only a multiplier
        if items is None:
            return None
        return Quantity(amount=items * multiplier, unit=Unit.COUNT)
    m = SIMPLE.fullmatch(parts[0])
    if m is None:
        return None
    amount = _number(m[1])
    unit = UNITS.get(_unit_key(m[2]))
    if amount is None or unit is None or amount == 0:
        return None
    kind, ounces = unit
    each = items if items is not None and kind is Unit.FL_OZ else Decimal(1)
    return Quantity(amount=each * amount * ounces * multiplier, unit=kind)
