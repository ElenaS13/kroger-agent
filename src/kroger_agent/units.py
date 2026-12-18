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
# A pack: "6 ct / 8 fl oz" is six 8 fl oz items.
PACK = re.compile(r"(\d+) ?(ct|count|pk|pack|box)s?\.? ?/ ?(.+)")
# A count of items: "12 ct", "18 ct.", "6 count".
COUNT = re.compile(r"(\d+) ?(?:ct|count)\.?")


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

    In "N ct / X", a volume is each item's ("6 ct / 8 fl oz" is 48 fl oz of
    drinks), but a weight can be the total ("12 ct / 24 oz" is a dozen eggs
    weighing 24 oz), so a weight after a count gives the count: N items. That
    is right either way, since a price per item doesn't need the weight.
    """
    s = " ".join(text.lower().split())
    if (m := COUNT.fullmatch(s)) and int(m[1]):
        return Quantity(amount=Decimal(m[1]), unit=Unit.COUNT)
    count = Decimal(1)
    items: Decimal | None = None  # N of "N ct / X"; None for other packs
    if pack := PACK.fullmatch(s):
        count, s = Decimal(pack[1]), pack[3]
        items = count if pack[2] in ("ct", "count") else None
    m = SIMPLE.fullmatch(s)
    if m is None:
        return None
    amount = _number(m[1])
    unit = UNITS.get(_unit_key(m[2]))
    if amount is None or unit is None or amount == 0 or count == 0:
        return None
    kind, ounces = unit
    if items is not None and kind is Unit.OZ:
        return Quantity(amount=items, unit=Unit.COUNT)
    return Quantity(amount=count * amount * ounces, unit=kind)
