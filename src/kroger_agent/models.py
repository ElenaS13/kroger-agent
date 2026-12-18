"""Pydantic models for the parts of the Kroger API responses the client uses."""

from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic.alias_generators import to_camel

from kroger_agent.units import Quantity, parse_size


class KrogerModel(BaseModel):
    """Base for API data models: maps Kroger's camelCase keys to snake_case."""

    model_config = ConfigDict(alias_generator=to_camel, frozen=True)


class Token(BaseModel):
    """OAuth2 token response. Its keys are already snake_case.

    The token is a SecretStr so it is masked in repr, logs and tracebacks, and
    hide_input_in_errors keeps a malformed reply out of ValidationError messages.
    """

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    access_token: SecretStr
    expires_in: int = Field(gt=0)  # seconds the token stays valid


class Location(KrogerModel):
    location_id: str
    name: str


class Price(KrogerModel):
    regular: Decimal = Field(gt=0)
    promo: Decimal | None = Field(default=None, ge=0)  # None when no promotion

    @field_validator("promo")
    @classmethod
    def _zero_promo_is_none(cls, value: Decimal | None) -> Decimal | None:
        """Kroger sends promo 0 for "no promotion"; store that as None."""
        return None if value == 0 else value


class Item(KrogerModel):
    price: Price | None = None  # absent when not sold at the searched store
    size: str | None = None  # e.g. "1/2 gal"; absent for some items


class Product(KrogerModel):
    product_id: str  # always sent by Kroger; required because search_all dedups on it
    description: str
    items: tuple[Item, ...] = ()

    @property
    def priced_item(self) -> Item | None:
        """The first item with a price at the searched store, if any."""
        return next((i for i in self.items if i.price is not None), None)

    @property
    def price(self) -> Price | None:
        """The first item price Kroger returned for the searched store, if any."""
        item = self.priced_item
        return item.price if item else None


# Kroger's pagination.total stops here: a live "coffee" search reported exactly
# 1000. A total at this value means "this many or more".
KROGER_MAX_TOTAL = 1000


class Pagination(KrogerModel):
    # Kroger also sends start and limit; only total is used, so only it is modeled.
    total: int = Field(ge=0)  # matches Kroger reports, up to KROGER_MAX_TOTAL


class Meta(KrogerModel):
    pagination: Pagination | None = None  # absent in Kroger's doc examples


class LocationsResponse(KrogerModel):
    data: list[Location]


class ProductsResponse(KrogerModel):
    data: list[Product]
    meta: Meta | None = None  # absent in Kroger's doc examples


class Deal(BaseModel):
    """A product's prices at one store, with the discount worked out.

    Built by search_all, not parsed from the API, so it has no camelCase aliases.
    """

    model_config = ConfigDict(frozen=True)

    product_id: str
    description: str
    regular: Decimal | None  # None when the product has no price at the store
    promo: Decimal | None  # None when not on sale (no promo, or promo >= regular)
    pct_off: Decimal | None  # None when not on sale; percent, to 0.1
    # Kroger's size text of the priced item (else the first item); None when
    # Kroger sent none.
    size: str | None = None
    # The size in ounces; None when there is no size or parse_size can't read it.
    quantity: Quantity | None = None

    @classmethod
    def from_product(cls, product: Product) -> "Deal":
        item = product.priced_item or next(iter(product.items), None)
        size = item.size if item else None
        price = product.price
        regular = price.regular if price else None
        promo = price.promo if price else None
        if regular is None or promo is None or promo >= regular:
            promo = None
            pct_off = None
        else:
            pct_off = ((regular - promo) / regular * 100).quantize(
                Decimal("0.1"), rounding=ROUND_HALF_UP
            )
        return cls(
            product_id=product.product_id,
            description=product.description,
            regular=regular,
            promo=promo,
            pct_off=pct_off,
            size=size,
            quantity=parse_size(size) if size else None,
        )

    @property
    def on_sale(self) -> bool:
        return self.pct_off is not None

    @property
    def price_now(self) -> Decimal | None:
        """The sale price when on sale, else the regular price; None if unpriced."""
        return self.promo if self.promo is not None else self.regular

    @property
    def per_unit(self) -> Decimal | None:
        """Dollars per ounce of `quantity.unit` at price_now; None without both."""
        if self.price_now is None or self.quantity is None:
            return None
        return self.price_now / self.quantity.amount

    @property
    def cents_per_unit(self) -> Decimal | None:
        """per_unit in cents, rounded half-up to 0.01; None without per_unit.

        The one rounding of the unit price, shared by what Claude is shown and
        the structured pick, so the two always agree.
        """
        per_unit = self.per_unit
        if per_unit is None:
            return None
        return (per_unit * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


class DealSearch(BaseModel):
    """What search_all found: the deals, best first, and how complete they are."""

    model_config = ConfigDict(frozen=True)

    deals: tuple[Deal, ...]
    # Kroger's meta.pagination.total from the last page read; None when Kroger
    # sent no pagination. Kroger's own count, up to KROGER_MAX_TOTAL.
    total: int | None = Field(ge=0)
    capped: bool  # True when MAX_PAGES stopped the search with more matches left

    @property
    def total_is_minimum(self) -> bool:
        """Whether Kroger's count hit its limit, so the real count may be higher."""
        return self.total is not None and self.total >= KROGER_MAX_TOTAL
