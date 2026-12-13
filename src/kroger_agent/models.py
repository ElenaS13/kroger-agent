"""Pydantic models for the parts of the Kroger API responses the client uses."""

from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic.alias_generators import to_camel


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


class Product(KrogerModel):
    description: str
    items: tuple[Item, ...] = ()

    @property
    def price(self) -> Price | None:
        """The first item price Kroger returned for the searched store, if any."""
        return next((i.price for i in self.items if i.price is not None), None)


class LocationsResponse(KrogerModel):
    data: list[Location]


class ProductsResponse(KrogerModel):
    data: list[Product]
