"""Pydantic models for the parts of the Kroger API responses the client uses."""

from decimal import Decimal

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class KrogerModel(BaseModel):
    """Base for API data models: maps Kroger's camelCase keys to snake_case."""

    model_config = ConfigDict(alias_generator=to_camel, frozen=True)


class Token(BaseModel):
    """OAuth2 token response. Its keys are already snake_case."""

    model_config = ConfigDict(frozen=True)

    access_token: str


class Location(KrogerModel):
    location_id: str
    name: str


class Price(KrogerModel):
    regular: Decimal
    promo: Decimal = Decimal(0)  # Kroger sends 0 when there is no promotion


class Item(KrogerModel):
    price: Price | None = None  # absent when not sold at the searched store


class Product(KrogerModel):
    description: str
    items: list[Item] = []

    @property
    def price(self) -> Price | None:
        """The first item price Kroger returned for the searched store, if any."""
        return next((i.price for i in self.items if i.price is not None), None)


class LocationsResponse(KrogerModel):
    data: list[Location]


class ProductsResponse(KrogerModel):
    data: list[Product]
