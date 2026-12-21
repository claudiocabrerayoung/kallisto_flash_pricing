"""Domain entities and value objects for flash-sale customer orders and competitor price scrapes.

Adheres strictly to Alistair Cockburn's Hexagonal Architecture and
Alexis King's 'Parse, Don't Validate' pattern:
- Rejects Python bool as int/float.
- Enforces math.isfinite() across all float fields (no NaN/Inf bypass).
- Validates discrete markdown tier membership directly in __post_init__.
- Validates non-blank ASCII identifiers and 5-digit ASCII postal prefixes.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
import math
import re
from enum import Enum

from kallisto_flash_pricing._kernels.infrastructure.parsing import ParseError as ParseError
from kallisto_flash_pricing.core.domain.constants import DISCRETE_MARKDOWN_TIERS

ASCII_ID_REGEX = re.compile(r"^[a-zA-Z0-9_\-\.]{1,128}$", re.ASCII)
ASCII_POSTAL_REGEX = re.compile(r"^[0-9]{5}$", re.ASCII)

__all__ = [
    "ASCII_ID_REGEX",
    "ASCII_POSTAL_REGEX",
    "CompetitorPriceScrape",
    "FlashSaleOrder",
    "MarkdownTier",
    "ParseError",
]


def _require_non_bool_int(value: int, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParseError(
            f"{field} must be a non-bool integer, got {value!r}",
            field=field,
            raw_value=value,
        )


def _require_finite_float(value: float, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ParseError(
            f"{field} must be a finite real number, got {value!r}",
            field=field,
            raw_value=value,
        )


def _require_ascii_id(value: str, field: str) -> None:
    if not isinstance(value, str) or not value or not ASCII_ID_REGEX.match(value):
        raise ParseError(
            f"{field} must be a non-empty ASCII identifier (1-128 chars), got {value!r}",
            field=field,
            raw_value=value,
        )


class MarkdownTier(float, Enum):
    """Discrete permitted promotional markdown tiers for a flash campaign."""

    TIER_0 = 0.00  # Regular price (0% discount)
    TIER_1 = 0.10  # 10% discount
    TIER_2 = 0.20  # 20% discount
    TIER_3 = 0.30  # 30% discount
    TIER_4 = 0.40  # 40% discount (maximum permitted flash discount)

    @classmethod
    def from_float(cls, value: float) -> MarkdownTier:
        """Parse finite float into a valid MarkdownTier or raise ParseError."""
        _require_finite_float(value, "applied_markdown")
        for tier in cls:
            if abs(tier.value - float(value)) < 1e-6:
                return tier
        raise ParseError(
            f"Invalid markdown depth {value}. Permitted tiers are {list(DISCRETE_MARKDOWN_TIERS)}.",
            field="applied_markdown",
            raw_value=value,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class FlashSaleOrder:
    """Immutable, validated domain representation of an incoming flash-sale customer order.

    Created exclusively through Alexis King perimeter gate parsing or verified domain construction.
    """

    order_id: str
    customer_id: str
    campaign_id: str
    macro_hour: int
    micro_step: int
    sku_id: str
    category_id: str
    zone_id: int
    quantity: int
    listed_base_price: float
    applied_markdown: float
    effective_unit_price: float
    customer_lat: float
    customer_lng: float
    postal_prefix: str
    accepts_pool_fallback_hint: bool

    def __post_init__(self) -> None:
        """Enforce total domain invariants upon immutable instantiation."""
        _require_ascii_id(self.order_id, "order_id")
        _require_ascii_id(self.customer_id, "customer_id")
        _require_ascii_id(self.campaign_id, "campaign_id")
        _require_ascii_id(self.sku_id, "sku_id")
        _require_ascii_id(self.category_id, "category_id")

        if not isinstance(self.postal_prefix, str) or not ASCII_POSTAL_REGEX.match(
            self.postal_prefix
        ):
            raise ParseError(
                f"postal_prefix must be exactly 5 ASCII digits, got {self.postal_prefix!r}",
                field="postal_prefix",
                raw_value=self.postal_prefix,
            )

        _require_non_bool_int(self.macro_hour, "macro_hour")
        _require_non_bool_int(self.micro_step, "micro_step")
        _require_non_bool_int(self.zone_id, "zone_id")
        _require_non_bool_int(self.quantity, "quantity")

        if not isinstance(self.accepts_pool_fallback_hint, bool):
            raise ParseError(
                "accepts_pool_fallback_hint must be a bool",
                field="accepts_pool_fallback_hint",
                raw_value=self.accepts_pool_fallback_hint,
            )

        if not (0 <= self.macro_hour <= 23):
            raise ParseError(
                f"macro_hour must be in [0, 23], got {self.macro_hour}",
                field="macro_hour",
                raw_value=self.macro_hour,
            )
        if self.micro_step < 1:
            raise ParseError(
                f"micro_step must be >= 1, got {self.micro_step}",
                field="micro_step",
                raw_value=self.micro_step,
            )
        if not (1 <= self.quantity <= 10):
            raise ParseError(
                f"quantity must be in [1, 10], got {self.quantity}",
                field="quantity",
                raw_value=self.quantity,
            )
        if not (1 <= self.zone_id <= 5):
            raise ParseError(
                f"zone_id must be in [1, 5], got {self.zone_id}",
                field="zone_id",
                raw_value=self.zone_id,
            )

        _require_finite_float(self.listed_base_price, "listed_base_price")
        _require_finite_float(self.applied_markdown, "applied_markdown")
        _require_finite_float(self.effective_unit_price, "effective_unit_price")
        _require_finite_float(self.customer_lat, "customer_lat")
        _require_finite_float(self.customer_lng, "customer_lng")

        if self.listed_base_price <= 0.0:
            raise ParseError(
                f"listed_base_price must be > 0.0, got {self.listed_base_price}",
                field="listed_base_price",
                raw_value=self.listed_base_price,
            )
        if self.effective_unit_price <= 0.0:
            raise ParseError(
                f"effective_unit_price must be > 0.0, got {self.effective_unit_price}",
                field="effective_unit_price",
                raw_value=self.effective_unit_price,
            )

        tier = MarkdownTier.from_float(self.applied_markdown)
        expected_effective = round(self.listed_base_price * (1.0 - tier.value), 2)
        if abs(self.effective_unit_price - expected_effective) > 0.02:
            raise ParseError(
                f"effective_unit_price {self.effective_unit_price} does not match "
                f"base {self.listed_base_price} with markdown {self.applied_markdown}",
                field="effective_unit_price",
                raw_value=self.effective_unit_price,
            )

        if not (15.0 <= self.customer_lat <= 55.0 and 70.0 <= self.customer_lng <= 140.0):
            raise ParseError(
                f"Customer coordinates ({self.customer_lat}, {self.customer_lng}) "
                "outside operational boundary",
                field="customer_coordinates",
                raw_value=(self.customer_lat, self.customer_lng),
            )


@dataclasses.dataclass(frozen=True, slots=True)
class CompetitorPriceScrape:
    """Immutable domain representation of an external competitor price scrape shock."""

    scrape_id: str
    sku_id: str
    competitor_id: str
    macro_hour: int
    competitor_price: float
    confidence_score: float

    def __post_init__(self) -> None:
        """Enforce total domain invariants upon immutable instantiation."""
        _require_ascii_id(self.scrape_id, "scrape_id")
        _require_ascii_id(self.sku_id, "sku_id")
        _require_ascii_id(self.competitor_id, "competitor_id")

        _require_non_bool_int(self.macro_hour, "macro_hour")
        if not (0 <= self.macro_hour <= 23):
            raise ParseError(
                f"macro_hour must be in [0, 23], got {self.macro_hour}",
                field="macro_hour",
                raw_value=self.macro_hour,
            )

        _require_finite_float(self.competitor_price, "competitor_price")
        _require_finite_float(self.confidence_score, "confidence_score")

        if self.competitor_price <= 0.0:
            raise ParseError(
                f"competitor_price must be > 0.0, got {self.competitor_price}",
                field="competitor_price",
                raw_value=self.competitor_price,
            )
        if not (0.0 < self.confidence_score <= 1.0):
            raise ParseError(
                f"confidence_score must be in (0.0, 1.0], got {self.confidence_score}",
                field="confidence_score",
                raw_value=self.confidence_score,
            )
