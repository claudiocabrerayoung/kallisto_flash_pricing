"""Hexagonal port interfaces for parsing incoming flash orders and competitor price scrapes.

Adheres to Alexis King's 'Parse, Don't Validate' pattern.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from kallisto_flash_pricing.core.domain.order import CompetitorPriceScrape, FlashSaleOrder


@runtime_checkable
class FlashOrderParserPort(Protocol):
    """Hexagonal Port for parsing untrusted customer flash-order payloads into domain entities."""

    def parse(self, raw_payload: dict[str, Any]) -> FlashSaleOrder:
        """Parse, sanitize, and validate raw JSON into an immutable FlashSaleOrder.

        Raises ParseError if payload is malformed or invalid.
        """
        ...


@runtime_checkable
class CompetitorPriceParserPort(Protocol):
    """Hexagonal Port for parsing untrusted external competitor price scrape events."""

    def parse(self, raw_payload: dict[str, Any]) -> CompetitorPriceScrape:
        """Parse raw competitor scrape JSON into an immutable CompetitorPriceScrape."""
        ...
