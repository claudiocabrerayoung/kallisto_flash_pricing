"""Alexis King 'Parse, Don't Validate' concrete perimeter parser adapters.

Defends the system perimeter against malicious, corrupt, or out-of-bounds payloads,
transforming untrusted raw dictionaries into immutable domain entities.
Enforces:
- Rejects Python bool as int or float.
- Rejects non-integer floats for integer fields.
- Rejects NaN/Inf on all numeric fields.
- Enforces strict ASCII ID sanitization (SQLi, null-byte, CRLF, ANSI, formula prefixes)
  across ALL string identifiers (order_id, customer_id, campaign_id, sku_id, category_id,
  scrape_id, competitor_id).
- Enforces ASCII 5-digit postal codes and macro_hour in [0, 23] on competitor scrapes.
"""

from __future__ import annotations

import math
from typing import Any

from kallisto_flash_pricing.core.domain.order import (
    ASCII_ID_REGEX,
    ASCII_POSTAL_REGEX,
    CompetitorPriceScrape,
    FlashSaleOrder,
    MarkdownTier,
    ParseError,
)
from kallisto_flash_pricing.core.ports.order_parser_port import (
    CompetitorPriceParserPort,
    FlashOrderParserPort,
)

# Backward-compatible aliases
SKU_REGEX = ASCII_ID_REGEX
POSTAL_REGEX = ASCII_POSTAL_REGEX

_FORBIDDEN_TOKENS = ("\x00", "\r", "\n", "\x1b", ";", "'", '"', "--", "/*", "*/")
_FORMULA_PREFIXES = ("=", "+", "@")


def math_is_invalid(val: float) -> bool:
    """Check if a float is NaN or infinite."""
    return math.isnan(val) or math.isinf(val)


def _sanitize_identifier(raw_val: Any, field: str) -> str:
    if not isinstance(raw_val, str):
        raise ParseError(
            f"{field} must be a string, got {type(raw_val).__name__}",
            field=field,
            raw_value=raw_val,
        )
    cleaned = raw_val.strip()
    if not cleaned:
        raise ParseError(f"{field} cannot be empty", field=field, raw_value=raw_val)
    if cleaned.startswith(_FORMULA_PREFIXES):
        raise ParseError(
            f"{field} contains forbidden formula injection prefix",
            field=field,
            raw_value=raw_val,
        )
    if any(tok in cleaned for tok in _FORBIDDEN_TOKENS):
        raise ParseError(
            f"{field} contains illegal characters or injection tokens",
            field=field,
            raw_value=raw_val,
        )
    if not ASCII_ID_REGEX.match(cleaned):
        raise ParseError(
            f"{field} '{cleaned}' contains illegal characters or injection tokens",
            field=field,
            raw_value=cleaned,
        )
    return cleaned


def _parse_strict_int(raw_val: Any, field: str) -> int:
    if isinstance(raw_val, bool):
        raise ParseError(
            f"{field} cannot be a boolean value",
            field=field,
            raw_value=raw_val,
        )
    if isinstance(raw_val, int):
        return raw_val
    if isinstance(raw_val, float):
        if math_is_invalid(raw_val) or not raw_val.is_integer():
            raise ParseError(
                f"{field} must be an exact integer, got {raw_val!r}",
                field=field,
                raw_value=raw_val,
            )
        return int(raw_val)
    if isinstance(raw_val, str):
        s = raw_val.strip()
        if not s or (s.startswith("-") and not s[1:].isascii()) or not s.isascii():
            raise ParseError(f"{field} must be an ASCII integer string", field=field, raw_value=s)
        try:
            return int(s, 10)
        except ValueError as exc:
            raise ParseError(
                f"Invalid integer field format for {field}: {exc}", field=field
            ) from exc
    raise ParseError(
        f"{field} must be an integer, got {type(raw_val).__name__}",
        field=field,
        raw_value=raw_val,
    )


def _parse_strict_float(raw_val: Any, field: str) -> float:
    if isinstance(raw_val, bool):
        raise ParseError(
            f"{field} cannot be a boolean value",
            field=field,
            raw_value=raw_val,
        )
    if isinstance(raw_val, (int, float)):
        result = float(raw_val)
    elif isinstance(raw_val, str):
        try:
            result = float(raw_val.strip())
        except ValueError as exc:
            raise ParseError(f"Invalid float field format for {field}: {exc}", field=field) from exc
    else:
        raise ParseError(
            f"{field} must be a real number, got {type(raw_val).__name__}",
            field=field,
            raw_value=raw_val,
        )
    if math_is_invalid(result):
        raise ParseError(f"{field} must be a finite real number", field=field, raw_value=raw_val)
    return result


def _parse_strict_bool(raw_val: Any, field: str) -> bool:
    if isinstance(raw_val, bool):
        return raw_val
    raise ParseError(
        f"{field} must be a boolean, got {raw_val!r}",
        field=field,
        raw_value=raw_val,
    )


class FlashSaleOrderParser(FlashOrderParserPort):
    """Concrete parser implementing total perimeter defense for customer flash orders."""

    def parse(self, raw_payload: dict[str, Any]) -> FlashSaleOrder:
        """Parse raw untrusted dict into an immutable FlashSaleOrder.

        Raises ParseError if any constraint is violated.
        """
        if not isinstance(raw_payload, dict):
            raise ParseError("Payload must be a dictionary", raw_value=type(raw_payload).__name__)

        required_keys = (
            "order_id",
            "customer_id",
            "campaign_id",
            "macro_hour",
            "micro_step",
            "sku_id",
            "category_id",
            "zone_id",
            "quantity",
            "listed_base_price",
            "applied_markdown",
            "customer_lat",
            "customer_lng",
            "postal_prefix",
        )

        for key in required_keys:
            if key not in raw_payload:
                raise ParseError(f"Missing required order field: '{key}'", field=key)
            if raw_payload[key] is None:
                raise ParseError(f"Field '{key}' cannot be null", field=key)

        # 1. Sanitize and validate ALL string identifiers & postal prefix
        order_id = _sanitize_identifier(raw_payload["order_id"], "order_id")
        customer_id = _sanitize_identifier(raw_payload["customer_id"], "customer_id")
        campaign_id = _sanitize_identifier(raw_payload["campaign_id"], "campaign_id")
        sku_id = _sanitize_identifier(raw_payload["sku_id"], "sku_id")
        category_id = _sanitize_identifier(raw_payload["category_id"], "category_id")

        raw_postal = raw_payload["postal_prefix"]
        if not isinstance(raw_postal, str):
            raise ParseError(
                "postal_prefix must be a 5-digit ASCII string",
                field="postal_prefix",
                raw_value=raw_postal,
            )
        postal_prefix = raw_postal.strip()
        if not ASCII_POSTAL_REGEX.match(postal_prefix):
            raise ParseError(
                f"postal_prefix must be exactly 5 numeric digits, got '{postal_prefix}'",
                field="postal_prefix",
                raw_value=postal_prefix,
            )

        # 2. Parse and validate integers strictly (rejects bool & fractional floats)
        macro_hour = _parse_strict_int(raw_payload["macro_hour"], "macro_hour")
        micro_step = _parse_strict_int(raw_payload["micro_step"], "micro_step")
        zone_id = _parse_strict_int(raw_payload["zone_id"], "zone_id")
        quantity = _parse_strict_int(raw_payload["quantity"], "quantity")

        # 3. Parse and validate floats strictly (rejects bool, NaN, Inf)
        listed_base_price = _parse_strict_float(
            raw_payload["listed_base_price"], "listed_base_price"
        )
        applied_markdown_raw = _parse_strict_float(
            raw_payload["applied_markdown"], "applied_markdown"
        )
        customer_lat = _parse_strict_float(raw_payload["customer_lat"], "customer_lat")
        customer_lng = _parse_strict_float(raw_payload["customer_lng"], "customer_lng")

        tier = MarkdownTier.from_float(applied_markdown_raw)
        applied_markdown = tier.value
        effective_unit_price = round(listed_base_price * (1.0 - applied_markdown), 2)

        # Optional caller-supplied effective price tamper guard
        if (
            "effective_unit_price" in raw_payload
            and raw_payload["effective_unit_price"] is not None
        ):
            supplied_eff = _parse_strict_float(
                raw_payload["effective_unit_price"], "effective_unit_price"
            )
            if abs(supplied_eff - effective_unit_price) > 0.02:
                raise ParseError(
                    f"effective_unit_price tamper detected: supplied {supplied_eff} "
                    f"!= computed {effective_unit_price}",
                    field="effective_unit_price",
                    raw_value=supplied_eff,
                )

        # 4. Geodesic bounding box validation for China territory [15.0, 55.0] x [70.0, 140.0]
        if not (15.0 <= customer_lat <= 55.0 and 70.0 <= customer_lng <= 140.0):
            raise ParseError(
                f"Customer coordinates ({customer_lat}, {customer_lng}) "
                "outside operational boundary",
                field="customer_coordinates",
            )

        accepts_pool_fallback_hint = _parse_strict_bool(
            raw_payload.get("accepts_pool_fallback_hint", True),
            "accepts_pool_fallback_hint",
        )

        return FlashSaleOrder(
            order_id=order_id,
            customer_id=customer_id,
            campaign_id=campaign_id,
            macro_hour=macro_hour,
            micro_step=micro_step,
            sku_id=sku_id,
            category_id=category_id,
            zone_id=zone_id,
            quantity=quantity,
            listed_base_price=listed_base_price,
            applied_markdown=applied_markdown,
            effective_unit_price=effective_unit_price,
            customer_lat=customer_lat,
            customer_lng=customer_lng,
            postal_prefix=postal_prefix,
            accepts_pool_fallback_hint=accepts_pool_fallback_hint,
        )


class CompetitorPriceScrapeParser(CompetitorPriceParserPort):
    """Concrete parser implementing perimeter defense for competitor scrape events."""

    def parse(self, raw_payload: dict[str, Any]) -> CompetitorPriceScrape:
        """Parse raw competitor scrape JSON into an immutable CompetitorPriceScrape."""
        if not isinstance(raw_payload, dict):
            raise ParseError("Payload must be a dictionary", raw_value=type(raw_payload).__name__)

        required_keys = ("scrape_id", "sku_id", "competitor_id", "macro_hour", "competitor_price")
        for key in required_keys:
            if key not in raw_payload or raw_payload[key] is None:
                raise ParseError(f"Missing required scrape field: '{key}'", field=key)

        scrape_id = _sanitize_identifier(raw_payload["scrape_id"], "scrape_id")
        sku_id = _sanitize_identifier(raw_payload["sku_id"], "sku_id")
        competitor_id = _sanitize_identifier(raw_payload["competitor_id"], "competitor_id")

        macro_hour = _parse_strict_int(raw_payload["macro_hour"], "macro_hour")
        if not (0 <= macro_hour <= 23):
            raise ParseError(
                f"macro_hour must be in [0, 23], got {macro_hour}",
                field="macro_hour",
                raw_value=macro_hour,
            )

        competitor_price = _parse_strict_float(raw_payload["competitor_price"], "competitor_price")
        confidence_score = _parse_strict_float(
            raw_payload.get("confidence_score", 1.0), "confidence_score"
        )

        if competitor_price <= 0.0:
            raise ParseError(
                f"competitor_price must be > 0.0 and finite, got {competitor_price}",
                field="competitor_price",
                raw_value=competitor_price,
            )
        if not (0.0 < confidence_score <= 1.0):
            raise ParseError(
                f"confidence_score must be in (0.0, 1.0], got {confidence_score}",
                field="confidence_score",
                raw_value=confidence_score,
            )

        return CompetitorPriceScrape(
            scrape_id=scrape_id,
            sku_id=sku_id,
            competitor_id=competitor_id,
            macro_hour=macro_hour,
            competitor_price=competitor_price,
            confidence_score=confidence_score,
        )
