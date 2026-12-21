"""Comprehensive verification of Hexagonal Adapters and Ports for Project Kallisto.

Tests parser security (SQL injection, null-byte injection, out-of-bounds geo),
chaos fault injection in service fakes, and DuckDB analytical persistence.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from kallisto_flash_pricing.core.domain.allotment_domain import AllotmentRebalancePlan
from kallisto_flash_pricing.core.domain.order import ParseError
from kallisto_flash_pricing.core.domain.pricing_domain import MarkdownLadderCommitment
from kallisto_flash_pricing.infrastructure.adapters.duckdb_adapter import DuckDBAnalyticsAdapter
from kallisto_flash_pricing.infrastructure.adapters.order_parser import (
    CompetitorPriceScrapeParser,
    FlashSaleOrderParser,
)
from kallisto_flash_pricing.infrastructure.adapters.service_fakes import (
    FakeCarrierManifestAdapter,
    FakePaymentGatewayAdapter,
    FakeWarehousePickSlotAdapter,
)


class TestOrderParserSecurityAndValidation:
    """Security and domain validation tests for FlashSaleOrderParser."""

    @pytest.fixture
    def parser(self) -> FlashSaleOrderParser:
        return FlashSaleOrderParser()

    @pytest.fixture
    def valid_payload(self) -> dict[str, Any]:
        return {
            "order_id": "ORD-2026-0001",
            "customer_id": "CUST-9876",
            "campaign_id": "CAMP-SUMMER-FLASH",
            "macro_hour": 10,
            "micro_step": 1420,
            "sku_id": "SKU_BEAUTY_FLASH_01",
            "category_id": "CAT_COSMETICS",
            "zone_id": 2,
            "quantity": 2,
            "listed_base_price": 100.0,
            "applied_markdown": 0.2,
            "customer_lat": 31.2304,
            "customer_lng": 121.4737,
            "postal_prefix": "20000",
            "accepts_pool_fallback_hint": True,
        }

    def test_parse_valid_dict_payload(
        self, parser: FlashSaleOrderParser, valid_payload: dict[str, Any]
    ) -> None:
        """Verify successful parsing of a valid order dictionary."""
        order = parser.parse(valid_payload)
        assert order.order_id == "ORD-2026-0001"
        assert order.customer_id == "CUST-9876"
        assert order.campaign_id == "CAMP-SUMMER-FLASH"
        assert order.macro_hour == 10
        assert order.micro_step == 1420
        assert order.zone_id == 2
        assert order.quantity == 2
        assert order.applied_markdown == 0.2
        assert order.effective_unit_price == 80.0
        assert order.customer_lat == 31.2304
        assert order.customer_lng == 121.4737
        assert order.postal_prefix == "20000"
        assert order.accepts_pool_fallback_hint is True

    def test_non_dict_payload_raises_parse_error(self, parser: FlashSaleOrderParser) -> None:
        """Verify that passing non-dict raises ParseError."""
        with pytest.raises(ParseError, match="must be a dictionary"):
            parser.parse("not-a-dict")  # type: ignore[arg-type]

    def test_sql_injection_in_sku_rejected(
        self, parser: FlashSaleOrderParser, valid_payload: dict[str, Any]
    ) -> None:
        """Verify that SQL injection tautology in sku_id is rejected by regex sanitization."""
        valid_payload["sku_id"] = "SKU-01'; DROP TABLE orders; --"
        with pytest.raises(ParseError, match="illegal characters or injection tokens"):
            parser.parse(valid_payload)

    def test_null_byte_injection_rejected(
        self, parser: FlashSaleOrderParser, valid_payload: dict[str, Any]
    ) -> None:
        """Verify that null bytes in sku_id are rejected."""
        valid_payload["sku_id"] = "SKU-01\x00injection"
        with pytest.raises(ParseError, match="illegal characters or injection tokens"):
            parser.parse(valid_payload)

    def test_out_of_bounds_geocoordinates_rejected(
        self, parser: FlashSaleOrderParser, valid_payload: dict[str, Any]
    ) -> None:
        """Verify that latitude and longitude outside operational boundary are rejected."""
        bad_lat = dict(valid_payload, customer_lat=65.0)  # max is 55.0
        with pytest.raises(ParseError, match="outside operational boundary"):
            parser.parse(bad_lat)

        bad_lon = dict(valid_payload, customer_lng=60.0)  # min is 70.0
        with pytest.raises(ParseError, match="outside operational boundary"):
            parser.parse(bad_lon)

    def test_invalid_postal_prefix_rejected(
        self, parser: FlashSaleOrderParser, valid_payload: dict[str, Any]
    ) -> None:
        """Verify that non-numeric or non-5-digit postal prefix is rejected."""
        bad_postal_alpha = dict(valid_payload, postal_prefix="2000A")
        with pytest.raises(ParseError, match="exactly 5 numeric digits"):
            parser.parse(bad_postal_alpha)

        bad_postal_short = dict(valid_payload, postal_prefix="200")
        with pytest.raises(ParseError, match="exactly 5 numeric digits"):
            parser.parse(bad_postal_short)

    def test_unrecognized_markdown_tier_rejected(
        self, parser: FlashSaleOrderParser, valid_payload: dict[str, Any]
    ) -> None:
        """Verify that an arbitrary float markdown tier not in {0.0..0.4} is rejected."""
        bad_tier = dict(valid_payload, applied_markdown=0.15)
        with pytest.raises(ValueError, match="Invalid markdown depth"):
            parser.parse(bad_tier)

    def test_missing_required_fields_rejected(
        self, parser: FlashSaleOrderParser, valid_payload: dict[str, Any]
    ) -> None:
        """Verify that omitted required fields raise ParseError."""
        del valid_payload["sku_id"]
        with pytest.raises(ParseError, match="Missing required order field: 'sku_id'"):
            parser.parse(valid_payload)


class TestCompetitorPriceScrapeParser:
    """Validation tests for CompetitorPriceScrapeParser."""

    @pytest.fixture
    def parser(self) -> CompetitorPriceScrapeParser:
        return CompetitorPriceScrapeParser()

    def test_parse_valid_scrape(self, parser: CompetitorPriceScrapeParser) -> None:
        """Verify parsing of a valid competitor price scrape."""
        payload = {
            "scrape_id": "SCRAPE-2026-01",
            "sku_id": "SKU_BEAUTY_FLASH_01",
            "competitor_id": "JD_Flash",
            "macro_hour": 10,
            "competitor_price": 79.90,
            "confidence_score": 0.95,
        }
        scrape = parser.parse(payload)
        assert scrape.scrape_id == "SCRAPE-2026-01"
        assert scrape.sku_id == "SKU_BEAUTY_FLASH_01"
        assert scrape.competitor_id == "JD_Flash"
        assert scrape.competitor_price == 79.90
        assert scrape.confidence_score == 0.95

    def test_negative_competitor_price_rejected(self, parser: CompetitorPriceScrapeParser) -> None:
        """Verify negative price is rejected."""
        payload = {
            "scrape_id": "SCRAPE-02",
            "sku_id": "SKU_01",
            "competitor_id": "JD_Flash",
            "macro_hour": 1,
            "competitor_price": -10.0,
        }
        with pytest.raises(ParseError, match=r"must be > 0.0"):
            parser.parse(payload)


class TestServiceFakesAndChaosInjection:
    """Verification of Payment, PickSlot, and Carrier Fakes including Chaos Fault Injection."""

    def test_fake_payment_gateway_success_and_chaos_injection(self) -> None:
        """Verify payment auth and capture, then verify chaos fault injection."""
        payment_gw = FakePaymentGatewayAdapter()
        auth = payment_gw.authorize_hold("ORD-TEST-01", 16500, "IDEM-01")
        assert auth.success is True
        assert auth.auth_token is not None

        cap = payment_gw.capture_payment("ORD-TEST-01", auth.auth_token, 16500, "IDEM-01-CAP")
        assert cap.success is True
        assert cap.capture_id is not None

        # Void compensation
        voided = payment_gw.void_or_refund("ORD-TEST-01", auth.auth_token, "IDEM-01-VOID")
        assert voided is True

        # Inject chaos failure on ORD-TEST-FAIL
        payment_gw.set_order_failure("ORD-TEST-FAIL", "504_PAYMENT_GATEWAY_TIMEOUT")
        fail_auth = payment_gw.authorize_hold("ORD-TEST-FAIL", 16500, "IDEM-FAIL")
        assert fail_auth.success is False
        assert fail_auth.error_message == "504_PAYMENT_GATEWAY_TIMEOUT"

    def test_fake_warehouse_pick_slot_success_and_release(self) -> None:
        """Verify warehouse slot reservation, release, and chaos failure."""
        pick_slot = FakeWarehousePickSlotAdapter()
        res = pick_slot.reserve_pick_slot(
            order_id="ORD-TEST-02",
            zone_index=1,
            sku_id="SKU_01",
            quantity=1,
            idempotency_token="IDEM-WMS-01",
        )
        assert res.success is True
        assert res.slot_id is not None

        released = pick_slot.release_pick_slot(
            res.slot_id, zone_index=1, idempotency_token="IDEM-REL-01"
        )
        assert released is True

        # Chaos injection
        pick_slot.set_order_failure("ORD-PICK-FAIL", "WMS_PICK_SLOT_EXHAUSTED")
        fail_res = pick_slot.reserve_pick_slot(
            order_id="ORD-PICK-FAIL",
            zone_index=1,
            sku_id="SKU_01",
            quantity=1,
            idempotency_token="IDEM-FAIL",
        )
        assert fail_res.success is False
        assert fail_res.error_message == "WMS_PICK_SLOT_EXHAUSTED"

    def test_fake_carrier_manifest_success_and_chaos(self) -> None:
        """Verify carrier manifest booking and chaos failure."""
        carrier = FakeCarrierManifestAdapter()
        manifest = carrier.book_manifest(
            order_id="ORD-TEST-03",
            origin_zone=2,
            destination_postal_prefix="20000",
            sku_id="SKU_01",
            quantity=1,
            idempotency_token="IDEM-CARRIER-01",
        )
        assert manifest.success is True
        assert manifest.manifest_id is not None
        assert manifest.tracking_number.startswith("SF299")

        # Cancel compensation
        cancelled = carrier.cancel_manifest(manifest.manifest_id, "IDEM-CANCEL-01")
        assert cancelled is True

        # Chaos injection
        carrier.set_order_failure("ORD-CARRIER-FAIL", "503_CARRIER_SERVICE_UNAVAILABLE")
        fail_man = carrier.book_manifest(
            order_id="ORD-CARRIER-FAIL",
            origin_zone=2,
            destination_postal_prefix="20000",
            sku_id="SKU_01",
            quantity=1,
            idempotency_token="IDEM-FAIL",
        )
        assert fail_man.success is False
        assert fail_man.error_message == "503_CARRIER_SERVICE_UNAVAILABLE"


class TestDuckDBAnalyticsAdapterPersistence:
    """Verification of DuckDB analytical spine persistence and integrity checking."""

    @pytest.fixture
    def db_adapter(self) -> Iterator[DuckDBAnalyticsAdapter]:
        adapter = DuckDBAnalyticsAdapter(database_path=":memory:")
        yield adapter
        adapter.close()

    def test_table_creation_and_integrity_report(self, db_adapter: DuckDBAnalyticsAdapter) -> None:
        """Verify that schemas are initialized and integrity report passes."""
        report = db_adapter.audit_database_integrity()
        assert report.is_valid is True
        assert report.total_tables >= 28
        assert "flash_sale_orders" in report.table_counts
        assert "hourly_markdown_commitments" in report.table_counts
        assert "allotment_rebalance_plans" in report.table_counts
        assert report.table_counts["flash_sale_orders"] == 0

    def test_batch_insertion_and_statistics(self, db_adapter: DuckDBAnalyticsAdapter) -> None:
        """Verify batch insertion of orders, commitments, and rebalance plans."""
        parser = FlashSaleOrderParser()
        order_payload = {
            "order_id": "ORD-PERSIST-01",
            "customer_id": "CUST-001",
            "campaign_id": "CAMP-01",
            "macro_hour": 10,
            "micro_step": 100,
            "sku_id": "SKU_BEAUTY_FLASH_01",
            "category_id": "CAT_BEAUTY",
            "zone_id": 1,
            "quantity": 1,
            "listed_base_price": 100.0,
            "applied_markdown": 0.0,
            "customer_lat": 39.9042,
            "customer_lng": 116.4074,
            "postal_prefix": "10000",
            "accepts_pool_fallback_hint": True,
        }
        order = parser.parse(order_payload)

        # Insert orders batch
        inserted_orders = db_adapter.persist_orders([order])
        assert inserted_orders == 1

        # Insert markdown commitment
        commitment = MarkdownLadderCommitment(
            macro_hour=10,
            sku_id="SKU_BEAUTY_FLASH_01",
            previous_markdown=0.0,
            committed_markdown=0.1,
            effective_price=90.0,
            base_price=100.0,
        )
        inserted_commitments = db_adapter.persist_markdown_commitments([commitment])
        assert inserted_commitments == 1

        # Insert rebalance plan
        plan = AllotmentRebalancePlan(
            macro_hour=10,
            sku_id="SKU_BEAUTY_FLASH_01",
            pool_stock_before=100,
            requested_allocations=(20, 20, 20, 20, 20),
            rationed_allocations=(20, 20, 20, 20, 20),
            pool_stock_after=0,
        )
        inserted_plans = db_adapter.persist_rebalance_plans([plan])
        assert inserted_plans == 1

        # Verify statistics
        stats = db_adapter.get_table_statistics("flash_sale_orders")
        assert stats.row_count == 1
        assert "order_id" in stats.column_names

        # Verify updated integrity report
        report = db_adapter.audit_database_integrity()
        assert report.table_counts["flash_sale_orders"] == 1
        assert report.table_counts["hourly_markdown_commitments"] == 1
        assert report.table_counts["allotment_rebalance_plans"] == 1
