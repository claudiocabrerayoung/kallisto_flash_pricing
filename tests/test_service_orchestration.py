"""End-to-end integration and orchestration tests for FlashPricingService.

Validates two-timescale coordination between pure domain entities, abstract ports,
and domain service orchestrator without infrastructure leakage.
"""

from __future__ import annotations

import pytest

from kallisto_flash_pricing.core.domain.allotment_domain import ZoneAllotmentState
from kallisto_flash_pricing.core.domain.pricing_domain import ReferencePriceState
from kallisto_flash_pricing.core.domain.topology import FlashAllotmentTopology
from kallisto_flash_pricing.core.services.flash_pricing_service import FlashPricingService
from kallisto_flash_pricing.infrastructure.adapters.order_parser import FlashSaleOrderParser


class TestFlashPricingServiceOrchestration:
    """Rigorous verification of FlashPricingService two-timescale execution."""

    @pytest.fixture
    def service(self) -> FlashPricingService:
        topology = FlashAllotmentTopology.create_canonical_topology()
        parser = FlashSaleOrderParser()
        return FlashPricingService(topology=topology, order_parser=parser)

    def test_parse_incoming_order_orchestration(self, service: FlashPricingService) -> None:
        """Verify order parsing through service perimeter defense."""
        order_payload = {
            "order_id": "ORD-ORCH-001",
            "customer_id": "CUST-ORCH",
            "campaign_id": "CAMP-FLASH-2026",
            "macro_hour": 14,
            "micro_step": 60,
            "sku_id": "SKU_BEAUTY_FLASH_01",
            "category_id": "CAT_BEAUTY",
            "zone_id": 3,
            "quantity": 1,
            "listed_base_price": 100.0,
            "applied_markdown": 0.3,
            "customer_lat": 30.5928,
            "customer_lng": 114.3055,
            "postal_prefix": "43000",
            "accepts_pool_fallback_hint": True,
        }
        order = service.parse_incoming_order(order_payload)
        assert order.order_id == "ORD-ORCH-001"
        assert order.zone_id == 3
        assert order.applied_markdown == 0.3
        assert order.effective_unit_price == 70.0

    def test_hourly_markdown_commitment_lifecycle(self, service: FlashPricingService) -> None:
        """Verify monotonic markdown commitment through the domain service."""
        commitment = service.commit_hourly_markdown(
            macro_hour=10,
            sku_id="SKU_BEAUTY_FLASH_01",
            previous_markdown=0.0,
            proposed_markdown=0.1,
            base_price=100.0,
        )
        assert commitment.macro_hour == 10
        assert commitment.committed_markdown == 0.1
        assert commitment.effective_price == 90.0

        # Monotonic check: price cannot go back up
        with pytest.raises(ValueError, match="Markdown rollback rejected"):
            service.commit_hourly_markdown(
                macro_hour=11,
                sku_id="SKU_BEAUTY_FLASH_01",
                previous_markdown=0.2,
                proposed_markdown=0.1,  # Attempting to reverse markdown
                base_price=100.0,
            )

        # Step check: cannot jump more than 0.20 in one step
        with pytest.raises(ValueError, match="Markdown step exceeds max allowed drop"):
            service.commit_hourly_markdown(
                macro_hour=11,
                sku_id="SKU_BEAUTY_FLASH_01",
                previous_markdown=0.0,
                proposed_markdown=0.3,  # Jump of 0.30 > 0.20
                base_price=100.0,
            )

    def test_hourly_rebalance_water_filling(self, service: FlashPricingService) -> None:
        """Verify exact Hamilton water-filling rebalance execution via service."""
        pool_state = ZoneAllotmentState(
            zone_index=0,
            sku_id="SKU_BEAUTY_FLASH_01",
            macro_hour=10,
            on_hand_units=50,
            allocated_units=10,  # 40 ATP units available
        )
        assert pool_state.atp_units == 40

        requests = (15, 20, 10, 25, 10)  # total requested = 80 > 40 ATP
        plan = service.plan_hourly_rebalance(
            macro_hour=10,
            sku_id="SKU_BEAUTY_FLASH_01",
            pool_state=pool_state,
            requested_allocations=requests,
        )

        assert plan.macro_hour == 10
        assert plan.sku_id == "SKU_BEAUTY_FLASH_01"
        assert plan.pool_stock_before == 50
        # Rationed sum must exactly equal available ATP stock (40)
        assert sum(plan.rationed_allocations) == 40
        # Pool stock after must be 50 - 40 = 10
        assert plan.pool_stock_after == 10

    def test_reference_price_state_evolution(self, service: FlashPricingService) -> None:
        """Verify Kahneman & Tversky reference price anchor updating via service."""
        initial_anchor = ReferencePriceState(
            sku_id="SKU_BEAUTY_FLASH_01",
            macro_hour=9,
            reference_price=100.0,
            base_price=100.0,
            smoothing_factor=0.85,
        )

        # After hour 10 markdown to 90.0
        # r_{t+1} = 0.85 * 100.0 + 0.15 * 90.0 = 85.0 + 13.5 = 98.50
        updated = service.update_reference_price(
            current_state=initial_anchor,
            effective_price=90.0,
            next_hour=10,
        )
        assert updated.macro_hour == 10
        assert abs(updated.reference_price - 98.5) < 1e-6
        # Customer perceives a gain of 98.5 - 90 = 8.5
        surplus = updated.compute_perceived_gain_loss(90.0)
        assert abs(surplus - 8.5) < 1e-6
