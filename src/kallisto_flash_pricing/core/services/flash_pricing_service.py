"""Application and Domain Orchestration Service for Project Kallisto.

Coordinates two-timescale decisions between pure domain entities, action shield,
GAAP accounting, checkout Saga, and abstract repository ports.
Preserves full backward compatibility with
`FlashPricingService(topology, order_parser)`.
Zero direct infrastructure imports.
"""

from __future__ import annotations

from typing import Any

from kallisto_flash_pricing.core.domain.action_shield import FlashActionShield
from kallisto_flash_pricing.core.domain.allotment_domain import (
    AllotmentRebalancePlan,
    ZoneAllotmentState,
    compute_hamilton_water_filling,
)
from kallisto_flash_pricing.core.domain.order import FlashSaleOrder
from kallisto_flash_pricing.core.domain.pricing_domain import (
    MarkdownLadderCommitment,
    ReferencePriceState,
)
from kallisto_flash_pricing.core.domain.topology import FlashAllotmentTopology
from kallisto_flash_pricing.core.ports.analytics_repository import KallistoAnalyticsRepositoryPort
from kallisto_flash_pricing.core.ports.order_parser_port import FlashOrderParserPort
from kallisto_flash_pricing.core.services.checkout_saga_service import (
    KallistoCheckoutOutcome,
    KallistoCheckoutSagaService,
)
from kallisto_flash_pricing.core.services.gaap_accounting_service import (
    KallistoGAAPAccountingService,
)


class FlashPricingService:
    """Core domain service orchestrating two-timescale flash sale decisions."""

    def __init__(
        self,
        topology: FlashAllotmentTopology,
        order_parser: FlashOrderParserPort,
        *,
        action_shield: FlashActionShield | None = None,
        gaap_service: KallistoGAAPAccountingService | None = None,
        saga_service: KallistoCheckoutSagaService | None = None,
        analytics_repo: KallistoAnalyticsRepositoryPort | None = None,
    ) -> None:
        self.topology = topology
        self.order_parser = order_parser
        self.action_shield = action_shield or FlashActionShield()
        self.gaap_service = gaap_service or KallistoGAAPAccountingService()
        self.saga_service = saga_service
        self.analytics_repo = analytics_repo

    def parse_incoming_order(self, raw_payload: dict[str, Any]) -> FlashSaleOrder:
        """Parse raw checkout request through Alexis King perimeter defense."""
        return self.order_parser.parse(raw_payload)

    def process_customer_order(
        self,
        raw_payload: dict[str, Any],
        *,
        unit_cogs: float,
        idempotency_key: str | None = None,
        fencing_token: int = 1,
    ) -> KallistoCheckoutOutcome:
        """Parse, route via Saga/OCC, recognize ASC 606 revenue, and persist optionally."""
        if self.saga_service is None:
            raise RuntimeError("saga_service must be wired to execute process_customer_order")
        order = self.parse_incoming_order(raw_payload)
        outcome = self.saga_service.execute_checkout(
            order=order,
            unit_cogs=unit_cogs,
            idempotency_key=idempotency_key,
            fencing_token=fencing_token,
        )
        if self.analytics_repo is not None and outcome.status == "COMMITTED":
            self.analytics_repo.persist_orders([order])
        return outcome

    def commit_hourly_markdown(
        self,
        macro_hour: int,
        sku_id: str,
        previous_markdown: float,
        proposed_markdown: float,
        base_price: float,
    ) -> MarkdownLadderCommitment:
        """Commit an hourly discrete markdown ladder enforcing monotonic bounds."""
        effective_price = round(base_price * (1.0 - proposed_markdown), 2)
        commitment = MarkdownLadderCommitment(
            macro_hour=macro_hour,
            sku_id=sku_id,
            previous_markdown=previous_markdown,
            committed_markdown=proposed_markdown,
            effective_price=effective_price,
            base_price=base_price,
        )
        if self.analytics_repo is not None:
            self.analytics_repo.persist_markdown_commitments([commitment])
        return commitment

    def plan_hourly_rebalance(
        self,
        macro_hour: int,
        sku_id: str,
        pool_state: ZoneAllotmentState,
        requested_allocations: tuple[int, ...],
    ) -> AllotmentRebalancePlan:
        """Compute exact Hamilton water-filling rebalance from National Pool 0 to Zones 1..5."""
        rationed = compute_hamilton_water_filling(
            pool_stock=pool_state.atp_units,
            requested_allocations=requested_allocations,
        )
        total_rationed = sum(rationed)
        plan = AllotmentRebalancePlan(
            macro_hour=macro_hour,
            sku_id=sku_id,
            pool_stock_before=pool_state.on_hand_units,
            requested_allocations=requested_allocations,
            rationed_allocations=rationed,
            pool_stock_after=pool_state.on_hand_units - total_rationed,
        )
        self.action_shield.verify_rebalance_plan(plan, pool_state.atp_units)
        if self.analytics_repo is not None:
            self.analytics_repo.persist_rebalance_plans([plan])
        return plan

    def update_reference_price(
        self,
        current_state: ReferencePriceState,
        effective_price: float,
        next_hour: int,
        competitor_price: float | None = None,
    ) -> ReferencePriceState:
        """Update customer reference price anchor with own price and optional rival undercut."""
        if competitor_price is None:
            return current_state.update_with_price(effective_price, next_hour)
        return current_state.update_with_market_observation(
            effective_price=effective_price,
            next_hour=next_hour,
            competitor_price=competitor_price,
        )
