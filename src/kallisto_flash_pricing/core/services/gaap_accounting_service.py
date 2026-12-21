"""Principal GAAP ASC 606 Revenue Recognition & ASC 330 FIFO/ABC Accounting Service.

Wraps PrincipalAgentEvaluator, RevenueRecognizer, ActivityBasedCosting, LossContingency,
and GAAPRewardTranslator so all four policies and the clairvoyant oracle share identical
0.00-cent reconciliation rules.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from kallisto_flash_pricing._kernels.domains.gaap_accounting import (
    ActivityBasedCosting,
    GAAPRewardTranslator,
    LossContingency,
    RevenueRecognizer,
)
from kallisto_flash_pricing._kernels.domains.gaap_principal_agent import (
    PrincipalAgentEvaluator,
    TransactionContext,
)
from kallisto_flash_pricing.core.domain.constants import (
    DEFAULT_TARIFF_SCHEDULE,
    KallistoTariffSchedule,
)
from kallisto_flash_pricing.core.domain.umf_engine import (
    KallistoHourSettlement,
    KallistoPreDecisionState,
)


@dataclasses.dataclass(frozen=True, slots=True)
class FlashCampaignGAAPStatement:
    """Reconciled 24-hour campaign P&L enforcing exact 0.00-cent GAAP closure."""

    gross_revenue: float
    return_reserve: float
    recognized_revenue: float
    cogs_total: float
    picking_costs: float
    shipping_costs: float
    holding_costs: float
    terminal_nrv_writedown: float
    net_gaap_contribution: float
    contract_liability_ending: float
    units_sold: int
    units_unsold: int
    initial_units: int
    sell_through_ratio: float
    unsold_overhang_ratio: float
    max_reference_price_erosion: float

    def __post_init__(self) -> None:
        """Verify exact 0.00-cent P&L identity closure."""
        recomputed = (
            self.recognized_revenue
            - self.cogs_total
            - self.picking_costs
            - self.shipping_costs
            - self.holding_costs
            - self.terminal_nrv_writedown
        )
        if abs(recomputed - self.net_gaap_contribution) > 1e-6:
            raise ValueError(
                f"GAAP P&L reconciliation error: recomputed {recomputed:.8f} "
                f"!= net_gaap_contribution {self.net_gaap_contribution:.8f}"
            )
        if self.units_sold + self.units_unsold != self.initial_units:
            raise ValueError(
                f"Unit conservation breach: sold ({self.units_sold}) + "
                f"unsold ({self.units_unsold}) != initial ({self.initial_units})"
            )


class KallistoGAAPAccountingService:
    """Single-source Principal ASC 606 / ASC 330 accounting engine shared by all policies."""

    def __init__(self, tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE) -> None:
        self.tariff = tariff
        self._principal_evaluator = PrincipalAgentEvaluator()
        self._revenue_recognizer = RevenueRecognizer(
            is_principal=True,
            commission_rate=0.0,
            expected_markdown_percent=tariff.return_reserve_gamma,
        )
        self._return_contingency = LossContingency(
            probability_of_claim=tariff.return_reserve_gamma,
            estimated_repair_cost=tariff.zone_pick_cost,
        )

    def classify_legal_role(
        self,
        *,
        gross_transaction_price: float,
        supplier_cost: float,
    ) -> str:
        """Verify legal Principal classification under ASC 606-10-55-36."""
        ctx = TransactionContext(
            gross_transaction_price=gross_transaction_price,
            supplier_cost=supplier_cost,
            bears_inventory_risk=True,
            has_pricing_discretion=True,
            primarily_responsible_for_fulfillment=True,
        )
        return self._principal_evaluator.evaluate_role(ctx)

    def evaluate_micro_checkout_contribution(
        self,
        *,
        unit_price: float,
        unit_cogs: float,
        quantity: int,
        fulfilled_zone: int,
        is_carrier_dispatched_asc606: bool,
    ) -> tuple[float, float, float]:
        """Compute (recognized_revenue, contract_liability, net_contribution) for one checkout."""
        if not is_carrier_dispatched_asc606:
            return 0.0, unit_price * float(quantity), 0.0

        recognized_unit = self._revenue_recognizer.calculate_recognized_revenue(unit_price)
        abc = ActivityBasedCosting(
            unit_level_cost=unit_cogs + self.tariff.pick_cost_for_zone(fulfilled_zone),
            batch_level_cost=self.tariff.ship_cost_for_zone(fulfilled_zone),
            product_sustaining_cost=0.0,
        )
        translator = GAAPRewardTranslator(
            abc_system=abc,
            loss_contingency=self._return_contingency,
            revenue_recognizer=self._revenue_recognizer,
        )
        _ = translator.compute_reward(list_price=unit_price, units=quantity, batches=1)
        total_recognized = recognized_unit * float(quantity)
        total_cost = abc.calculate_cost(units=quantity, batches=1, products=0)
        return total_recognized, 0.0, total_recognized - total_cost

    def evaluate_terminal_nrv_writedown(self, terminal_state: KallistoPreDecisionState) -> float:
        """Compute ASC 330 Lower of Cost or NRV write-down (c_i - s_i) * R_{24,z,i}."""
        writedown = 0.0
        for (_z, sku), st in terminal_state.R_t.zone_states.items():
            if st.on_hand_units <= 0:
                continue
            unit_cogs = terminal_state.I_t.unit_cogs[sku]
            salvage_value = terminal_state.I_t.base_prices[sku] * self.tariff.salvage_value_ratio
            loss_per_unit = max(0.0, unit_cogs - salvage_value)
            writedown += loss_per_unit * float(st.on_hand_units)
        return writedown

    def build_campaign_statement(
        self,
        *,
        settlements: Sequence[KallistoHourSettlement],
        initial_state: KallistoPreDecisionState,
        terminal_state: KallistoPreDecisionState,
    ) -> FlashCampaignGAAPStatement:
        """Aggregate hourly settlements + terminal NRV into a 0.00-cent reconciled statement."""
        gross_rev = sum(s.gross_revenue for s in settlements)
        ret_res = sum(s.return_reserve for s in settlements)
        rec_rev = sum(s.recognized_revenue for s in settlements)
        cogs = sum(s.cogs_total for s in settlements)
        pick = sum(s.picking_costs for s in settlements)
        ship = sum(s.shipping_costs for s in settlements)
        hold = sum(s.holding_costs for s in settlements)
        nrv = self.evaluate_terminal_nrv_writedown(terminal_state)
        net_gaap = rec_rev - cogs - pick - ship - hold - nrv

        initial_units = initial_state.R_t.total_on_hand_all()
        units_unsold = terminal_state.R_t.total_on_hand_all()
        units_sold = sum(s.units_sold for s in settlements)

        sell_through = (float(units_sold) / float(initial_units)) if initial_units > 0 else 1.0
        overhang = (float(units_unsold) / float(initial_units)) if initial_units > 0 else 0.0

        max_erosion = 0.0
        for sku, p0 in initial_state.I_t.base_prices.items():
            r_end = terminal_state.I_t.reference_states[sku].reference_price
            erosion = max(0.0, (p0 - r_end) / p0)
            if erosion > max_erosion:
                max_erosion = erosion

        return FlashCampaignGAAPStatement(
            gross_revenue=gross_rev,
            return_reserve=ret_res,
            recognized_revenue=rec_rev,
            cogs_total=cogs,
            picking_costs=pick,
            shipping_costs=ship,
            holding_costs=hold,
            terminal_nrv_writedown=nrv,
            net_gaap_contribution=net_gaap,
            contract_liability_ending=terminal_state.R_t.contract_liability_cny,
            units_sold=units_sold,
            units_unsold=units_unsold,
            initial_units=initial_units,
            sell_through_ratio=sell_through,
            unsold_overhang_ratio=overhang,
            max_reference_price_erosion=max_erosion,
        )
