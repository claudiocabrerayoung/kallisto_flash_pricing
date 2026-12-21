"""Class 1 Policy Function Approximation (PFA): Static Velocity-Threshold Markdown Ladder.

Subclasses PFAPolicy. Evaluates O(1) sell-through velocity rules obeying monotonic markdown
discipline with proportional pool-to-zone replenishment.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

from typing import Any

from kallisto_flash_pricing._kernels.core.bridging_framework import PolicyClass
from kallisto_flash_pricing._kernels.core.policies.meta_classes import PFAPolicy
from kallisto_flash_pricing._kernels.core.powell_core import PreDecisionState
from kallisto_flash_pricing.core.domain.action_shield import FlashActionShield
from kallisto_flash_pricing.core.domain.constants import (
    DEFAULT_TARIFF_SCHEDULE,
    KallistoTariffSchedule,
)
from kallisto_flash_pricing.core.domain.umf_engine import (
    KallistoMacroAction,
    KallistoPreDecisionState,
    margin_safe_markdown_tiers,
)


class StaticMarkdownPFA(PFAPolicy[KallistoMacroAction]):
    """Deterministic run-rate markdown ladder and proportional regional pool allotment policy."""

    def __init__(
        self,
        *,
        initial_total_by_sku: dict[str, int] | None = None,
        pool_release_fraction: float = 0.25,
        enforce_margin_shield: bool = True,
        tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE,
        action_shield: FlashActionShield | None = None,
    ) -> None:
        self.initial_total_by_sku = dict(initial_total_by_sku) if initial_total_by_sku else {}
        self.pool_release_fraction = pool_release_fraction
        self.enforce_margin_shield = bool(enforce_margin_shield)
        self.tariff = tariff
        self.action_shield = action_shield or FlashActionShield()

    @property
    def policy_class(self) -> PolicyClass:
        return PolicyClass.PFA

    def get_action(
        self,
        state: PreDecisionState[Any, Any, Any],
        feasible_actions: list[KallistoMacroAction] | None = None,
        t: int = 0,
    ) -> KallistoMacroAction:
        """Return O(1) rule-based macro markdown & allotment action at hour t."""
        _ = feasible_actions
        if not isinstance(state, KallistoPreDecisionState):
            raise TypeError(f"Expected KallistoPreDecisionState, got {type(state).__name__}")
        hour = state.I_t.macro_hour if t == 0 else t
        horizon = max(1, state.I_t.campaign_horizon_hours)
        target_sell_through = min(1.0, float(hour + 1) / float(horizon))

        markdowns: dict[str, float] = {}
        rebalances: dict[str, tuple[int, int, int, int, int]] = {}

        for sku, base_price in state.I_t.base_prices.items():
            prev_d = state.I_t.current_markdowns[sku]
            tiers = margin_safe_markdown_tiers(
                sku_id=sku,
                macro_hour=hour,
                base_price=base_price,
                unit_cogs=state.I_t.unit_cogs[sku],
                previous_markdown=prev_d,
                tariff=self.tariff,
                enforce_margin_shield=self.enforce_margin_shield,
                action_shield=self.action_shield,
            )
            sold_sku = sum(state.R_t.sold_units.get((z, sku), 0) for z in range(6))
            on_hand_sku = state.R_t.total_on_hand_for_sku(sku)
            init_sku = self.initial_total_by_sku.get(sku, max(1, sold_sku + on_hand_sku))
            obs_sell_through = float(sold_sku) / float(max(1, init_sku))
            lag = target_sell_through - obs_sell_through

            if hour >= 20 and on_hand_sku > 0 and lag > 0.15 and len(tiers) >= 3:
                chosen_d = tiers[2]
            elif lag > 0.08 and len(tiers) >= 2:
                chosen_d = tiers[1]
            else:
                chosen_d = tiers[0]
            markdowns[sku] = chosen_d

            pool_atp = state.R_t.zone_states[(0, sku)].atp_units
            total_release = round(pool_atp * self.pool_release_fraction)
            per_zone = total_release // 5
            rebalances[sku] = (per_zone, per_zone, per_zone, per_zone, per_zone)

        return KallistoMacroAction(
            macro_hour=hour,
            markdown_depths=markdowns,
            rebalance_requests=rebalances,
            propensity=1.0,
            policy_name="StaticMarkdownPFA",
        )
