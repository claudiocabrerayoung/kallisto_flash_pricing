"""Dual-layer compile-time Action Shield and profit-clipped dual auditing for Project Kallisto.

Enforces hard domain bounds, shadow-price dual clipping audit trails, and honest unclamped
unit margins (zero artificial positive margin floors).
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
import math

from kallisto_flash_pricing.core.domain.allotment_domain import AllotmentRebalancePlan
from kallisto_flash_pricing.core.domain.order import FlashSaleOrder
from kallisto_flash_pricing.core.domain.pricing_domain import MarkdownLadderCommitment


class ActionShieldViolationError(ValueError):
    """Raised fail-closed when a proposed macro or micro action violates hard domain bounds."""


@dataclasses.dataclass(frozen=True, slots=True)
class DualClippingAuditRecord:
    """Audit record documenting shadow-price dual clipping."""

    sku_id: str
    zone_index: int
    raw_dual_cny: float
    clipped_dual_cny: float
    ceiling_cny: float
    was_clipped: bool


class FlashActionShield:
    """Independent deterministic pre-/post-solve verifier guarding flash pricing decisions."""

    @staticmethod
    def clip_shadow_dual(
        sku_id: str,
        zone_index: int,
        raw_dual_cny: float,
        ceiling_cny: float,
    ) -> DualClippingAuditRecord:
        """Clip raw LP/VFA shadow duals to [0, ceiling_cny] while recording audit provenance."""
        if not math.isfinite(raw_dual_cny) or not math.isfinite(ceiling_cny) or ceiling_cny <= 0.0:
            raise ActionShieldViolationError(
                f"Invalid dual clipping inputs: raw={raw_dual_cny!r}, ceiling={ceiling_cny!r}"
            )
        clipped = max(0.0, min(raw_dual_cny, ceiling_cny))
        return DualClippingAuditRecord(
            sku_id=sku_id,
            zone_index=zone_index,
            raw_dual_cny=raw_dual_cny,
            clipped_dual_cny=clipped,
            ceiling_cny=ceiling_cny,
            was_clipped=abs(clipped - raw_dual_cny) > 1e-12,
        )

    @staticmethod
    def verify_macro_commitment(
        commitment: MarkdownLadderCommitment,
        unit_cogs: float,
        zone_pick_cost: float,
        zone_ship_cost: float,
        min_unit_margin_floor: float = 0.0,
        allow_negative_margin_clearance: bool = False,
        return_reserve_gamma: float = 0.04,
    ) -> float:
        """Return honest unclamped unit contribution; reject margin breaches fail-closed."""
        for label, val in (
            ("unit_cogs", unit_cogs),
            ("zone_pick_cost", zone_pick_cost),
            ("zone_ship_cost", zone_ship_cost),
            ("min_unit_margin_floor", min_unit_margin_floor),
            ("return_reserve_gamma", return_reserve_gamma),
        ):
            if isinstance(val, bool) or not math.isfinite(val):
                raise ActionShieldViolationError(f"{label} must be finite, got {val!r}")
        if not (0.0 <= return_reserve_gamma < 1.0):
            raise ActionShieldViolationError(
                f"return_reserve_gamma must be in [0, 1), got {return_reserve_gamma}"
            )

        net_revenue = commitment.effective_price * (1.0 - return_reserve_gamma)
        unclamped_margin = net_revenue - unit_cogs - zone_pick_cost - zone_ship_cost

        if not allow_negative_margin_clearance and unclamped_margin < min_unit_margin_floor - 1e-9:
            raise ActionShieldViolationError(
                f"Unit margin violation for {commitment.sku_id} at hour {commitment.macro_hour}: "
                f"unclamped margin {unclamped_margin:.2f} < floor {min_unit_margin_floor:.2f}"
            )
        return unclamped_margin

    @staticmethod
    def verify_rebalance_plan(plan: AllotmentRebalancePlan, pool_atp: int) -> None:
        """Verify exact INV-03 integer mass conservation and ATP feasibility."""
        if isinstance(pool_atp, bool) or pool_atp < 0:
            raise ActionShieldViolationError(f"pool_atp must be non-negative int, got {pool_atp!r}")
        if len(plan.requested_allocations) != 5 or len(plan.rationed_allocations) != 5:
            raise ActionShieldViolationError("Allotment plan must specify exactly 5 regional zones")
        total_req = sum(plan.requested_allocations)
        total_rat = sum(plan.rationed_allocations)
        for z_idx, (req, rat) in enumerate(
            zip(plan.requested_allocations, plan.rationed_allocations, strict=True), start=1
        ):
            if req < 0 or rat < 0:
                raise ActionShieldViolationError(f"Negative allocation at zone {z_idx}")
            if rat > req:
                raise ActionShieldViolationError(
                    f"Rationed {rat} exceeds requested {req} at zone {z_idx}"
                )
        expected_total = min(pool_atp, total_req)
        if total_rat != expected_total:
            raise ActionShieldViolationError(
                f"Hamilton conservation breach: sum(rationed)={total_rat} != {expected_total}"
            )
        if plan.pool_stock_after != plan.pool_stock_before - total_rat:
            raise ActionShieldViolationError("Pool stock balance equation violated")

    @staticmethod
    def verify_checkout_order(
        order: FlashSaleOrder,
        available_zone_atp: int,
        available_pool_atp: int,
    ) -> int:
        """Select fulfilling node (local zone z or Pool 0 fallback) or fail-closed if censored."""
        if available_zone_atp >= order.quantity:
            return order.zone_id
        if order.accepts_pool_fallback_hint and available_pool_atp >= order.quantity:
            return 0
        raise ActionShieldViolationError(
            f"Stockout/censored order {order.order_id}: qty={order.quantity}, "
            f"zone_{order.zone_id}_atp={available_zone_atp}, pool_atp={available_pool_atp}"
        )
