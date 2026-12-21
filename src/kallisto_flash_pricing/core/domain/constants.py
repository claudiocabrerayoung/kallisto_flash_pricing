"""Single-source-of-truth canonical constants and tariff schedule for Project Kallisto.

Prevents internal objective-formula and tariff drift by centralizing every
economic unit cost, behavioral parameter, and guardrail bound in one immutable dataclass.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
import math

DISCRETE_MARKDOWN_TIERS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4)


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoTariffSchedule:
    """Immutable single-source tariff, behavioral, and accounting parameter schedule."""

    pool_holding_per_hour: float = 0.08
    zone_holding_per_hour: float = 0.15
    pool_pick_cost: float = 1.20
    zone_pick_cost: float = 1.50
    pool_ship_cost: float = 15.00
    zone_ship_cost: float = 8.00
    return_reserve_gamma: float = 0.04
    salvage_value_ratio: float = 0.35
    cogs_ratio: float = 0.45
    reference_smoothing_eta: float = 0.85
    prospect_loss_lambda: float = 2.25
    competitor_anchor_weight: float = 0.30
    max_hourly_markdown_step: float = 0.20
    profit_clip_ceiling_cny: float = 250.0
    min_unit_margin_floor_cny: float = 0.0

    def __post_init__(self) -> None:
        """Validate physical finiteness and economic ordering invariants."""
        numeric_fields = (
            ("pool_holding_per_hour", self.pool_holding_per_hour),
            ("zone_holding_per_hour", self.zone_holding_per_hour),
            ("pool_pick_cost", self.pool_pick_cost),
            ("zone_pick_cost", self.zone_pick_cost),
            ("pool_ship_cost", self.pool_ship_cost),
            ("zone_ship_cost", self.zone_ship_cost),
            ("return_reserve_gamma", self.return_reserve_gamma),
            ("salvage_value_ratio", self.salvage_value_ratio),
            ("cogs_ratio", self.cogs_ratio),
            ("reference_smoothing_eta", self.reference_smoothing_eta),
            ("prospect_loss_lambda", self.prospect_loss_lambda),
            ("competitor_anchor_weight", self.competitor_anchor_weight),
            ("max_hourly_markdown_step", self.max_hourly_markdown_step),
            ("profit_clip_ceiling_cny", self.profit_clip_ceiling_cny),
            ("min_unit_margin_floor_cny", self.min_unit_margin_floor_cny),
        )
        for name, val in numeric_fields:
            if isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite real number, got {val!r}")
        if self.pool_holding_per_hour < 0.0 or self.zone_holding_per_hour < 0.0:
            raise ValueError("Holding costs cannot be negative")
        if self.zone_holding_per_hour <= self.pool_holding_per_hour:
            raise ValueError("Zone holding cost must exceed national pool holding cost")
        if not (0.0 <= self.return_reserve_gamma < 1.0):
            raise ValueError("return_reserve_gamma must be in [0.0, 1.0)")
        if not (0.0 <= self.salvage_value_ratio < self.cogs_ratio < 1.0):
            raise ValueError("Must satisfy 0 <= salvage_value_ratio < cogs_ratio < 1")
        if not (0.0 < self.reference_smoothing_eta <= 1.0):
            raise ValueError("reference_smoothing_eta must be in (0.0, 1.0]")
        if self.prospect_loss_lambda < 1.0:
            raise ValueError("prospect_loss_lambda must be >= 1.0")
        if not (0.0 <= self.competitor_anchor_weight <= 1.0):
            raise ValueError("competitor_anchor_weight must be in [0.0, 1.0]")
        if self.profit_clip_ceiling_cny <= 0.0:
            raise ValueError("profit_clip_ceiling_cny must be strictly positive")

    def holding_cost_for_zone(self, zone_index: int) -> float:
        """Return hourly holding cost for logical zone index z in [0, 5]."""
        if isinstance(zone_index, bool) or not (0 <= zone_index <= 5):
            raise ValueError(f"zone_index must be in [0, 5], got {zone_index!r}")
        return self.pool_holding_per_hour if zone_index == 0 else self.zone_holding_per_hour

    def pick_cost_for_zone(self, zone_index: int) -> float:
        """Return unit pick cost for logical zone index z in [0, 5]."""
        if isinstance(zone_index, bool) or not (0 <= zone_index <= 5):
            raise ValueError(f"zone_index must be in [0, 5], got {zone_index!r}")
        return self.pool_pick_cost if zone_index == 0 else self.zone_pick_cost

    def ship_cost_for_zone(self, zone_index: int) -> float:
        """Return base shipping cost for fulfillment from zone index z in [0, 5]."""
        if isinstance(zone_index, bool) or not (0 <= zone_index <= 5):
            raise ValueError(f"zone_index must be in [0, 5], got {zone_index!r}")
        return self.pool_ship_cost if zone_index == 0 else self.zone_ship_cost


DEFAULT_TARIFF_SCHEDULE = KallistoTariffSchedule()
