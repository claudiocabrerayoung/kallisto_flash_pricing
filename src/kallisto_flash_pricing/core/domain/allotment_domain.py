"""Domain entities and value objects for flash-sale zone inventory allotments
and water-filling rebalancing.

Implements Warren B. Powell (2022) physical resource conservation,
Sunil Chopra (2019) multi-echelon stock buffering, and
Balinski & Young (1982) Hamilton largest-remainder discrete integer projection.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence


@dataclasses.dataclass(frozen=True, slots=True)
class ZoneAllotmentState:
    """Physical and reserved inventory position for a specific zone and SKU."""

    zone_index: int
    sku_id: str
    macro_hour: int
    on_hand_units: int
    allocated_units: int

    def __post_init__(self) -> None:
        """Validate physical non-negativity."""
        if self.on_hand_units < 0:
            raise ValueError(f"on_hand_units cannot be negative, got {self.on_hand_units}")
        if self.allocated_units < 0:
            raise ValueError(f"allocated_units cannot be negative, got {self.allocated_units}")
        if self.allocated_units > self.on_hand_units:
            raise ValueError(
                f"allocated_units ({self.allocated_units}) exceeds "
                f"on_hand_units ({self.on_hand_units})"
            )

    @property
    def atp_units(self) -> int:
        """Available-To-Promise stock strictly bounding incoming order routing."""
        return max(0, self.on_hand_units - self.allocated_units)

    def reserve(self, qty: int) -> ZoneAllotmentState:
        """Acquire a soft-hold lease, incrementing allocated stock."""
        if qty <= 0:
            raise ValueError("Reserve quantity must be positive")
        if qty > self.atp_units:
            raise ValueError(f"Insufficient ATP: requested {qty}, available {self.atp_units}")
        return ZoneAllotmentState(
            zone_index=self.zone_index,
            sku_id=self.sku_id,
            macro_hour=self.macro_hour,
            on_hand_units=self.on_hand_units,
            allocated_units=self.allocated_units + qty,
        )

    def commit_dispatch(self, qty: int) -> ZoneAllotmentState:
        """Commit physical dispatch, decrementing both on-hand and allocated stock."""
        if qty <= 0:
            raise ValueError("Dispatch quantity must be positive")
        if qty > self.allocated_units:
            raise ValueError(f"Cannot dispatch {qty} exceeding allocated {self.allocated_units}")
        return ZoneAllotmentState(
            zone_index=self.zone_index,
            sku_id=self.sku_id,
            macro_hour=self.macro_hour,
            on_hand_units=self.on_hand_units - qty,
            allocated_units=self.allocated_units - qty,
        )

    def rollback_soft_hold(self, qty: int) -> ZoneAllotmentState:
        """Release soft-hold on payment abort or timeout (leaving on-hand untouched)."""
        if qty <= 0:
            raise ValueError("Rollback quantity must be positive")
        if qty > self.allocated_units:
            raise ValueError(f"Cannot rollback {qty} exceeding allocated {self.allocated_units}")
        return ZoneAllotmentState(
            zone_index=self.zone_index,
            sku_id=self.sku_id,
            macro_hour=self.macro_hour,
            on_hand_units=self.on_hand_units,
            allocated_units=self.allocated_units - qty,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class AllotmentRebalancePlan:
    """Macro-epoch rebalancing plan transferring stock from Pool 0 to Regional Zones 1..5."""

    macro_hour: int
    sku_id: str
    pool_stock_before: int
    requested_allocations: tuple[int, ...]  # 5 elements for zones 1..5
    rationed_allocations: tuple[int, ...]  # 5 elements for zones 1..5
    pool_stock_after: int

    def __post_init__(self) -> None:
        """Enforce exact mass conservation (Invariant 9)."""
        total_rationed = sum(self.rationed_allocations)
        if total_rationed > self.pool_stock_before:
            raise ValueError(
                f"Rationed allocations sum ({total_rationed}) exceeds available pool stock "
                f"({self.pool_stock_before})"
            )
        expected_pool_after = self.pool_stock_before - total_rationed
        if self.pool_stock_after != expected_pool_after:
            raise ValueError(
                f"pool_stock_after ({self.pool_stock_after}) mismatch, "
                f"expected {expected_pool_after}"
            )


def compute_hamilton_water_filling(
    pool_stock: int,
    requested_allocations: Sequence[int],
    priority_weights: Sequence[float] | None = None,
) -> tuple[int, ...]:
    """Exact Breakpoint Water-Filling and Hamilton Largest-Remainder Discrete Integer Allocation.

    Minimizes the weighted quadratic shortfall ``0.5 * sum_z w_z * (Q_z - a_z)^2`` subject to
    ``sum_z a_z = R_0`` and ``0 <= a_z <= Q_z``. Higher ``w_z`` protects zone ``z`` from cuts:
    1. If ``sum(Q_z) <= R_0``: fulfill 100% of requested stock.
    2. If ``sum(Q_z) > R_0``: solve KKT ``a*_z(nu) = max(0, min(Q_z, Q_z - nu / w_z))`` in
       ``O(Z log Z)`` using breakpoints ``beta_z = Q_z * w_z`` sorted descending, then project
       to exact integers via Hamilton largest-remainder rounding, guaranteeing
       ``sum(A_z) == R_0`` exactly and ``0 <= A_z <= Q_z``.
    """
    k = len(requested_allocations)
    if k == 0:
        return ()
    if pool_stock <= 0:
        return tuple(0 for _ in range(k))

    total_requested = sum(requested_allocations)
    if total_requested <= pool_stock:
        return tuple(requested_allocations)

    weights: list[float]
    if priority_weights is not None:
        if len(priority_weights) != k:
            raise ValueError(
                f"priority_weights length ({len(priority_weights)}) must match "
                f"requested_allocations length ({k})"
            )
        weights = []
        for idx, raw_w in enumerate(priority_weights):
            w_val = float(raw_w)
            if isinstance(raw_w, bool) or not math.isfinite(w_val) or w_val <= 0.0:
                raise ValueError(
                    f"priority_weights[{idx}] must be finite and strictly positive, got {raw_w!r}"
                )
            weights.append(w_val)
    else:
        weights = [1.0 for _ in range(k)]

    # KKT breakpoints beta_z = Q_z * w_z (zone z hits zero when nu >= beta_z)
    indexed_breakpoints = [(float(requested_allocations[z]) * weights[z], z) for z in range(k)]
    indexed_breakpoints.sort(key=lambda x: x[0], reverse=True)

    # f(nu) = sum_z max(0, Q_z - nu / w_z) is strictly decreasing on [0, max_z beta_z]
    nu_star = 0.0
    cum_req = 0.0
    cum_inv_w = 0.0

    for m in range(k):
        z_idx = indexed_breakpoints[m][1]
        cum_req += float(requested_allocations[z_idx])
        cum_inv_w += 1.0 / weights[z_idx]

        cand_nu = (cum_req - float(pool_stock)) / cum_inv_w
        next_beta = indexed_breakpoints[m + 1][0] if m + 1 < k else 0.0

        if cand_nu >= next_beta:
            nu_star = max(0.0, cand_nu)
            break

    # Continuous KKT allocations a*_z(nu*) = max(0, min(Q_z, Q_z - nu* / w_z))
    continuous_allocs = [
        max(
            0.0,
            min(
                float(requested_allocations[z]),
                float(requested_allocations[z]) - nu_star / weights[z],
            ),
        )
        for z in range(k)
    ]

    # Hamilton largest-remainder integer projection preserving 0 <= A_z <= Q_z
    floored = [math.floor(val) for val in continuous_allocs]
    shortfall = pool_stock - sum(floored)

    if shortfall > 0:
        remainders = [(continuous_allocs[z] - floored[z], z) for z in range(k)]
        remainders.sort(key=lambda x: x[0], reverse=True)
        for _rem, z_idx in remainders:
            if shortfall == 0:
                break
            if floored[z_idx] < requested_allocations[z_idx]:
                floored[z_idx] += 1
                shortfall -= 1
    elif shortfall < 0:
        excess = -shortfall
        remainders = [(continuous_allocs[z] - floored[z], z) for z in range(k)]
        remainders.sort(key=lambda x: x[0])
        for _rem, z_idx in remainders:
            if excess == 0:
                break
            if floored[z_idx] > 0:
                floored[z_idx] -= 1
                excess -= 1

    return tuple(floored)
