"""Domain entities and value objects for flash-sale markdown ladder commitments
and behavioral reference pricing.

Implements Daniel Kahneman & Amos Tversky (1979) Prospect Theory loss-aversion principles
and Robert L. Phillips (2021) monotonic markdown trajectory constraints.
Adds competitor/market-anchored reference price evolution so the
asymmetric loss-aversion kink (lambda_loss = 2.25) activates under rival flash undercuts
even while preserving strict monotonic markdown discipline.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
import math

from kallisto_flash_pricing.core.domain.constants import DEFAULT_TARIFF_SCHEDULE
from kallisto_flash_pricing.core.domain.order import MarkdownTier


class MarkdownMonotonicityViolationError(ValueError):
    """Raised when a proposed markdown ladder violates monotonicity d_t >= d_{t-1}."""


@dataclasses.dataclass(frozen=True, slots=True)
class ReferencePriceState:
    """Immutable representation of customer behavioral reference price anchors r_{t,i}.

    Evolves via exponential smoothing memory:
    - Pure own-price mode: r_{t+1,i} = eta * r_{t,i} + (1 - eta) * p_{t,i}
    - Market-anchored mode:
        w_eff = competitor_weight * competitor_confidence
        p_mkt = (1 - w_eff) * p_{t,i} + w_eff * p^{comp}_{t,i}
        r_{t+1,i} = eta * r_{t,i} + (1 - eta) * p_mkt
    """

    sku_id: str
    macro_hour: int
    reference_price: float
    base_price: float
    smoothing_factor: float = DEFAULT_TARIFF_SCHEDULE.reference_smoothing_eta

    def __post_init__(self) -> None:
        """Validate physical finiteness and anchor bounds."""
        if not self.sku_id or not self.sku_id.strip():
            raise ValueError("sku_id cannot be blank")
        if isinstance(self.macro_hour, bool) or not (0 <= self.macro_hour <= 24):
            raise ValueError(f"macro_hour must be in [0, 24], got {self.macro_hour!r}")
        for name, val in (
            ("reference_price", self.reference_price),
            ("base_price", self.base_price),
            ("smoothing_factor", self.smoothing_factor),
        ):
            if isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite real number, got {val!r}")
        if self.reference_price <= 0.0:
            raise ValueError(f"reference_price must be > 0.0, got {self.reference_price}")
        if self.base_price <= 0.0:
            raise ValueError(f"base_price must be > 0.0, got {self.base_price}")
        if not (0.0 < self.smoothing_factor <= 1.0):
            raise ValueError(f"smoothing_factor must be in (0.0, 1.0], got {self.smoothing_factor}")

    def update_with_price(self, effective_price: float, next_hour: int) -> ReferencePriceState:
        """Compute the next reference price state after observing an hourly own-price."""
        if isinstance(effective_price, bool) or not math.isfinite(effective_price):
            raise ValueError(f"effective_price must be finite, got {effective_price!r}")
        if effective_price <= 0.0:
            raise ValueError(f"effective_price must be > 0.0, got {effective_price}")
        next_ref = round(
            self.smoothing_factor * self.reference_price
            + (1.0 - self.smoothing_factor) * effective_price,
            2,
        )
        return ReferencePriceState(
            sku_id=self.sku_id,
            macro_hour=next_hour,
            reference_price=next_ref,
            base_price=self.base_price,
            smoothing_factor=self.smoothing_factor,
        )

    def update_with_market_observation(
        self,
        effective_price: float,
        next_hour: int,
        competitor_price: float | None = None,
        competitor_weight: float = DEFAULT_TARIFF_SCHEDULE.competitor_anchor_weight,
        competitor_confidence: float = 1.0,
    ) -> ReferencePriceState:
        """Update anchor using own price blended with rival flash undercut."""
        if isinstance(effective_price, bool) or not math.isfinite(effective_price):
            raise ValueError(f"effective_price must be finite, got {effective_price!r}")
        if effective_price <= 0.0:
            raise ValueError(f"effective_price must be > 0.0, got {effective_price}")
        if not (0.0 <= competitor_weight <= 1.0) or not math.isfinite(competitor_weight):
            raise ValueError("competitor_weight must be in [0.0, 1.0]")
        if not (0.0 < competitor_confidence <= 1.0) or not math.isfinite(competitor_confidence):
            raise ValueError("competitor_confidence must be in (0.0, 1.0]")

        if competitor_price is None:
            market_anchor = effective_price
        else:
            if isinstance(competitor_price, bool) or not math.isfinite(competitor_price):
                raise ValueError(f"competitor_price must be finite, got {competitor_price!r}")
            if competitor_price <= 0.0:
                raise ValueError(f"competitor_price must be > 0.0, got {competitor_price}")
            w_eff = competitor_weight * competitor_confidence
            market_anchor = (1.0 - w_eff) * effective_price + w_eff * competitor_price

        next_ref = round(
            self.smoothing_factor * self.reference_price
            + (1.0 - self.smoothing_factor) * market_anchor,
            2,
        )
        return ReferencePriceState(
            sku_id=self.sku_id,
            macro_hour=next_hour,
            reference_price=max(0.01, next_ref),
            base_price=self.base_price,
            smoothing_factor=self.smoothing_factor,
        )

    def compute_perceived_gain_loss(
        self,
        offered_price: float,
        loss_aversion_lambda: float = DEFAULT_TARIFF_SCHEDULE.prospect_loss_lambda,
    ) -> float:
        """Evaluate asymmetric Prospect-Theory perceived gain/loss.

        Gain (bargain): offered_price <= reference_price -> +(reference_price - offered_price)
        Loss (sticker shock):
            offered_price > reference_price -> -lambda * (offered_price - reference_price)
        """
        if isinstance(offered_price, bool) or not math.isfinite(offered_price):
            raise ValueError(f"offered_price must be finite, got {offered_price!r}")
        if isinstance(loss_aversion_lambda, bool) or not math.isfinite(loss_aversion_lambda):
            raise ValueError(f"loss_aversion_lambda must be finite, got {loss_aversion_lambda!r}")
        if offered_price <= self.reference_price:
            return self.reference_price - offered_price
        return -loss_aversion_lambda * (offered_price - self.reference_price)


@dataclasses.dataclass(frozen=True, slots=True)
class MarkdownLadderCommitment:
    """Macro-epoch action committed at hourly boundary (t, tau=0).

    Enforces:
    1. Monotonicity: d_{t,i} >= d_{t-1,i}
    2. Bounded hourly drop: d_{t,i} - d_{t-1,i} <= Delta d_max (0.20)
    3. Maximum discount cap: d_{t,i} <= 0.40
    4. Exact price parity: effective_price ~= round(base_price * (1 - d_{t,i}), 2)
    """

    macro_hour: int
    sku_id: str
    previous_markdown: float
    committed_markdown: float
    effective_price: float
    base_price: float

    def __post_init__(self) -> None:
        """Enforce monotonic markdown and numeric invariants (INV-02)."""
        if isinstance(self.macro_hour, bool) or not (0 <= self.macro_hour <= 23):
            raise ValueError(f"macro_hour must be in [0, 23], got {self.macro_hour!r}")
        if not self.sku_id or not self.sku_id.strip():
            raise ValueError("sku_id cannot be blank")
        for name, val in (
            ("previous_markdown", self.previous_markdown),
            ("committed_markdown", self.committed_markdown),
            ("effective_price", self.effective_price),
            ("base_price", self.base_price),
        ):
            if isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite real number, got {val!r}")
        if self.base_price <= 0.0:
            raise ValueError(f"base_price must be > 0.0, got {self.base_price}")
        if self.effective_price <= 0.0:
            raise ValueError(f"effective_price must be > 0.0, got {self.effective_price}")

        # Ensure both markdown values belong to valid discrete tiers
        MarkdownTier.from_float(self.previous_markdown)
        tier = MarkdownTier.from_float(self.committed_markdown)

        if self.committed_markdown < self.previous_markdown - 1e-6:
            raise MarkdownMonotonicityViolationError(
                f"Markdown rollback rejected: committed {self.committed_markdown} "
                f"< previous {self.previous_markdown} for SKU {self.sku_id} "
                f"at hour {self.macro_hour}"
            )
        delta_d = self.committed_markdown - self.previous_markdown
        if delta_d > DEFAULT_TARIFF_SCHEDULE.max_hourly_markdown_step + 1e-5:
            raise MarkdownMonotonicityViolationError(
                f"Markdown step exceeds max allowed drop of "
                f"{DEFAULT_TARIFF_SCHEDULE.max_hourly_markdown_step:.2f}: delta={delta_d:.2f}"
            )
        expected_effective = round(self.base_price * (1.0 - tier.value), 2)
        if abs(self.effective_price - expected_effective) > 0.02:
            raise ValueError(
                f"effective_price {self.effective_price} does not match "
                f"base_price {self.base_price} with markdown {tier.value}"
            )
