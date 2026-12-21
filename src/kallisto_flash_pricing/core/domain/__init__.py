"""Pure core domain entities and mathematical invariants for Project Kallisto."""

from __future__ import annotations

from kallisto_flash_pricing.core.domain.allotment_domain import (
    AllotmentRebalancePlan,
    ZoneAllotmentState,
    compute_hamilton_water_filling,
)
from kallisto_flash_pricing.core.domain.operational_framing import (
    KallistoOperationalFraming,
    UncertaintyClassDescriptor,
)
from kallisto_flash_pricing.core.domain.order import (
    CompetitorPriceScrape,
    FlashSaleOrder,
    MarkdownTier,
    ParseError,
)
from kallisto_flash_pricing.core.domain.pricing_domain import (
    MarkdownLadderCommitment,
    MarkdownMonotonicityViolationError,
    ReferencePriceState,
)
from kallisto_flash_pricing.core.domain.topology import (
    FlashAllotmentTopology,
    FlashNode,
    echelon_to_geodesic_index,
)

__all__ = [
    "AllotmentRebalancePlan",
    "CompetitorPriceScrape",
    "FlashAllotmentTopology",
    "FlashNode",
    "FlashSaleOrder",
    "KallistoOperationalFraming",
    "MarkdownLadderCommitment",
    "MarkdownMonotonicityViolationError",
    "MarkdownTier",
    "ParseError",
    "ReferencePriceState",
    "UncertaintyClassDescriptor",
    "ZoneAllotmentState",
    "compute_hamilton_water_filling",
    "echelon_to_geodesic_index",
]
