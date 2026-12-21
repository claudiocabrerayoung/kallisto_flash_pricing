"""Application layer composition root and simulation fleet for Project Kallisto."""

from __future__ import annotations

from kallisto_flash_pricing.application.flash_campaign_orchestrator import (
    GateD30ReadinessReport,
    KallistoCampaignOrchestrator,
    KallistoClairvoyantOracle,
    KallistoGrandTournamentHarness,
    KallistoTournamentSummary,
    PolicyTournamentRow,
    build_default_hero_catalog,
    is_synthetic_dataset_label,
)

__all__ = [
    "GateD30ReadinessReport",
    "KallistoCampaignOrchestrator",
    "KallistoClairvoyantOracle",
    "KallistoGrandTournamentHarness",
    "KallistoTournamentSummary",
    "PolicyTournamentRow",
    "build_default_hero_catalog",
    "is_synthetic_dataset_label",
]
