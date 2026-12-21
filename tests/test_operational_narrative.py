"""Hermetic verification suite for Plain English Operational Narrative.

Verifies the structural completeness, Mermaid diagram syntax integrity, and domain
mathematical alignment of `docs/architecture/Powell_Section_1_8_Operational_Narrative.md`
and `KallistoOperationalFraming`.
"""

from __future__ import annotations

import re
from pathlib import Path

from kallisto_flash_pricing._kernels.core.bridging_framework import (
    MetricCategory,
    MetricEvaluationMode,
    MetricObjectiveType,
    PolicyClass,
    UncertaintyClass,
)
from kallisto_flash_pricing.core.domain import (
    FlashAllotmentTopology,
    KallistoOperationalFraming,
    ReferencePriceState,
    echelon_to_geodesic_index,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NARRATIVE_DOC_PATH = (
    REPO_ROOT / "docs" / "architecture" / "Powell_Section_1_8_Operational_Narrative.md"
)


def test_operational_narrative_document_exists_and_has_all_pillars() -> None:
    """Verify the Powell Section 1.8 Operational Narrative exists and covers all 8 sections."""
    assert NARRATIVE_DOC_PATH.exists(), f"Missing {NARRATIVE_DOC_PATH}"
    content = NARRATIVE_DOC_PATH.read_text(encoding="utf-8")
    assert len(content) > 10_000, "Operational narrative must be comprehensive (>10 KB)"

    required_headings = [
        "## 1. Scope, Operating Role & Legal Accounting Boundary",
        "## 2. Tripartite State Space Decomposition:",
        "## 3. Physical & Virtual Network Topology:",
        "## 4. Two-Timescale Operational Lifecycle:",
        "## 5. Taxonomy of Exogenous Shocks",
        "## 6. The Metric Pyramid & Primary Objective",
        "## 7. Policy Meta-Class Alignment:",
        "## 8. Eight Core Verification Invariants",
    ]
    for heading in required_headings:
        assert heading in content, f"Missing required architectural section: {heading}"

    required_domain_terms = [
        "FORM-01",
        "ASC 606",
        "ASC 330",
        "POOL_0_NATIONAL",
        "ZONE_1_NORTH_BEIJING",
        "ZONE_2_EAST_SHANGHAI",
        "ZONE_3_CENTRAL_WUHAN",
        "ZONE_4_SOUTH_SHENZHEN",
        "ZONE_5_WEST_CHENGDU",
        "compute_hamilton_water_filling",
        "MarkdownLadderCommitment",
        "ReferencePriceState",
        "ZoneAllotmentState",
        "2.25",
        "0.85",
    ]
    for term in required_domain_terms:
        assert term in content, f"Missing mandatory domain concept in narrative: {term}"


def test_operational_narrative_mermaid_diagrams_are_well_formed() -> None:
    """Verify all Mermaid diagrams in the narrative use supported types and quoted labels."""
    content = NARRATIVE_DOC_PATH.read_text(encoding="utf-8")
    mermaid_blocks = re.findall(r"```mermaid\n(.*?)```", content, flags=re.DOTALL)
    assert len(mermaid_blocks) >= 4, "Expected at least 4 Mermaid architectural diagrams"

    allowed_starts = ("flowchart ", "graph ", "sequenceDiagram", "stateDiagram")
    # Match unquoted square-bracket node labels like id[Label (with parens)]
    unquoted_bracket_with_parens = re.compile(
        r"\b[A-Za-z0-9_]+\[[^\"\n\]]*\([^\"\n\]]*\)[^\"\n\]]*\]"
    )

    quoted_segment = re.compile(r'"[^"]*"')
    for idx, block in enumerate(mermaid_blocks):
        stripped = block.strip()
        assert "'htmlLabels': false" in stripped, f"Mermaid block {idx} missing 'htmlLabels': false"
        assert "<br" not in stripped.lower(), f"Mermaid block {idx} contains <br> tag"
        assert "\\n" not in stripped, f"Mermaid block {idx} contains literal \\n"
        # Skip %%{init: ...}%% directive line when checking diagram header
        lines = [ln.strip() for ln in stripped.splitlines() if not ln.strip().startswith("%%")]
        header = lines[0] if lines else "<empty>"
        assert lines and lines[0].startswith(allowed_starts), (
            f"Mermaid block {idx} uses unsupported diagram header: {header}"
        )
        bad_matches = unquoted_bracket_with_parens.findall(stripped)
        assert not bad_matches, (
            f"Mermaid block {idx} has unquoted parentheses inside [...] labels: {bad_matches}"
        )
        for line in lines:
            cleaned = quoted_segment.sub("", line)
            assert "&" not in cleaned, f"Mermaid block {idx} has bare '&' outside quotes: {line}"


def test_executable_operational_framing_matches_domain_contracts() -> None:
    """Verify KallistoOperationalFraming aligns with bridging_framework and Topology."""
    framing = KallistoOperationalFraming.create_canonical_framing()
    topology = FlashAllotmentTopology.create_canonical_topology()

    assert framing.formulation_id == "FORM-01"
    assert framing.legal_accounting_role == "GAAP_ASC_606_PRINCIPAL"
    assert framing.campaign_horizon_hours == 24
    assert framing.hero_sku_count == 20

    # Verify topological node counts match FlashAllotmentTopology
    virtual_pools = [n for n in topology.nodes if n.is_virtual_pool]
    regional_zones = [n for n in topology.nodes if not n.is_virtual_pool]
    assert len(virtual_pools) == framing.virtual_pool_nodes == 1
    assert len(regional_zones) == framing.regional_zone_nodes == 5
    assert echelon_to_geodesic_index(0) == echelon_to_geodesic_index(3) == 2
    assert topology.get_distance(0, 3) == 0.0

    # Verify behavioral reference-price parameters match ReferencePriceState defaults
    ref_state = ReferencePriceState(
        sku_id="SKU_01",
        macro_hour=0,
        reference_price=100.0,
        base_price=100.0,
    )
    assert ref_state.smoothing_factor == framing.reference_price_smoothing_eta == 0.85
    sticker_shock = ref_state.compute_perceived_gain_loss(
        offered_price=110.0,
        loss_aversion_lambda=framing.prospect_theory_loss_lambda,
    )
    assert abs(sticker_shock - (-22.5)) < 1e-9

    # Verify Metric Pyramid hierarchy
    apex = framing.metric_pyramid
    assert apex.category == MetricCategory.FINANCIAL
    assert apex.mode == MetricEvaluationMode.AVERAGE_PERFORMANCE
    assert apex.objective_type == MetricObjectiveType.MAXIMIZE
    assert apex.weight == 1.0
    assert apex.sub_metrics is not None and len(apex.sub_metrics) == 1

    tail_risk = apex.sub_metrics[0]
    assert tail_risk.mode == MetricEvaluationMode.RISK_METRIC
    assert tail_risk.objective_type == MetricObjectiveType.UPPER_LIMIT
    assert tail_risk.sub_metrics is not None and len(tail_risk.sub_metrics) == 4
    guardrail_weights_sum = sum(g.weight for g in tail_risk.sub_metrics)
    assert abs(guardrail_weights_sum - 1.0) < 1e-9

    # Verify all 4 Powell Policy Meta-Classes are registered
    assert framing.policy_meta_classes == (
        PolicyClass.PFA,
        PolicyClass.CFA,
        PolicyClass.VFA,
        PolicyClass.DLA,
    )
    assert UncertaintyClass.EXOGENOUS in framing.active_uncertainty_classes
    assert UncertaintyClass.INFERENTIAL in framing.active_uncertainty_classes
