"""Hermetic verification suite for The 3 Core Framing Questions.

Verifies the structural completeness, Mermaid diagram syntax integrity, and domain
mathematical alignment of `docs/architecture/Powell_Section_1_8_Framing_Questions.md`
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
    KallistoOperationalFraming,
    UncertaintyClassDescriptor,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAMING_DOC_PATH = REPO_ROOT / "docs" / "architecture" / "Powell_Section_1_8_Framing_Questions.md"


def test_framing_questions_document_exists_and_covers_all_dimensions() -> None:
    """Verify Powell Section 1.8 Framing Questions doc exists and contains all required sections."""
    assert FRAMING_DOC_PATH.exists(), f"Missing {FRAMING_DOC_PATH}"
    content = FRAMING_DOC_PATH.read_text(encoding="utf-8")
    assert len(content) > 12_000, "Framing questions document must be comprehensive (>12 KB)"

    required_headings = [
        "## 1. Executive Synthesis: From Operational Reality to the UMF 5-Tuple",
        "## 2. Framing Question 1: The Core Decisions",
        "## 3. Framing Question 2: The 12 Canonical Classes of Uncertainty",
        "## 4. Framing Question 3: The Hierarchical Metric Pyramid",
        "## 5. Synthesis: Mapping the 3 Framing Questions to Powell's 5 Canonical Elements",
        "## 6. Architectural Boundary & Governance Guarantees",
    ]
    for heading in required_headings:
        assert heading in content, f"Missing required architectural section: {heading}"

    # Verify all 12 classes of uncertainty are present
    all_12_classes = [
        "EXOGENOUS",
        "OBSERVATIONAL",
        "PROGNOSTIC",
        "INFERENTIAL",
        "EXPERIMENTAL",
        "MODEL",
        "TRANSITIONAL",
        "IMPLEMENTATION",
        "COMMUNICATION",
        "ALGORITHMIC",
        "GOAL",
        "ENVIRONMENTAL",
    ]
    for uc in all_12_classes:
        assert uc in content, f"Missing UncertaintyClass in framing questions doc: {uc}"

    # Verify decision variable notation
    decision_symbols = [
        "d_{t,i}",
        "p_{t,i}",
        "r_{t+1,i}",
        "A_{t,z,i}",
        "u_{t,n}",
        "x^{\\text{hold}}",
        "x^{\\text{rollback}}",
        "F_{t,n,i}",
    ]
    for sym in decision_symbols:
        assert sym in content, f"Missing decision variable symbol: {sym}"

    # Verify Metric Pyramid requirements
    metric_terms = [
        "GAAP ASC 606",
        "ASC 330",
        "Net Contribution Margin",
        "0.04",
        "0.96",
        "0.18",
        "0.90",
        "1,500",
    ]
    for term in metric_terms:
        assert term in content, f"Missing metric pyramid term: {term}"


def test_framing_questions_mermaid_diagrams_are_well_formed() -> None:
    """Verify all Mermaid diagrams in framing questions doc use valid syntax and quoted labels."""
    content = FRAMING_DOC_PATH.read_text(encoding="utf-8")
    mermaid_blocks = re.findall(r"```mermaid\n(.*?)```", content, flags=re.DOTALL)
    assert len(mermaid_blocks) >= 4, "Expected at least 4 Mermaid architectural diagrams"

    allowed_starts = ("flowchart ", "graph ", "sequenceDiagram", "stateDiagram")
    unquoted_bracket_with_parens = re.compile(
        r"\b[A-Za-z0-9_]+\[[^\"\n\]]*\([^\"\n\]]*\)[^\"\n\]]*\]"
    )

    quoted_segment = re.compile(r'"[^"]*"')
    for idx, block in enumerate(mermaid_blocks):
        stripped = block.strip()
        assert "'htmlLabels': false" in stripped, f"Mermaid block {idx} missing 'htmlLabels': false"
        assert "<br" not in stripped.lower(), f"Mermaid block {idx} contains <br> tag"
        assert "\\n" not in stripped, f"Mermaid block {idx} contains literal \\n"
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


def test_operational_framing_maps_all_12_uncertainty_classes() -> None:
    """Verify KallistoOperationalFraming exhaustively maps all 12 classes of uncertainty."""
    framing = KallistoOperationalFraming.create_canonical_framing()

    assert len(framing.active_uncertainty_classes) == 12
    assert len(framing.uncertainty_descriptors) == 12

    mapped_classes = {d.uncertainty_class for d in framing.uncertainty_descriptors}
    for uc in UncertaintyClass:
        assert uc in mapped_classes, f"UncertaintyClass {uc} not mapped in descriptors"
        assert uc in framing.active_uncertainty_classes, f"{uc} not in active_uncertainty_classes"

    for d in framing.uncertainty_descriptors:
        assert isinstance(d, UncertaintyClassDescriptor)
        assert len(d.mathematical_symbol) > 0
        assert len(d.umf_boundary_impact) > 0
        assert len(d.domain_manifestation) > 0
        assert len(d.mitigation_strategy) > 0


def test_operational_framing_metric_pyramid_invariants() -> None:
    """Verify Metric Pyramid conforms to Powell Bridging Chapter 3 standards."""
    framing = KallistoOperationalFraming.create_canonical_framing()
    apex = framing.metric_pyramid

    assert apex.name == "Expected 24-Hour GAAP ASC 606 / ASC 330 Net Contribution Margin"
    assert apex.category == MetricCategory.FINANCIAL
    assert apex.mode == MetricEvaluationMode.AVERAGE_PERFORMANCE
    assert apex.objective_type == MetricObjectiveType.MAXIMIZE
    assert apex.weight == 1.0

    assert apex.sub_metrics is not None
    tail_risk = apex.sub_metrics[0]
    assert tail_risk.name == "p95 Terminal Unsold Inventory Overhang Ratio (<= 4.0%)"
    assert tail_risk.category == MetricCategory.FINANCIAL
    assert tail_risk.mode == MetricEvaluationMode.RISK_METRIC
    assert tail_risk.objective_type == MetricObjectiveType.UPPER_LIMIT
    assert tail_risk.weight == 1.0

    assert tail_risk.sub_metrics is not None and len(tail_risk.sub_metrics) == 4
    guardrail_names = [g.name for g in tail_risk.sub_metrics]
    assert any("Sell-Through" in name for name in guardrail_names)
    assert any("Reference-Price" in name for name in guardrail_names)
    assert any("Elasticity Probing" in name for name in guardrail_names)
    assert any("Latency" in name for name in guardrail_names)

    # Verify all 4 Powell Policy Meta-Classes
    assert framing.policy_meta_classes == (
        PolicyClass.PFA,
        PolicyClass.CFA,
        PolicyClass.VFA,
        PolicyClass.DLA,
    )
