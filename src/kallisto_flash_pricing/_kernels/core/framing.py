"""
Warren B. Powell Section 1.8 Framing Protocol & Decision Framing Contracts.

Theoretical Foundations:
------------------------
1. Powell, W. B. (2022).
   "Reinforcement Learning and Stochastic Optimization: A Unified Framework for Sequential Decisions."
   John Wiley & Sons. (Chapter 9 & Section 1.8).
2. Powell, W. B. (2026).
   "Bridging Decision Problems: Volume I - Framing Sequential Decision Problems."
   Chapters 3 (Performance Metrics), 4 (Policy Meta-Classes), and 5 (The 12 Classes of Uncertainty).

Architectural Purpose:
----------------------
Unifies the Metric Pyramid (`metrics.py`) and Bridging Framework (`bridging_framework.py`)
into a strictly typed `DecisionFramingContract` and `UncertaintyClassification` registry for
domain orchestrators executing Section 1.8 linguistic and mathematical framing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kallisto_flash_pricing._kernels.core.bridging_framework import (
    MetricCategory,
    MetricEvaluationMode,
    MetricNode,
    MetricObjectiveType,
    PolicyClass,
    UncertaintyClass,
)
from kallisto_flash_pricing._kernels.core.metrics import (
    MetricPyramid,
    ObjectiveType,
    PerformanceMetric,
    RiskFormulation,
)


@dataclass(frozen=True)
class UncertaintyClassification:
    """
    Formal classification of a domain uncertainty source into one of Warren Powell's
    12 Classes of Uncertainty (Bridging Decision Problems, Chapter 5).

    Attributes:
        uncertainty_class: Canonical Powell UncertaintyClass enum member.
        domain_symbol: Mathematical symbol in the domain exogenous/epistemic space.
        echelon_scope: Supply chain echelon or subsystem affected.
        stochastic_model: Mathematical model governing the uncertainty (e.g., SMC, Poisson SSM).
        mitigation_policy_class: Primary Powell PolicyClass mitigating this uncertainty.
        invariant_guard_id: System invariant ID guarding against tail breaches.
        description: Plain-English operational explanation.
    """

    uncertainty_class: UncertaintyClass
    domain_symbol: str
    echelon_scope: str
    stochastic_model: str
    mitigation_policy_class: PolicyClass
    invariant_guard_id: str
    description: str


@dataclass(frozen=True)
class DecisionFramingContract:
    """
    Complete Warren B. Powell Section 1.8 Framing Contract binding a sequential decision
    system's linguistic narrative, 5-tier Metric Pyramid, multi-timescale
    decision space, and 12 Uncertainty Classes.

    Attributes:
        system_id: Canonical repository / orchestrator identifier.
        domain_name: Problem domain description.
        metric_nodes: Ordered tuple of MetricNode tiers from top financial to operational.
        uncertainty_classifications: Tuple of all 12 classified uncertainty sources.
        policy_classes_supported: Tuple of PolicyClass meta-classes implemented.
        governing_invariant_ids: Tuple of system invariant IDs enforced across the system.
    """

    system_id: str
    domain_name: str
    metric_nodes: tuple[MetricNode, ...]
    uncertainty_classifications: tuple[UncertaintyClassification, ...]
    policy_classes_supported: tuple[PolicyClass, ...]
    governing_invariant_ids: tuple[str, ...]

    def verify_completeness(self) -> bool:
        """
        Verifies that all 12 Powell Uncertainty Classes and all 4 primary Policy
        Meta-Classes (PFA, CFA, VFA, DLA) are represented in the framing contract.
        """
        covered_uncertainties = {u.uncertainty_class for u in self.uncertainty_classifications}
        all_twelve = set(UncertaintyClass)
        if covered_uncertainties != all_twelve:
            missing = all_twelve - covered_uncertainties
            raise ValueError(f"DecisionFramingContract missing UncertaintyClasses: {missing}")

        required_policies = {
            PolicyClass.PFA,
            PolicyClass.CFA,
            PolicyClass.VFA,
            PolicyClass.DLA,
        }
        if not required_policies.issubset(set(self.policy_classes_supported)):
            missing_pol = required_policies - set(self.policy_classes_supported)
            raise ValueError(f"DecisionFramingContract missing PolicyClasses: {missing_pol}")

        if len(self.metric_nodes) == 0:
            raise ValueError("DecisionFramingContract must define at least one MetricNode.")

        return True

    def to_dict(self) -> dict[str, Any]:
        """Serializes the framing contract into a deterministic dictionary for JSON fixtures."""
        return {
            "system_id": self.system_id,
            "domain_name": self.domain_name,
            "metric_nodes": [
                {
                    "name": node.name,
                    "category": node.category.name,
                    "mode": node.mode.name,
                    "objective_type": node.objective_type.name,
                    "weight": node.weight,
                }
                for node in self.metric_nodes
            ],
            "uncertainty_classifications": [
                {
                    "uncertainty_class": u.uncertainty_class.name,
                    "powell_definition": u.uncertainty_class.value,
                    "domain_symbol": u.domain_symbol,
                    "echelon_scope": u.echelon_scope,
                    "stochastic_model": u.stochastic_model,
                    "mitigation_policy_class": u.mitigation_policy_class.name,
                    "invariant_guard_id": u.invariant_guard_id,
                    "description": u.description,
                }
                for u in self.uncertainty_classifications
            ],
            "policy_classes_supported": [p.name for p in self.policy_classes_supported],
            "governing_invariant_ids": list(self.governing_invariant_ids),
        }


__all__ = [
    "DecisionFramingContract",
    "MetricCategory",
    "MetricEvaluationMode",
    "MetricNode",
    "MetricObjectiveType",
    "MetricPyramid",
    "ObjectiveType",
    "PerformanceMetric",
    "PolicyClass",
    "RiskFormulation",
    "UncertaintyClass",
    "UncertaintyClassification",
]
