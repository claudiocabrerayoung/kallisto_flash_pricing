"""Executable Powell Section 1.8 Operational Framing specification for Project Kallisto.

Codifies the Metric Pyramid, 12 Classes of Uncertainty mapping, Two-Timescale Lifecycle bounds,
and 4 Policy Meta-Classes using vendored ``_kernels.core.bridging_framework`` contracts.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses

from kallisto_flash_pricing._kernels.core.bridging_framework import (
    MetricCategory,
    MetricEvaluationMode,
    MetricNode,
    MetricObjectiveType,
    PolicyClass,
    UncertaintyClass,
)
from kallisto_flash_pricing._kernels.core.decision_factory_protocol import (
    FrameAuditReport,
    FramingVariableBox,
    MethodNeutralFrameValidator,
    VariableBoxEntry,
)
from kallisto_flash_pricing._kernels.core.framing import (
    DecisionFramingContract,
    UncertaintyClassification,
)


@dataclasses.dataclass(frozen=True, slots=True)
class UncertaintyClassDescriptor:
    """Immutable domain descriptor mapping an uncertainty class to its UMF manifestation."""

    uncertainty_class: UncertaintyClass
    mathematical_symbol: str
    umf_boundary_impact: str
    domain_manifestation: str
    mitigation_strategy: str


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoOperationalFraming:
    """Immutable Powell Section 1.8 Operational Framing specification for FORM-01."""

    formulation_id: str
    legal_accounting_role: str
    campaign_horizon_hours: int
    hero_sku_count: int
    virtual_pool_nodes: int
    regional_zone_nodes: int
    reference_price_smoothing_eta: float
    prospect_theory_loss_lambda: float
    max_unsold_overhang_ratio_p95: float
    min_sell_through_efficiency: float
    max_reference_price_erosion: float
    min_censored_probing_coverage: float
    max_checkout_latency_p99_us: int
    metric_pyramid: MetricNode
    active_uncertainty_classes: tuple[UncertaintyClass, ...]
    uncertainty_descriptors: tuple[UncertaintyClassDescriptor, ...]
    policy_meta_classes: tuple[PolicyClass, ...]

    @classmethod
    def create_canonical_framing(cls) -> KallistoOperationalFraming:
        """Construct the canonical operational framing for kallisto_flash_pricing."""
        guardrail_sell_through = MetricNode(
            name="Campaign Sell-Through Efficiency (>= 96.0%)",
            category=MetricCategory.EFFECTIVENESS,
            mode=MetricEvaluationMode.AVERAGE_PERFORMANCE,
            objective_type=MetricObjectiveType.LOWER_LIMIT,
            weight=0.25,
        )
        guardrail_brand_equity = MetricNode(
            name="Brand Reference-Price Erosion (<= 18.0%)",
            category=MetricCategory.BEHAVIOR,
            mode=MetricEvaluationMode.RISK_METRIC,
            objective_type=MetricObjectiveType.UPPER_LIMIT,
            weight=0.25,
        )
        guardrail_probing = MetricNode(
            name="Stockout-Censored Elasticity Probing Coverage (>= 90.0%)",
            category=MetricCategory.ESTIMATION,
            mode=MetricEvaluationMode.AVERAGE_PERFORMANCE,
            objective_type=MetricObjectiveType.LOWER_LIMIT,
            weight=0.25,
        )
        guardrail_latency = MetricNode(
            name="Micro-Step Checkout Saga p99 Latency (<= 1500 us)",
            category=MetricCategory.SERVICE_PERFORMANCE,
            mode=MetricEvaluationMode.RISK_METRIC,
            objective_type=MetricObjectiveType.UPPER_LIMIT,
            weight=0.25,
        )

        primary_tail_risk = MetricNode(
            name="p95 Terminal Unsold Inventory Overhang Ratio (<= 4.0%)",
            category=MetricCategory.FINANCIAL,
            mode=MetricEvaluationMode.RISK_METRIC,
            objective_type=MetricObjectiveType.UPPER_LIMIT,
            weight=1.0,
            sub_metrics=[
                guardrail_sell_through,
                guardrail_brand_equity,
                guardrail_probing,
                guardrail_latency,
            ],
        )

        apex_metric = MetricNode(
            name="Expected 24-Hour GAAP ASC 606 / ASC 330 Net Contribution Margin",
            category=MetricCategory.FINANCIAL,
            mode=MetricEvaluationMode.AVERAGE_PERFORMANCE,
            objective_type=MetricObjectiveType.MAXIMIZE,
            weight=1.0,
            sub_metrics=[primary_tail_risk],
        )

        # 12 Canonical Classes of Uncertainty (Powell Chapter 5)
        descriptors = (
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.EXOGENOUS,
                mathematical_symbol="W_{t,tau+1} = (N_t, q, xi^{buy}, p^{comp}, xi^{pool})",
                umf_boundary_impact="Enters S_{t,tau+1} = S^M(S, x, W) after x is committed",
                domain_manifestation=(
                    "Customer arrivals, order quantities, competitor markdowns, "
                    "and fallback acceptance."
                ),
                mitigation_strategy=(
                    "State-space innovation modeling driving belief updating "
                    "and stochastic policies."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.OBSERVATIONAL,
                mathematical_symbol="tilde{S}_{t,tau} = S_{t,tau} + epsilon^{obs}",
                umf_boundary_impact=(
                    "Corrupts measurements of customer location and competitor scrape prices"
                ),
                domain_manifestation=(
                    "GPS coordinate jitter, postal prefix tampering, and noisy scrape "
                    "confidence scores."
                ),
                mitigation_strategy=(
                    "Alexis King perimeter sanitization and confidence-weighted price filtering."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.PROGNOSTIC,
                mathematical_symbol="hat{W}_{t+h|t} - W_{t+h}",
                umf_boundary_impact="Forecast errors across remaining flash hours (H - t)",
                domain_manifestation=(
                    "Errors in diurnal demand shopping waves and countdown urgency curves."
                ),
                mitigation_strategy=(
                    "Durbin-Koopman Kalman Dynamic Factor Model decomposing diurnal "
                    "and countdown factors."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.INFERENTIAL,
                mathematical_symbol="Sigma_{B,t} in B_t",
                umf_boundary_impact="Epistemic covariance in latent parameter estimates",
                domain_manifestation=(
                    "Uncertainty over price elasticity beta_i under stockout censorship "
                    "and viral multipliers."
                ),
                mitigation_strategy=(
                    "Settles Tobit censored survival regression and Chopin SMC particle filtering."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.EXPERIMENTAL,
                mathematical_symbol="theta in Theta_{CFA}",
                umf_boundary_impact="Active learning over policy parameterization",
                domain_manifestation=(
                    "Price-margin exploration vs. exploitation trade-offs under censored demand."
                ),
                mitigation_strategy=(
                    "Huan-Jagalur-Marzouk BOED maximizing Expected Information Gain."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.MODEL,
                mathematical_symbol="Delta S^M, Delta C(S,x)",
                umf_boundary_impact=(
                    "Structural gap between mathematical model and real customer behavior"
                ),
                domain_manifestation=(
                    "Log-linear price-response approximation error and discrete markdown "
                    "tier quantization."
                ),
                mitigation_strategy=(
                    "BOED-tuned CFA safety buffers theta* and Kahneman-Tversky reference pricing."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.TRANSITIONAL,
                mathematical_symbol="delta^{shrink}_{z,i}, tau_{lease}",
                umf_boundary_impact="Stochastic inventory loss during state evolution",
                domain_manifestation=(
                    "Warehouse picking breakage, parcel transit loss, and soft-hold "
                    "lease expiration."
                ),
                mitigation_strategy=(
                    "Explicit warehouse shrinkage accounting and deterministic lease "
                    "timeout rollbacks."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.IMPLEMENTATION,
                mathematical_symbol="tilde{x}_{t,tau} - x^*_{t,tau}",
                umf_boundary_impact=(
                    "Divergence between algorithmic decision and real-time execution"
                ),
                domain_manifestation=(
                    "Micro-step checkout latency budget overrun (>1500 us) or pick-slot "
                    "queuing delays."
                ),
                mitigation_strategy=(
                    "SRE SLO latency guardrail (p99 <= 1500 us) and sharded OCC lock-free "
                    "concurrency."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.COMMUNICATION,
                mathematical_symbol="tau^{sync}_{ledger}",
                umf_boundary_impact=(
                    "Network partitioning between edge zones and central analytical spine"
                ),
                domain_manifestation=(
                    "Replication lag between edge fulfillment nodes and DuckDB; webhook delays."
                ),
                mitigation_strategy=(
                    "Offline-capable local soft-hold queues and idempotent SHA-256 ledger chaining."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.ALGORITHMIC,
                mathematical_symbol="epsilon_{water}, ESS",
                umf_boundary_impact="Degeneracy in rationing ties and particle cloud collapse",
                domain_manifestation=(
                    "Degenerate water-filling breakpoints, or SMC particle collapse (ESS < M/2)."
                ),
                mitigation_strategy=(
                    "Hamilton largest-remainder tie-breaking and systematic resampling."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.GOAL,
                mathematical_symbol="w_M(t)",
                umf_boundary_impact="Mid-campaign shift in corporate trade-off weights",
                domain_manifestation=(
                    "Strategic shift from margin maximization to aggressive terminal "
                    "inventory clearance."
                ),
                mitigation_strategy=(
                    "Dynamic Metric Pyramid re-weighting preserving physical mass "
                    "conservation constraints."
                ),
            ),
            UncertaintyClassDescriptor(
                uncertainty_class=UncertaintyClass.ENVIRONMENTAL,
                mathematical_symbol="W^{macro}_t",
                umf_boundary_impact="Macroscopic external regime shifts",
                domain_manifestation=(
                    "Platform traffic surges from viral events, competitor blitzes, "
                    "or blizzard hub shutdowns."
                ),
                mitigation_strategy=(
                    "Wasserstein distribution-shift drift detectors and multi-scenario "
                    "chaos verification."
                ),
            ),
        )

        all_uncertainty_classes = tuple(d.uncertainty_class for d in descriptors)

        return cls(
            formulation_id="FORM-01",
            legal_accounting_role="GAAP_ASC_606_PRINCIPAL",
            campaign_horizon_hours=24,
            hero_sku_count=20,
            virtual_pool_nodes=1,
            regional_zone_nodes=5,
            reference_price_smoothing_eta=0.85,
            prospect_theory_loss_lambda=2.25,
            max_unsold_overhang_ratio_p95=0.04,
            min_sell_through_efficiency=0.96,
            max_reference_price_erosion=0.18,
            min_censored_probing_coverage=0.90,
            max_checkout_latency_p99_us=1500,
            metric_pyramid=apex_metric,
            active_uncertainty_classes=all_uncertainty_classes,
            uncertainty_descriptors=descriptors,
            policy_meta_classes=(
                PolicyClass.PFA,
                PolicyClass.CFA,
                PolicyClass.VFA,
                PolicyClass.DLA,
            ),
        )

    def to_framing_contract(self) -> DecisionFramingContract:
        """Export this framing into the validated DecisionFramingContract."""
        policy_map: dict[UncertaintyClass, PolicyClass] = {
            UncertaintyClass.EXOGENOUS: PolicyClass.DLA,
            UncertaintyClass.OBSERVATIONAL: PolicyClass.CFA,
            UncertaintyClass.PROGNOSTIC: PolicyClass.DLA,
            UncertaintyClass.INFERENTIAL: PolicyClass.VFA,
            UncertaintyClass.EXPERIMENTAL: PolicyClass.CFA,
            UncertaintyClass.MODEL: PolicyClass.CFA,
            UncertaintyClass.TRANSITIONAL: PolicyClass.VFA,
            UncertaintyClass.IMPLEMENTATION: PolicyClass.PFA,
            UncertaintyClass.COMMUNICATION: PolicyClass.PFA,
            UncertaintyClass.ALGORITHMIC: PolicyClass.VFA,
            UncertaintyClass.GOAL: PolicyClass.CFA,
            UncertaintyClass.ENVIRONMENTAL: PolicyClass.DLA,
        }
        classifications = tuple(
            UncertaintyClassification(
                uncertainty_class=desc.uncertainty_class,
                domain_symbol=desc.mathematical_symbol,
                echelon_scope="Pool0+Zones1..5 (20 Hero SKUs, 24h)",
                stochastic_model=desc.umf_boundary_impact,
                mitigation_policy_class=policy_map[desc.uncertainty_class],
                invariant_guard_id=f"INV-{idx:02d}",
                description=f"{desc.domain_manifestation} Mitigation: {desc.mitigation_strategy}",
            )
            for idx, desc in enumerate(self.uncertainty_descriptors, start=1)
        )
        contract = DecisionFramingContract(
            system_id=f"kallisto_flash_pricing:{self.formulation_id}",
            domain_name="E-Commerce Flash-Sale Markdown & Allotment Optimization",
            metric_nodes=(self.metric_pyramid,),
            uncertainty_classifications=classifications,
            policy_classes_supported=self.policy_meta_classes,
            governing_invariant_ids=tuple(f"INV-{i:02d}" for i in range(1, 17)),
        )
        if not contract.verify_completeness():
            raise ValueError("DecisionFramingContract failed completeness verification")
        return contract

    def audit_method_neutral_frame(self) -> FrameAuditReport:
        """Audit FORM-01 against the five-box UMF taxonomy and 6 common framing failures."""
        # Deliberately method-neutral: names business decisions & economics, zero solver lenses.
        statement = (
            "Hourly markdown tier and regional allotment rationing across one central pool "
            "and five forward zones over a 24-hour flash campaign to maximize net contribution "
            "after product cost, fulfillment fees, hourly holding, and terminal overhang loss, "
            "subject to non-increasing prices and brand reference-price protection."
        )
        entries = (
            VariableBoxEntry(
                name="hourly_markdown_tier_and_rebalance_qty",
                box=FramingVariableBox.DECISION_NOW,
                can_change_this_period=True,
            ),
            VariableBoxEntry(
                name="on_hand_pool_and_in_transit_pipeline_stock",
                box=FramingVariableBox.KNOWN_STATE,
                known_exactly_now=True,
            ),
            VariableBoxEntry(
                name="reference_price_anchor_and_diurnal_forecast",
                box=FramingVariableBox.KNOWN_STATE,
                known_exactly_now=True,
            ),
            VariableBoxEntry(
                name="price_elasticity_and_forecast_error_distribution",
                box=FramingVariableBox.BELIEF_STATE,
                known_only_as_distribution=True,
            ),
            VariableBoxEntry(
                name="realized_customer_arrivals_and_rival_prices",
                box=FramingVariableBox.EXOGENOUS_LATER,
                observed_only_after_decision=True,
            ),
            VariableBoxEntry(
                name="carrier_fill_rate_and_pool_fallback_receipt",
                box=FramingVariableBox.EXOGENOUS_LATER,
                observed_only_after_decision=True,
            ),
            VariableBoxEntry(
                name="mass_conservation_and_asc606_cost_ledger",
                box=FramingVariableBox.SYSTEM_MODEL,
                governs_system_evolution=True,
            ),
        )
        return MethodNeutralFrameValidator.audit_frame(
            statement,
            entries,
            requires_pipeline_state=True,
            requires_stochastic_lead_time=True,
            simulator_independent_of_policy=True,
        )
