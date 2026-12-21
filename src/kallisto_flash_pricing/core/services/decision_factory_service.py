"""Controlled CRN evaluation, parity-first simulator auditing, and demand de-censoring service.

Integrates vendored primitives from:
  - ``kallisto_flash_pricing._kernels.core.decision_factory_protocol``
  - ``kallisto_flash_pricing._kernels.domains.decision_factory_inventory``

Draws on Powell (2022) for the Universal Modeling Framework and four policy classes,
Tobin (1958) / Dempster, Laird, & Rubin (1977) for right-censored Tobit EM demand
recovery, and DeJans Jr. (2025, 2026) for parity-first simulator gating, MILP/LP-to-CFA
parameterization, and controlled CRN evaluation against tuned baselines. Enforces the
cost-minimization sign convention (``cost = -net_gaap_cny``). Zero external
infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

from kallisto_flash_pricing._kernels.core.bridging_framework import PolicyClass
from kallisto_flash_pricing._kernels.core.decision_factory_protocol import (
    ComplexityHierarchyVerdict,
    ExperimentLineageRecord,
    FrameAuditReport,
    HeldOutVaultReferee,
    HindsightGapReport,
    PairedComparisonResult,
    StressWorldRegretReport,
    TwoStageParityDiagnosis,
    TwoStageSimulatorParityAuditor,
    compute_hindsight_gap_closed,
    evaluate_out_of_model_stress_matrix,
    evaluate_paired_crn,
    verify_complexity_earns_place,
)
from kallisto_flash_pricing._kernels.domains.decision_factory_inventory import (
    estimate_uncensored_demand_moments,
)
from kallisto_flash_pricing.core.domain.operational_framing import KallistoOperationalFraming


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoEmpiricalCalibrationProfile:
    """Compact, Git-trackable empirical calibration profile (JD.com + FreshRetailNet-50K)."""

    dataset_label: str
    manifest_sha256: str
    sku_ids: tuple[str, ...]
    base_prices: dict[str, float]
    initial_pool_stock: dict[str, int]
    initial_zone_stock: dict[str, tuple[int, int, int, int, int]]
    hourly_diurnal_profile: tuple[float, ...]
    arrival_rates_by_zone_sku: dict[tuple[int, str], float]
    elasticity_by_sku: dict[str, float]
    fallback_beta_alpha: float
    fallback_beta_beta: float
    empirical_fallback_rate: float
    asc606_dispatch_rate: float
    tobit_uncensored_uplift_ratio: float
    empirical_stockout_rate: float
    jd_orders_raw: int
    jd_orders_principal_clean: int
    jd_orders_quarantined: int
    jd_campaign_days: int
    historical_daily_gross_rev_cny: tuple[float, ...]
    tobit_lognormal_uplift_ratio: float = 1.0
    volume_normalization_note: str = ""
    empirical_sku_daily_mean_units: dict[str, float] = dataclasses.field(default_factory=dict)
    empirical_5sku_scaled_daily_rev_cny: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize cleanly into JSON-safe dictionary (tuple keys encoded as 'z|sku')."""
        return {
            "dataset_label": self.dataset_label,
            "manifest_sha256": self.manifest_sha256,
            "sku_ids": list(self.sku_ids),
            "base_prices": dict(self.base_prices),
            "initial_pool_stock": dict(self.initial_pool_stock),
            "initial_zone_stock": {k: list(v) for k, v in self.initial_zone_stock.items()},
            "hourly_diurnal_profile": list(self.hourly_diurnal_profile),
            "arrival_rates_by_zone_sku": {
                f"{z}|{sku}": float(val) for (z, sku), val in self.arrival_rates_by_zone_sku.items()
            },
            "elasticity_by_sku": dict(self.elasticity_by_sku),
            "fallback_beta_alpha": float(self.fallback_beta_alpha),
            "fallback_beta_beta": float(self.fallback_beta_beta),
            "empirical_fallback_rate": float(self.empirical_fallback_rate),
            "asc606_dispatch_rate": float(self.asc606_dispatch_rate),
            "tobit_uncensored_uplift_ratio": float(self.tobit_uncensored_uplift_ratio),
            "tobit_lognormal_uplift_ratio": float(self.tobit_lognormal_uplift_ratio),
            "empirical_stockout_rate": float(self.empirical_stockout_rate),
            "jd_orders_raw": int(self.jd_orders_raw),
            "jd_orders_principal_clean": int(self.jd_orders_principal_clean),
            "jd_orders_quarantined": int(self.jd_orders_quarantined),
            "jd_campaign_days": int(self.jd_campaign_days),
            "historical_daily_gross_rev_cny": [
                float(v) for v in self.historical_daily_gross_rev_cny
            ],
            "volume_normalization_note": self.volume_normalization_note,
            "empirical_sku_daily_mean_units": {
                str(k): float(v) for k, v in self.empirical_sku_daily_mean_units.items()
            },
            "empirical_5sku_scaled_daily_rev_cny": [
                float(v) for v in self.empirical_5sku_scaled_daily_rev_cny
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KallistoEmpiricalCalibrationProfile:
        """Deserialize a calibration profile JSON payload with strict type conversion."""
        raw_zones = data["initial_zone_stock"]
        zone_stock: dict[str, tuple[int, int, int, int, int]] = {}
        for sku, vals in raw_zones.items():
            zone_stock[str(sku)] = (
                int(vals[0]),
                int(vals[1]),
                int(vals[2]),
                int(vals[3]),
                int(vals[4]),
            )

        raw_rates = data["arrival_rates_by_zone_sku"]
        arrival_rates: dict[tuple[int, str], float] = {}
        for key, val in raw_rates.items():
            z_str, sku_str = str(key).split("|", 1)
            arrival_rates[(int(z_str), sku_str)] = float(val)

        return cls(
            dataset_label=str(data["dataset_label"]),
            manifest_sha256=str(data["manifest_sha256"]),
            sku_ids=tuple(str(s) for s in data["sku_ids"]),
            base_prices={str(k): float(v) for k, v in data["base_prices"].items()},
            initial_pool_stock={str(k): int(v) for k, v in data["initial_pool_stock"].items()},
            initial_zone_stock=zone_stock,
            hourly_diurnal_profile=tuple(float(v) for v in data["hourly_diurnal_profile"]),
            arrival_rates_by_zone_sku=arrival_rates,
            elasticity_by_sku={str(k): float(v) for k, v in data["elasticity_by_sku"].items()},
            fallback_beta_alpha=float(data["fallback_beta_alpha"]),
            fallback_beta_beta=float(data["fallback_beta_beta"]),
            empirical_fallback_rate=float(data["empirical_fallback_rate"]),
            asc606_dispatch_rate=float(data["asc606_dispatch_rate"]),
            tobit_uncensored_uplift_ratio=float(data["tobit_uncensored_uplift_ratio"]),
            empirical_stockout_rate=float(data["empirical_stockout_rate"]),
            jd_orders_raw=int(data["jd_orders_raw"]),
            jd_orders_principal_clean=int(data["jd_orders_principal_clean"]),
            jd_orders_quarantined=int(data["jd_orders_quarantined"]),
            jd_campaign_days=int(data["jd_campaign_days"]),
            historical_daily_gross_rev_cny=tuple(
                float(v) for v in data["historical_daily_gross_rev_cny"]
            ),
            tobit_lognormal_uplift_ratio=float(data.get("tobit_lognormal_uplift_ratio", 1.0)),
            volume_normalization_note=str(data.get("volume_normalization_note", "")),
            empirical_sku_daily_mean_units={
                str(k): float(v) for k, v in data.get("empirical_sku_daily_mean_units", {}).items()
            },
            empirical_5sku_scaled_daily_rev_cny=tuple(
                float(v) for v in data.get("empirical_5sku_scaled_daily_rev_cny", ())
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoLogNormalTobitResult:
    """Strictly non-negative shifted Log-Normal (log1p) right-censored Tobit EM estimate."""

    naive_mean: float
    uncensored_lognormal_mean: float
    mu_log: float
    sigma_log: float
    censored_fraction: float
    uplift_ratio: float


def estimate_lognormal_tobit_moments(
    observed_sales: Sequence[float],
    stockout_flags: Sequence[bool],
    *,
    eps: float = 1.0,
) -> KallistoLogNormalTobitResult:
    """Estimate non-negative uncensored demand mean via Tobit EM on log(sales + eps).

    Using ``eps = 1.0`` (``log1p``) prevents variance blow-up on zero-inflated normalized
    FreshRetailNet-50K hours while guaranteeing strictly non-negative uncensored expectations:
    ``E[D] = max(0, exp(mu_log + 0.5 * sigma_log^2) - eps)``.
    """
    if isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and strictly positive, got {eps!r}")
    if len(observed_sales) < 2 or len(observed_sales) != len(stockout_flags):
        raise ValueError("observed_sales and stockout_flags must share length >= 2.")
    arr = np.asarray(observed_sales, dtype=np.float64)
    naive_mean = float(np.mean(np.maximum(0.0, arr)))
    log_sales = [math.log(max(0.0, float(v)) + eps) for v in observed_sales]
    est = estimate_uncensored_demand_moments(log_sales, stockout_flags)
    mu_log = float(est.uncensored_mean)
    sigma_log = float(est.uncensored_std)
    var_clamped = min(sigma_log * sigma_log, 16.0)
    uncensored_mean = max(0.0, math.exp(mu_log + 0.5 * var_clamped) - eps)
    uplift = (uncensored_mean / naive_mean) if naive_mean > 1e-12 else 1.0
    return KallistoLogNormalTobitResult(
        naive_mean=naive_mean,
        uncensored_lognormal_mean=uncensored_mean,
        mu_log=mu_log,
        sigma_log=sigma_log,
        censored_fraction=float(est.censored_fraction),
        uplift_ratio=float(uplift),
    )


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoFrontierPoint:
    """Single Lagrangian guardrail point (lambda_overhang, lambda_brand) on Efficient Frontier."""

    policy_name: str
    lambda_overhang: float
    lambda_brand: float
    mean_net_gaap_cny: float
    mean_sell_through: float
    p95_overhang_ratio: float
    max_reference_erosion: float
    passes_operational_hurdles: bool


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoTobitHourlyProfile:
    """Right-censored Tobit EM de-censored demand moments for a single macro hour."""

    macro_hour: int
    naive_sales_mean: float
    naive_sales_std: float
    uncensored_mean: float
    uncensored_std: float
    censored_fraction: float
    uplift_ratio: float


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoPairedProfitComparison:
    """Profit-space view of vendored PairedComparisonResult (negated from cost space)."""

    candidate_id: str
    baseline_id: str
    n_paths: int
    candidate_mean_profit_cny: float
    baseline_mean_profit_cny: float
    mean_net_gaap_gain_cny: float
    paired_se_cny: float
    independent_se_cny: float
    profit_ci_low_cny: float
    profit_ci_high_cny: float
    relative_gain_pct: float
    tail_p05_profit_cny: float
    tail_cvar05_net_gaap_cny: float
    statistically_beats_baseline: bool


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoParityAuditSummary:
    """Summary of the two-stage simulator parity audit."""

    verdict: str
    stage1_passed: bool
    stage1_max_abs_state_error: float
    stage1_relative_total_cost_error: float
    stage2_passed: bool
    stage2_empirical_pit_quantile: float
    stage2_planner_override_rate: float
    parity_mode: str = "SYNTHETIC_INDEPENDENT_HOLDOUT_CHECK"
    historical_reference_value: float = 0.0
    simulated_mean_value: float = 0.0
    stage1_mode: str = "DETERMINISTIC_TRANSITION_REPLAY_CHECK"


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoStressMatrixSummary:
    """Profit-space summary of the out-of-model stress-world regret matrix."""

    worlds: tuple[str, ...]
    policies: tuple[str, ...]
    world_policy_profits_cny: dict[str, dict[str, float]]
    relative_regret_pct: dict[str, dict[str, float]]
    winner_by_world: dict[str, str]
    has_ranking_flip: bool
    minimax_regret_policy: str
    max_regret_by_policy_pct: dict[str, float]


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoDecisionFactoryReport:
    """Complete parity-first CRN evaluation governance artifact attached to each run."""

    framing_is_valid: bool
    framing_failures: tuple[str, ...]
    train_scenario_digest: str
    held_out_scenario_digest: str
    train_campaigns: int
    held_out_campaigns: int
    tuned_cfa_theta: tuple[float, float, float]
    tuned_dla_theta_buffer: float
    dla_untuned_mean_profit_cny: float
    dla_tuned_mean_profit_cny: float
    dla_tuning_gain_cny: float
    parity: KallistoParityAuditSummary
    paired_vs_pfa: tuple[KallistoPairedProfitComparison, ...]
    complexity_verdict_promoted: bool
    complexity_verdict_rationale: str
    evpi_remaining_cny: float
    evpi_reachable_gap_cny: float
    share_of_reachable_gap_closed: float
    stress_matrix: KallistoStressMatrixSummary | None
    lineage_records: tuple[dict[str, Any], ...]
    tuned_vfa_params: tuple[float, float] = (1.0, 0.35)
    dla_policy_taxonomy_note: str = ""
    complexity_baseline_name: str = "StaticMarkdownPFA"
    parity_evaluated_before_tuning: bool = True


class KallistoDecisionFactoryService:
    """Pure-domain service bridging Kallisto profit accounting to CRN & parity evaluators."""

    def audit_framing(self, framing: KallistoOperationalFraming) -> FrameAuditReport:
        """Audit operational framing against the 5-box UMF taxonomy and 6 failure modes."""
        return framing.audit_method_neutral_frame()

    def decensor_hourly_sales_tobit(
        self,
        hourly_sales: Sequence[Sequence[float]],
        hourly_stockout_flags: Sequence[Sequence[bool]],
    ) -> tuple[KallistoTobitHourlyProfile, ...]:
        """Apply Gaussian right-censored Tobit EM per macro hour (0..23)."""
        if len(hourly_sales) != len(hourly_stockout_flags) or not hourly_sales:
            raise ValueError("hourly_sales and hourly_stockout_flags must share non-zero length")
        profiles: list[KallistoTobitHourlyProfile] = []
        for hour_idx, (sales_seq, flags_seq) in enumerate(
            zip(hourly_sales, hourly_stockout_flags, strict=True)
        ):
            est = estimate_uncensored_demand_moments(sales_seq, flags_seq)
            denom = max(abs(est.naive_sales_mean), 1e-12)
            uplift = est.uncensored_mean / denom if est.naive_sales_mean > 0.0 else 1.0
            profiles.append(
                KallistoTobitHourlyProfile(
                    macro_hour=hour_idx,
                    naive_sales_mean=float(est.naive_sales_mean),
                    naive_sales_std=float(est.naive_sales_std),
                    uncensored_mean=float(est.uncensored_mean),
                    uncensored_std=float(est.uncensored_std),
                    censored_fraction=float(est.censored_fraction),
                    uplift_ratio=float(uplift),
                )
            )
        return tuple(profiles)

    def decensor_hourly_sales_lognormal_tobit(
        self,
        hourly_sales: Sequence[Sequence[float]],
        hourly_stockout_flags: Sequence[Sequence[bool]],
        *,
        eps: float = 1.0,
    ) -> tuple[KallistoLogNormalTobitResult, ...]:
        """Apply strictly non-negative log1p Tobit EM per macro hour (0..23)."""
        if len(hourly_sales) != len(hourly_stockout_flags) or not hourly_sales:
            raise ValueError("hourly_sales and hourly_stockout_flags must share non-zero length")
        return tuple(
            estimate_lognormal_tobit_moments(sales_seq, flags_seq, eps=eps)
            for sales_seq, flags_seq in zip(hourly_sales, hourly_stockout_flags, strict=True)
        )

    def audit_two_stage_simulator_parity(
        self,
        *,
        actual_states: Sequence[float],
        replayed_states: Sequence[float],
        actual_profits: Sequence[float],
        replayed_profits: Sequence[float],
        historical_actual_profit: float,
        simulated_path_profits: Sequence[float],
        actual_decisions: Sequence[float] | None = None,
        encoded_rule_implied_decisions: Sequence[float] | None = None,
        state_tol: float = 1e-6,
        rel_cost_tol: float = 0.01,
        interval_alpha: float = 0.05,
        override_tol: float = 1e-6,
        max_unmodeled_override_rate: float = 0.35,
    ) -> TwoStageParityDiagnosis:
        """Run TwoStageSimulatorParityAuditor in negated-profit cost space."""
        return TwoStageSimulatorParityAuditor.run_two_stage_parity(
            actual_states=actual_states,
            replayed_states=replayed_states,
            actual_costs=[-float(p) for p in actual_profits],
            replayed_costs=[-float(p) for p in replayed_profits],
            historical_actual_cost=-float(historical_actual_profit),
            simulated_path_costs=[-float(p) for p in simulated_path_profits],
            actual_decisions=actual_decisions,
            encoded_rule_implied_decisions=encoded_rule_implied_decisions,
            state_tol=state_tol,
            rel_cost_tol=rel_cost_tol,
            interval_alpha=interval_alpha,
            override_tol=override_tol,
            max_unmodeled_override_rate=max_unmodeled_override_rate,
        )

    @staticmethod
    def to_profit_comparison(
        paired_cost: PairedComparisonResult,
        candidate_path_profits: Sequence[float],
    ) -> KallistoPairedProfitComparison:
        """Map cost-space PairedComparisonResult back to profit space."""
        prof_arr = np.asarray(candidate_path_profits, dtype=np.float64)
        p05 = float(np.quantile(prof_arr, 0.05))
        return KallistoPairedProfitComparison(
            candidate_id=paired_cost.candidate_id,
            baseline_id=paired_cost.baseline_id,
            n_paths=paired_cost.n_paths,
            candidate_mean_profit_cny=-paired_cost.candidate_mean,
            baseline_mean_profit_cny=-paired_cost.baseline_mean,
            mean_net_gaap_gain_cny=-paired_cost.mean_paired_delta,
            paired_se_cny=paired_cost.paired_se,
            independent_se_cny=paired_cost.independent_se,
            profit_ci_low_cny=-paired_cost.ci_high,
            profit_ci_high_cny=-paired_cost.ci_low,
            relative_gain_pct=-paired_cost.relative_delta_pct,
            tail_p05_profit_cny=p05,
            tail_cvar05_net_gaap_cny=-paired_cost.candidate_cvar95,
            statistically_beats_baseline=paired_cost.statistically_beats_baseline,
        )

    def evaluate_profit_paired_crn(
        self,
        candidate_path_profits: Sequence[float],
        baseline_path_profits: Sequence[float],
        *,
        candidate_id: str,
        baseline_id: str = "StaticMarkdownPFA",
        alpha: float = 0.05,
    ) -> tuple[PairedComparisonResult, KallistoPairedProfitComparison]:
        """Compare paired CRN profits via evaluate_paired_crn(cost = -profit)."""
        paired = evaluate_paired_crn(
            [-float(p) for p in candidate_path_profits],
            [-float(p) for p in baseline_path_profits],
            candidate_id=candidate_id,
            baseline_id=baseline_id,
            alpha=alpha,
        )
        return paired, self.to_profit_comparison(paired, candidate_path_profits)

    def verify_policy_complexity(
        self,
        paired_cost_vs_simpler: PairedComparisonResult,
        *,
        simpler_class: PolicyClass,
        richer_class: PolicyClass,
        min_relative_gain: float = 0.005,
        simpler_num_params: int = 1,
        richer_num_params: int = 3,
    ) -> ComplexityHierarchyVerdict:
        """Verify richer complexity earns its place over the best tuned simpler baseline."""
        return verify_complexity_earns_place(
            paired_cost_vs_simpler,
            simpler_class,
            richer_class,
            min_relative_gain=min_relative_gain,
            simpler_num_params=simpler_num_params,
            richer_num_params=richer_num_params,
        )

    def compute_evpi_gap_closed(
        self,
        *,
        baseline_profit_cny: float,
        candidate_profit_cny: float,
        oracle_profit_cny: float,
    ) -> HindsightGapReport:
        """Compute EVPI remaining and reachable gap closed using cost = -profit."""
        return compute_hindsight_gap_closed(
            baseline_cost=-float(baseline_profit_cny),
            candidate_cost=-float(candidate_profit_cny),
            hindsight_cost=-float(oracle_profit_cny),
        )

    def evaluate_stress_worlds(
        self,
        world_policy_profits: Mapping[str, Mapping[str, float]],
        *,
        world_oracle_profits: Mapping[str, float] | None = None,
    ) -> tuple[StressWorldRegretReport, KallistoStressMatrixSummary]:
        """Compute out-of-model stress regret matrix in cost = -profit space."""
        world_costs = {
            w: {p: -float(val) for p, val in pmap.items()}
            for w, pmap in world_policy_profits.items()
        }
        oracle_costs = (
            {w: -float(val) for w, val in world_oracle_profits.items()}
            if world_oracle_profits is not None
            else None
        )
        report = evaluate_out_of_model_stress_matrix(world_costs, world_oracle_costs=oracle_costs)
        summary = KallistoStressMatrixSummary(
            worlds=report.worlds,
            policies=report.policies,
            world_policy_profits_cny={
                w: {p: float(val) for p, val in pmap.items()}
                for w, pmap in world_policy_profits.items()
            },
            relative_regret_pct=report.relative_regret_pct,
            winner_by_world=report.winner_by_world,
            has_ranking_flip=report.has_ranking_flip,
            minimax_regret_policy=report.minimax_regret_policy,
            max_regret_by_policy_pct=report.max_regret_by_policy_pct,
        )
        return report, summary

    def create_held_out_referee(
        self,
        train_scenario_digest: str,
        held_out_scenario_digest: str,
        *,
        parity_diagnosis: TwoStageParityDiagnosis | None = None,
        require_parity_passed: bool = False,
    ) -> HeldOutVaultReferee:
        """Create a single-shot held-out referee vault enforcing distinct split digests."""
        return HeldOutVaultReferee(
            train_scenario_digest=train_scenario_digest,
            held_out_scenario_digest=held_out_scenario_digest,
            parity_diagnosis=parity_diagnosis,
            require_parity_passed=require_parity_passed,
        )

    def score_held_out_profit_once(
        self,
        *,
        referee: HeldOutVaultReferee,
        candidate_id: str,
        policy_class: PolicyClass,
        proposer_type: Literal["human", "ai_agent"],
        code_or_param_digest: str,
        candidate_path_profits: Sequence[float],
        baseline_path_profits: Sequence[float],
        baseline_id: str = "StaticMarkdownPFA",
        alpha: float = 0.05,
    ) -> tuple[PairedComparisonResult, KallistoPairedProfitComparison, ExperimentLineageRecord]:
        """Score frozen candidate EXACTLY ONCE on sealed held-out vault in cost = -profit."""
        paired, rec = referee.score_held_out_once(
            candidate_id=candidate_id,
            policy_class=policy_class,
            proposer_type=proposer_type,
            code_or_param_digest=code_or_param_digest,
            candidate_path_costs=[-float(p) for p in candidate_path_profits],
            baseline_path_costs=[-float(p) for p in baseline_path_profits],
            baseline_id=baseline_id,
            alpha=alpha,
        )
        return paired, self.to_profit_comparison(paired, candidate_path_profits), rec
