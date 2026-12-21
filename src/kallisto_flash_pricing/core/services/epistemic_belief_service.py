"""Offline & Counterfactual Diagnostic Estimator Toolkit for Project Kallisto.

Groups 11 econometric, causal, and tail-risk estimator methods across 10 vendored
``kallisto_flash_pricing._kernels`` modules. Runtime usage is intentionally explicit:
- Called by ``sre_chaos_service.py`` (2): POT-GPD tail risk and Sinkhorn OT drift detection.
- Exposed on ``POST /v1/counterfactual/evaluate`` (3): Manski partial-ID bounds, Nagle EVE
  value pricing, and Bojinov minimax switchback design.
- Offline diagnostics only (6, not invoked inside the closed-loop hourly simulator):
  SMC viral intensity filtering, censored-demand active learning, Bühlmann-Straub shrinkage,
  SafeBayes eta selection, competing-risk claim realization, and SWITCH-DR OPE.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
import math
import random
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from kallisto_flash_pricing._kernels.core.off_policy_evaluation import (
    ContextualBanditOPEEvaluator,
    GeneralizedDiscrepancyESS,
)
from kallisto_flash_pricing._kernels.core.partial_identification import (
    AmbiguityDecisionSolver,
    IdentificationInterval,
    ManskiIdentificationBounds,
)
from kallisto_flash_pricing._kernels.domains.active_learning import CensoredDemandActiveLearner
from kallisto_flash_pricing._kernels.domains.composite_indicators_and_eve_pricing import (
    EconomicValueEstimationResult,
    EconomicValuePricingAnalyzer,
)
from kallisto_flash_pricing._kernels.domains.credibility_and_generalized_bayes import (
    BuhlmannStraubResult,
    CredibilityEstimatorSuite,
    GeneralizedBayesAndGVISolver,
)
from kallisto_flash_pricing._kernels.domains.outlier_analysis import (
    ColesPeaksOverThresholdGPDFilter,
)
from kallisto_flash_pricing._kernels.domains.sequential_monte_carlo import (
    BootstrapParticleFilter,
    FeynmanKacStateSpaceModel,
    ResamplingScheme,
)
from kallisto_flash_pricing._kernels.domains.survival_analysis import (
    CompetingRiskClaimRealizationResult,
    KaplanMeierEstimator,
)
from kallisto_flash_pricing._kernels.domains.switchback_design import (
    MinimaxSwitchbackDesigner,
    SwitchbackDesignSpec,
    SwitchbackInferenceResult,
)
from kallisto_flash_pricing._kernels.infrastructure.monitoring.distribution_shifts import (
    WassersteinOptimalTransportMonitor,
)


class _ViralIntensityFeynmanKacModel(FeynmanKacStateSpaceModel[float, int]):
    """Log-Gaussian AR(1) latent demand surge intensity with Poisson count likelihood."""

    def __init__(self, prior_mean: float = 0.0, phi: float = 0.85, sigma: float = 0.25) -> None:
        self.prior_mean = prior_mean
        self.phi = phi
        self.sigma = sigma

    def sample_initial(self, n_particles: int, rng: random.Random) -> list[float]:
        return [rng.gauss(self.prior_mean, self.sigma) for _ in range(n_particles)]

    def transition(self, state: float, step: int, rng: random.Random) -> float:
        _ = step
        return self.phi * state + rng.gauss(0.0, self.sigma)

    def log_observation_density(self, observation: int, state: float, step: int) -> float:
        _ = step
        lam = max(1e-6, math.exp(max(-4.0, min(6.0, state))))
        y = max(0, int(observation))
        return float(y) * math.log(lam) - lam - math.lgamma(float(y) + 1.0)


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoSMCFilterSummary:
    """Summary of Bootstrap SIR particle filtering over intraday flash arrivals."""

    posterior_log_intensity_mean: float
    posterior_intensity_multiplier: float
    final_ess: float
    resampled_steps: int
    log_marginal_likelihood: float


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoPartialIdBoundsReport:
    """Manski sharp worst-case bounds and ambiguity decision recommendation."""

    worst_case_lower: float
    worst_case_upper: float
    width: float
    maximin_choice_prob_b: float | None = None
    minimax_regret_choice_prob_b: float | None = None
    minimax_regret_value: float | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoOPEEvaluationReport:
    """SWITCH-DR off-policy evaluation diagnostics paired with G-ESS axiom verification."""

    switch_dr_estimate: float
    standard_error: float
    selected_tau: float
    gess_kong: float
    gess_perplexity: float
    gess_axioms_all_passed: bool


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoSwitchbackPlan:
    """Bojinov minimax optimal switchback design and optional randomization inference."""

    design: SwitchbackDesignSpec
    assignments: tuple[int, ...]
    inference: SwitchbackInferenceResult | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoTailRiskReport:
    """Coles POT-GPD extreme tail risk report reporting VaR and coherent Expected Shortfall."""

    threshold_u: float
    sigma: float
    xi: float
    extremal_index_theta: float
    var_alpha: float
    es_alpha: float


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoDriftReport:
    """Optimal Transport drift detection report using debiased Sinkhorn permutation test."""

    wasserstein_1d: float
    sinkhorn_divergence: float
    p_value: float
    shift_detected: bool


class KallistoEpistemicBeliefService:
    """Toolkit for runtime risk/drift monitors, API counterfactuals, and offline diagnostics."""

    def filter_viral_intensity_smc(
        self,
        observations: Sequence[int],
        *,
        n_particles: int = 200,
        seed: int = 42,
    ) -> KallistoSMCFilterSummary:
        """Track non-stationary intraday viral surge multiplier via BootstrapParticleFilter."""
        if not observations:
            raise ValueError("observations must be non-empty")
        fk_model = _ViralIntensityFeynmanKacModel()
        bpf = BootstrapParticleFilter(
            model=fk_model,
            n_particles=n_particles,
            ess_threshold_ratio=0.5,
            resampling_scheme=ResamplingScheme.SYSTEMATIC,
            seed=seed,
        )
        results = bpf.filter_sequence(list(observations))
        last = results[-1]
        mean_log = float(sum(w * p for w, p in zip(last.weights, last.particles, strict=True)))
        return KallistoSMCFilterSummary(
            posterior_log_intensity_mean=mean_log,
            posterior_intensity_multiplier=math.exp(max(-4.0, min(6.0, mean_log))),
            final_ess=float(last.ess),
            resampled_steps=sum(1 for r in results if r.resampled),
            log_marginal_likelihood=float(last.log_marginal_likelihood),
        )

    def update_censored_demand_belief(
        self,
        *,
        demand_grid: Sequence[float],
        stocking_level: float,
        observed_sales: float,
    ) -> tuple[float, ...]:
        """Update posterior belief over censored stockout observations via Active Learning."""
        learner = CensoredDemandActiveLearner(demand_classes=list(demand_grid))
        updated = learner.update_belief_from_observation(
            stocking_level=stocking_level,
            observed_sales=observed_sales,
        )
        return tuple(float(p) for p in updated.demand_probabilities)

    def compute_censored_demand_partial_bounds(
        self,
        *,
        observed_mean: float,
        uncensored_prob: float,
        y_min: float,
        y_max: float,
        alt_interval: tuple[float, float] | None = None,
    ) -> KallistoPartialIdBoundsReport:
        """Compute sharp Manski bounds and fractional Minimax Regret under censored demand."""
        interval = ManskiIdentificationBounds.worst_case_expectation(
            observed_conditional_mean=observed_mean,
            p_observed=uncensored_prob,
            y_min=y_min,
            y_max=y_max,
        )
        maximin_p: float | None = None
        mmr_p: float | None = None
        mmr_val: float | None = None
        if alt_interval is not None:
            alt = IdentificationInterval(lower=alt_interval[0], upper=alt_interval[1])
            mm = AmbiguityDecisionSolver.solve_binary_maximin(interval, alt)
            mmr = AmbiguityDecisionSolver.solve_binary_minimax_regret(
                interval, alt, allow_fractional=True
            )
            maximin_p = float(mm.choice_prob_b)
            mmr_p = float(mmr.choice_prob_b)
            mmr_val = float(mmr.max_regret)

        return KallistoPartialIdBoundsReport(
            worst_case_lower=float(interval.lower),
            worst_case_upper=float(interval.upper),
            width=float(interval.width),
            maximin_choice_prob_b=maximin_p,
            minimax_regret_choice_prob_b=mmr_p,
            minimax_regret_value=mmr_val,
        )

    def shrink_sparse_sku_zone_rates(
        self,
        *,
        risk_observations: Sequence[ArrayLike],
        exposure_weights: Sequence[ArrayLike],
    ) -> BuhlmannStraubResult:
        """Apply Bühlmann-Straub empirical-Bayes credibility shrinkage for cold-start SKUs."""
        return CredibilityEstimatorSuite.buhlmann_straub(
            risk_observations=risk_observations,
            exposure_weights=exposure_weights,
        )

    def select_misspecification_safe_eta(
        self,
        *,
        theta_grid: ArrayLike,
        prior_weights: ArrayLike,
        step_losses_matrix: ArrayLike,
    ) -> float:
        """Select tempering rate eta <= 1 via R-SafeBayes prequential log-loss minimization."""
        eta, _post = GeneralizedBayesAndGVISolver.select_safebayes_eta(
            theta_grid=theta_grid,
            prior_weights=prior_weights,
            step_losses_matrix=step_losses_matrix,
        )
        return float(eta)

    def evaluate_eve_and_promo_churn(
        self,
        *,
        reference_price: float,
        positive_monetary_drivers: float,
        negative_monetary_drivers: float,
        promo_price: float,
        regular_price: float,
        unit_variable_cost: float,
    ) -> tuple[EconomicValueEstimationResult, float, float, bool]:
        """Compute Nagle EVE, breakeven sales change, and post-promo renewal churn cliff."""
        eve = EconomicValuePricingAnalyzer.compute_eve_price(
            reference_price=reference_price,
            positive_monetary_drivers=positive_monetary_drivers,
            negative_monetary_drivers=negative_monetary_drivers,
        )
        price_change = promo_price - regular_price
        be_delta = EconomicValuePricingAnalyzer.breakeven_sales_change(
            unit_price=regular_price,
            unit_variable_cost=unit_variable_cost,
            price_change=price_change,
        )
        churn_ratio, is_risky = EconomicValuePricingAnalyzer.subscription_renewal_churn_risk(
            promo_price=promo_price,
            regular_price=regular_price,
        )
        return eve, float(be_delta), float(churn_ratio), bool(is_risky)

    def analyze_tail_risk_pot_gpd(
        self,
        *,
        samples: np.ndarray,
        threshold: float,
        run_declustering_gap: int = 1,
        alpha_risk: float = 0.95,
    ) -> KallistoTailRiskReport:
        """Fit Coles POT-GPD MLE with runs declustering and return VaR + coherent ES."""
        fit = ColesPeaksOverThresholdGPDFilter.fit_gpd_mle(
            samples=samples,
            threshold=threshold,
            run_declustering_gap=run_declustering_gap,
        )
        risk = ColesPeaksOverThresholdGPDFilter.gpd_return_level_and_risk_measures(
            threshold_u=fit["threshold_u"],
            sigma=fit["sigma"],
            xi=fit["xi"],
            zeta_u=fit["zeta_u"],
            alpha_risk=alpha_risk,
            extremal_index_theta=fit["extremal_index_theta"],
        )
        return KallistoTailRiskReport(
            threshold_u=float(fit["threshold_u"]),
            sigma=float(fit["sigma"]),
            xi=float(fit["xi"]),
            extremal_index_theta=float(fit["extremal_index_theta"]),
            var_alpha=float(risk["var_alpha"]),
            es_alpha=float(risk["es_alpha"]),
        )

    def estimate_net_cash_realization_competing_risks(
        self,
        *,
        times: ArrayLike,
        event_types: ArrayLike,
        tau: float | None = None,
    ) -> CompetingRiskClaimRealizationResult:
        """Compute Aalen-Johansen competing-risk CIF for returns/chargebacks vs settled cash."""
        return KaplanMeierEstimator.competing_risk_claim_realization(
            times=times,
            event_types=event_types,
            tau=tau,
        )

    def design_and_infer_flash_switchback(
        self,
        *,
        horizon_t: int,
        carryover_m: int,
        outcomes: Sequence[float] | None = None,
        seed: int = 42,
    ) -> KallistoSwitchbackPlan:
        """Design Bojinov minimax optimal switchback and run optional Fisher inference."""
        design = MinimaxSwitchbackDesigner.optimal_design(
            horizon_T=horizon_t,
            carryover_m=carryover_m,
        )
        rng = np.random.default_rng(np.random.PCG64(seed))
        assignments = MinimaxSwitchbackDesigner.sample_assignment_path(design, rng=rng)
        inference: SwitchbackInferenceResult | None = None
        if outcomes is not None:
            inference = MinimaxSwitchbackDesigner.infer(
                design=design,
                assignments=assignments,
                outcomes=outcomes,
                fisher_samples=200,
                seed=seed,
            )
        return KallistoSwitchbackPlan(
            design=design,
            assignments=assignments,
            inference=inference,
        )

    def evaluate_off_policy_switch_dr(
        self,
        *,
        rewards: ArrayLike,
        logged_actions: Sequence[int],
        pi_all_actions: ArrayLike,
        mu_all_actions: ArrayLike,
        r_hat_all_actions: ArrayLike,
        r_max: float = 1.0,
    ) -> KallistoOPEEvaluationReport:
        """Evaluate candidate pricing policy via SWITCH-DR + G-ESS axioms (C1-C5)."""
        ope = ContextualBanditOPEEvaluator.evaluate_switch(
            rewards=rewards,
            logged_actions=logged_actions,
            pi_all_actions=pi_all_actions,
            mu_all_actions=mu_all_actions,
            r_hat_all_actions=r_hat_all_actions,
            r_max=r_max,
            use_dr=True,
        )
        pi_arr = np.asarray(pi_all_actions, dtype=float)
        mu_arr = np.asarray(mu_all_actions, dtype=float)
        idx = np.asarray(logged_actions, dtype=int)
        rows = np.arange(len(idx))
        weights = ContextualBanditOPEEvaluator.importance_weights(
            pi_arr[rows, idx],
            mu_arr[rows, idx],
        )
        axioms = GeneralizedDiscrepancyESS.verify_axioms(weights)
        all_passed = bool(
            axioms.uniform_equals_n and axioms.bounds_satisfied and axioms.scale_rate_invariant
        )
        return KallistoOPEEvaluationReport(
            switch_dr_estimate=float(ope.estimate),
            standard_error=float(ope.standard_error),
            selected_tau=float(ope.selected_tau) if ope.selected_tau is not None else 0.0,
            gess_kong=float(GeneralizedDiscrepancyESS.kong_ess(weights)),
            gess_perplexity=float(GeneralizedDiscrepancyESS.perplexity_ess(weights)),
            gess_axioms_all_passed=all_passed,
        )

    def detect_optimal_transport_drift(
        self,
        *,
        source: np.ndarray,
        target: np.ndarray,
        seed: int = 42,
    ) -> KallistoDriftReport:
        """Detect distribution drift via scale-safe debiased Sinkhorn permutation test."""
        monitor = WassersteinOptimalTransportMonitor(
            epsilon=0.1,
            n_sinkhorn_iters=80,
            n_permutations=120,
            p_value_threshold=0.05,
        )
        w1 = monitor.wasserstein_1d(source, target, p=1)
        sinkhorn, p_val, detected = monitor.detect_shift_permutation_test(source, target, seed=seed)
        return KallistoDriftReport(
            wasserstein_1d=float(w1),
            sinkhorn_divergence=float(sinkhorn),
            p_value=float(p_val),
            shift_detected=bool(detected),
        )
