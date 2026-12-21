"""Class 2 Cost Function Approximation (CFA): BOED-Tuned Parametric Markup & Buffer Policy.

Subclasses CFAPolicy and integrates CFABayesianOEDOptimizer and
WeightedBayesLinearDesignCriterion (Huan, Jagalur, & Marzouk 2024; Chaloner & Verdinelli 1995)
plus profit-clipped scarcity barriers via FlashActionShield.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from kallisto_flash_pricing._kernels.core.bridging_framework import PolicyClass
from kallisto_flash_pricing._kernels.core.policies.meta_classes import CFAPolicy
from kallisto_flash_pricing._kernels.core.powell_core import PreDecisionState
from kallisto_flash_pricing._kernels.domains.optimal_experimental_design import (
    CFABayesianOEDOptimizer,
    WeightedBayesLinearDesignCriterion,
)
from kallisto_flash_pricing.core.domain.action_shield import (
    DualClippingAuditRecord,
    FlashActionShield,
)
from kallisto_flash_pricing.core.domain.allotment_domain import compute_hamilton_water_filling
from kallisto_flash_pricing.core.domain.constants import (
    DEFAULT_TARIFF_SCHEDULE,
    KallistoTariffSchedule,
)
from kallisto_flash_pricing.core.domain.umf_engine import (
    KallistoMacroAction,
    KallistoPreDecisionState,
    KallistoProblem,
    KallistoSystemModel,
    margin_safe_markdown_tiers,
)


class ParametricMarkupCFA(CFAPolicy[KallistoMacroAction]):
    """BOED-tuned parametric CFA balancing margin, reference-price protection & scarcity."""

    def __init__(
        self,
        *,
        system_model: KallistoSystemModel,
        theta: tuple[float, float, float] = (0.35, 0.25, 0.30),
        lambda_overhang: float = 0.0,
        lambda_brand: float = 0.0,
        enforce_margin_shield: bool = True,
        tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE,
        action_shield: FlashActionShield | None = None,
    ) -> None:
        if not math.isfinite(lambda_overhang) or lambda_overhang < 0.0:
            raise ValueError(f"lambda_overhang must be finite >= 0, got {lambda_overhang!r}")
        if not math.isfinite(lambda_brand) or lambda_brand < 0.0:
            raise ValueError(f"lambda_brand must be finite >= 0, got {lambda_brand!r}")
        self.system_model = system_model
        self.problem = KallistoProblem(system_model, tariff)
        self.theta = theta  # (pace_bonus, ref_guard_penalty, pool_release_fraction)
        self.lambda_overhang = float(lambda_overhang)
        self.lambda_brand = float(lambda_brand)
        self.enforce_margin_shield = bool(enforce_margin_shield)
        self.tariff = tariff
        self.action_shield = action_shield or FlashActionShield()
        self.dual_audit_log: list[DualClippingAuditRecord] = []

    @property
    def policy_class(self) -> PolicyClass:
        return PolicyClass.CFA

    def modified_contribution(
        self,
        state: PreDecisionState[Any, Any, Any],
        action: KallistoMacroAction,
        t: int,
    ) -> float:
        """Evaluate C^pi(S_t, x_t | theta) with scarcity pace & reference-price guards."""
        if not isinstance(state, KallistoPreDecisionState):
            raise TypeError(f"Expected KallistoPreDecisionState, got {type(state).__name__}")
        pace_weight, ref_guard_weight, _pool_frac = self.theta
        base_contrib = self.problem.contribution(state, action, t)
        horizon = max(1, state.I_t.campaign_horizon_hours)
        hours_left = max(1, horizon - t)

        pace_adj = 0.0
        ref_penalty = 0.0
        guardrail_penalty = 0.0
        eta = self.tariff.reference_smoothing_eta
        for sku, p0 in state.I_t.base_prices.items():
            d_t = action.markdown_depths.get(sku, state.I_t.current_markdowns[sku])
            eff_p = round(p0 * (1.0 - d_t), 2)
            on_hand = state.R_t.total_on_hand_for_sku(sku)
            ref_st = state.I_t.reference_states[sku]
            comp_p = state.I_t.competitor_prices[sku]
            elas = state.B_t.elasticity_means[sku]
            exp_rem_full_demand = 0.0
            exp_rem_cand_demand = 0.0
            for h_rem in range(t, horizon):
                diurnal_h = self.system_model.diurnal_intensity(h_rem, horizon)
                for z in range(1, 6):
                    exp_rem_full_demand += self.system_model.compute_expected_demand_rate(
                        sku_id=sku,
                        zone_index=z,
                        effective_price=p0,
                        base_price=p0,
                        reference_state=ref_st,
                        competitor_price=comp_p,
                        base_rate=state.B_t.arrival_rate_estimates[(z, sku)],
                        diurnal_multiplier=diurnal_h,
                        elasticity=elas,
                    )
                    if self.lambda_overhang > 0.0:
                        exp_rem_cand_demand += self.system_model.compute_expected_demand_rate(
                            sku_id=sku,
                            zone_index=z,
                            effective_price=eff_p,
                            base_price=p0,
                            reference_state=ref_st,
                            competitor_price=comp_p,
                            base_rate=state.B_t.arrival_rate_estimates[(z, sku)],
                            diurnal_multiplier=diurnal_h,
                            elasticity=elas,
                        )
            excess = max(0.0, float(on_hand) - exp_rem_full_demand)
            scarcity_pressure = excess / float(hours_left)
            pace_adj += pace_weight * d_t * scarcity_pressure * p0 * 0.08
            next_ref = ref_st.update_with_market_observation(
                effective_price=eff_p,
                next_hour=min(horizon, t + 1),
                competitor_price=comp_p,
                competitor_weight=self.tariff.competitor_anchor_weight,
            )
            erosion = max(0.0, (p0 - next_ref.reference_price) / p0)
            ref_penalty += ref_guard_weight * (erosion**2) * p0 * 25.0

            if self.lambda_overhang > 0.0:
                proj_unsold = max(0.0, float(on_hand) - exp_rem_cand_demand)
                guardrail_penalty += self.lambda_overhang * proj_unsold / float(hours_left)
            if self.lambda_brand > 0.0:
                rem_factor = eta**hours_left
                r_proj = rem_factor * ref_st.reference_price + (1.0 - rem_factor) * eff_p
                erosion_proj = max(0.0, (p0 - r_proj) / p0)
                excess_erosion = max(0.0, erosion_proj - 0.18)
                guardrail_penalty += self.lambda_brand * excess_erosion * max(1.0, float(on_hand))

        return base_contrib + pace_adj - ref_penalty - guardrail_penalty

    def _build_rebalance_requests(
        self,
        state: KallistoPreDecisionState,
        pool_frac: float,
    ) -> dict[str, tuple[int, int, int, int, int]]:
        rebalances: dict[str, tuple[int, int, int, int, int]] = {}
        for sku in state.I_t.base_prices:
            pool_atp = state.R_t.zone_states[(0, sku)].atp_units
            target_total = round(pool_atp * pool_frac)
            if target_total <= 0:
                rebalances[sku] = (0, 0, 0, 0, 0)
                continue
            weights: list[float] = []
            for z in range(1, 6):
                z_atp = state.R_t.zone_states[(z, sku)].atp_units
                rate = state.B_t.arrival_rate_estimates[(z, sku)]
                raw_score = rate * self.tariff.ship_cost_for_zone(0) / (1.0 + float(z_atp))
                audit = self.action_shield.clip_shadow_dual(
                    sku_id=sku,
                    zone_index=z,
                    raw_dual_cny=raw_score,
                    ceiling_cny=self.tariff.profit_clip_ceiling_cny,
                )
                self.dual_audit_log.append(audit)
                weights.append(max(0.01, audit.clipped_dual_cny))
            w_sum = sum(weights)
            reqs = tuple(round(target_total * w / w_sum) for w in weights)
            rebalances[sku] = (reqs[0], reqs[1], reqs[2], reqs[3], reqs[4])
        return rebalances

    def _score_single_sku_candidate(
        self,
        *,
        state: KallistoPreDecisionState,
        sku: str,
        d_cand: float,
        rebalance_req: tuple[int, int, int, int, int],
        hour: int,
    ) -> float:
        """Score one SKU's exact additive share of modified_contribution in O(1) SKUs."""
        pace_weight, ref_guard_weight, _pool_frac = self.theta
        horizon = max(1, state.I_t.campaign_horizon_hours)
        hours_left = max(1, horizon - hour)

        p0 = state.I_t.base_prices[sku]
        eff_p = round(p0 * (1.0 - d_cand), 2)
        net_p = eff_p * (1.0 - self.tariff.return_reserve_gamma)
        cogs = state.I_t.unit_cogs[sku]
        comp_p = state.I_t.competitor_prices[sku]
        ref_st = state.I_t.reference_states[sku]
        elas = state.B_t.elasticity_means[sku]

        pool_st = state.R_t.zone_states[(0, sku)]
        rationed = compute_hamilton_water_filling(
            pool_stock=pool_st.atp_units,
            requested_allocations=rebalance_req,
        )
        total_sent = sum(rationed)
        post_pool_oh = pool_st.on_hand_units - total_sent
        pool_avail = float(max(0, post_pool_oh - pool_st.allocated_units))

        expected_rev = 0.0
        expected_var_cost = 0.0
        holding_sku = self.tariff.holding_cost_for_zone(0) * post_pool_oh
        for z in range(1, 6):
            prev_z = state.R_t.zone_states[(z, sku)]
            post_z_oh = prev_z.on_hand_units + rationed[z - 1]
            z_avail = float(max(0, post_z_oh - prev_z.allocated_units))
            holding_sku += self.tariff.holding_cost_for_zone(z) * post_z_oh
            rate = self.system_model.compute_expected_demand_rate(
                sku_id=sku,
                zone_index=z,
                effective_price=eff_p,
                base_price=p0,
                reference_state=ref_st,
                competitor_price=comp_p,
                base_rate=state.B_t.arrival_rate_estimates[(z, sku)],
                diurnal_multiplier=state.I_t.diurnal_multiplier,
                elasticity=elas,
            )
            exp_local = min(rate, z_avail)
            exp_rem = max(0.0, rate - exp_local) * 0.70
            exp_pool = min(exp_rem, pool_avail)
            pool_avail -= exp_pool
            expected_rev += (exp_local + exp_pool) * net_p
            expected_var_cost += exp_local * (
                cogs + self.tariff.pick_cost_for_zone(z) + self.tariff.ship_cost_for_zone(z)
            )
            expected_var_cost += exp_pool * (
                cogs + self.tariff.pick_cost_for_zone(0) + self.tariff.ship_cost_for_zone(0)
            )

        base_contrib_sku = expected_rev - expected_var_cost - holding_sku

        on_hand = state.R_t.total_on_hand_for_sku(sku)
        exp_rem_full_demand = 0.0
        exp_rem_cand_demand = 0.0
        for h_rem in range(hour, horizon):
            diurnal_h = self.system_model.diurnal_intensity(h_rem, horizon)
            for z in range(1, 6):
                exp_rem_full_demand += self.system_model.compute_expected_demand_rate(
                    sku_id=sku,
                    zone_index=z,
                    effective_price=p0,
                    base_price=p0,
                    reference_state=ref_st,
                    competitor_price=comp_p,
                    base_rate=state.B_t.arrival_rate_estimates[(z, sku)],
                    diurnal_multiplier=diurnal_h,
                    elasticity=elas,
                )
                if self.lambda_overhang > 0.0:
                    exp_rem_cand_demand += self.system_model.compute_expected_demand_rate(
                        sku_id=sku,
                        zone_index=z,
                        effective_price=eff_p,
                        base_price=p0,
                        reference_state=ref_st,
                        competitor_price=comp_p,
                        base_rate=state.B_t.arrival_rate_estimates[(z, sku)],
                        diurnal_multiplier=diurnal_h,
                        elasticity=elas,
                    )
        excess = max(0.0, float(on_hand) - exp_rem_full_demand)
        scarcity_pressure = excess / float(hours_left)
        pace_adj = pace_weight * d_cand * scarcity_pressure * p0 * 0.08
        next_ref = ref_st.update_with_market_observation(
            effective_price=eff_p,
            next_hour=min(horizon, hour + 1),
            competitor_price=comp_p,
            competitor_weight=self.tariff.competitor_anchor_weight,
        )
        erosion = max(0.0, (p0 - next_ref.reference_price) / p0)
        ref_penalty = ref_guard_weight * (erosion**2) * p0 * 25.0

        guardrail_penalty = 0.0
        if self.lambda_overhang > 0.0:
            proj_unsold = max(0.0, float(on_hand) - exp_rem_cand_demand)
            guardrail_penalty += self.lambda_overhang * proj_unsold / float(hours_left)
        if self.lambda_brand > 0.0:
            eta = self.tariff.reference_smoothing_eta
            rem_factor = eta**hours_left
            r_proj = rem_factor * ref_st.reference_price + (1.0 - rem_factor) * eff_p
            erosion_proj = max(0.0, (p0 - r_proj) / p0)
            excess_erosion = max(0.0, erosion_proj - 0.18)
            guardrail_penalty += self.lambda_brand * excess_erosion * max(1.0, float(on_hand))

        return base_contrib_sku + pace_adj - ref_penalty - guardrail_penalty

    def get_action(
        self,
        state: PreDecisionState[Any, Any, Any],
        feasible_actions: list[KallistoMacroAction] | None = None,
        t: int = 0,
    ) -> KallistoMacroAction:
        """Select argmax C^pi(S_t, x | theta*) over monotonic discrete markdown tiers."""
        if not isinstance(state, KallistoPreDecisionState):
            raise TypeError(f"Expected KallistoPreDecisionState, got {type(state).__name__}")
        if feasible_actions:
            return max(feasible_actions, key=lambda a: self.modified_contribution(state, a, t))

        hour = state.I_t.macro_hour if t == 0 else t
        _pace_w, _ref_w, pool_frac = self.theta
        rebalances = self._build_rebalance_requests(state, pool_frac)
        chosen_markdowns = dict(state.I_t.current_markdowns)

        for sku, base_price in state.I_t.base_prices.items():
            prev_d = state.I_t.current_markdowns[sku]
            tiers = margin_safe_markdown_tiers(
                sku_id=sku,
                macro_hour=hour,
                base_price=base_price,
                unit_cogs=state.I_t.unit_cogs[sku],
                previous_markdown=prev_d,
                tariff=self.tariff,
                enforce_margin_shield=self.enforce_margin_shield,
                action_shield=self.action_shield,
            )
            best_d = tiers[0]
            best_score = -math.inf
            sku_req = rebalances.get(sku, (0, 0, 0, 0, 0))
            for d_cand in tiers:
                score = self._score_single_sku_candidate(
                    state=state,
                    sku=sku,
                    d_cand=d_cand,
                    rebalance_req=sku_req,
                    hour=hour,
                )
                if score > best_score:
                    best_score = score
                    best_d = d_cand
            chosen_markdowns[sku] = best_d

        return KallistoMacroAction(
            macro_hour=hour,
            markdown_depths=chosen_markdowns,
            rebalance_requests=rebalances,
            propensity=1.0,
            policy_name="ParametricMarkupCFA",
        )

    @staticmethod
    def calibrate_with_boed(
        *,
        candidate_thetas: list[tuple[float, float, float]],
        evaluator_fn: Callable[[tuple[float, float, float]], float],
        n_rounds: int = 6,
    ) -> tuple[tuple[float, float, float], float]:
        """Calibrate CFA theta vector via CFABayesianOEDOptimizer D-optimality."""
        if not candidate_thetas:
            raise ValueError("candidate_thetas must be non-empty")
        oed = CFABayesianOEDOptimizer(
            candidate_thetas=[list(th) for th in candidate_thetas],
            prior_mean_scalar=0.0,
            prior_variance_scalar=10.0,
            noise_variance=1.0,
            length_scale=0.5,
        )
        x_mat = np.asarray(candidate_thetas, dtype=float)
        r_prior = np.eye(x_mat.shape[1], dtype=float)
        _report = WeightedBayesLinearDesignCriterion.evaluate(
            design_matrix_X=x_mat,
            prior_precision_R=r_prior,
            noise_variance_sigma2=1.0,
        )
        best_theta = candidate_thetas[0]
        best_score = -math.inf
        rounds = min(n_rounds, len(candidate_thetas))
        for _ in range(rounds):
            arm_idx, _score = oed.select_next_experiment_optimality(criterion="D")
            theta = candidate_thetas[arm_idx]
            perf = float(evaluator_fn(theta))
            oed.record_simulation_outcome(arm_idx, perf)
            if perf > best_score:
                best_score = perf
                best_theta = theta
        return best_theta, best_score
