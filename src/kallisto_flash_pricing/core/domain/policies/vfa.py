"""Class 3 Value Function Approximation (VFA): Godfrey-Powell Concave Adaptive Value Estimation.

Subclasses VFAPolicy and integrates PiecewiseLinearCaveApproximator to maintain monotonically
non-increasing marginal resource value slopes across (zone, sku) buckets, updating from
realized marginal revenue/salvage subgradients.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from kallisto_flash_pricing._kernels.core.adp_solvers import PiecewiseLinearCaveApproximator
from kallisto_flash_pricing._kernels.core.bridging_framework import PolicyClass
from kallisto_flash_pricing._kernels.core.policies.meta_classes import VFAPolicy
from kallisto_flash_pricing._kernels.core.powell_core import PostDecisionState, PreDecisionState
from kallisto_flash_pricing.core.domain.action_shield import FlashActionShield
from kallisto_flash_pricing.core.domain.allotment_domain import compute_hamilton_water_filling
from kallisto_flash_pricing.core.domain.constants import (
    DEFAULT_TARIFF_SCHEDULE,
    KallistoTariffSchedule,
)
from kallisto_flash_pricing.core.domain.umf_engine import (
    KallistoMacroAction,
    KallistoPostDecisionState,
    KallistoPreDecisionState,
    KallistoProblem,
    KallistoSystemModel,
    margin_safe_markdown_tiers,
)


class CaveInventoryVFA(VFAPolicy[KallistoMacroAction]):
    """Separable piecewise-linear concave CAVE VFA backed by vendored adp_solvers."""

    def __init__(
        self,
        *,
        system_model: KallistoSystemModel,
        sku_ids: Sequence[str],
        base_prices: dict[str, float],
        max_stock_per_node: float = 200.0,
        init_slope_scale: float = 1.0,
        release_fraction: float = 0.35,
        update_alpha: float = 0.10,
        lambda_overhang: float = 0.0,
        lambda_brand: float = 0.0,
        enforce_margin_shield: bool = True,
        tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE,
        action_shield: FlashActionShield | None = None,
    ) -> None:
        if not math.isfinite(init_slope_scale) or init_slope_scale <= 0.0:
            raise ValueError(f"init_slope_scale must be finite > 0, got {init_slope_scale!r}")
        if not math.isfinite(release_fraction) or not (0.0 < release_fraction <= 1.0):
            raise ValueError(f"release_fraction must be in (0, 1], got {release_fraction!r}")
        if not math.isfinite(update_alpha) or not (0.0 < update_alpha <= 1.0):
            raise ValueError(f"update_alpha must be in (0, 1], got {update_alpha!r}")
        if not math.isfinite(lambda_overhang) or lambda_overhang < 0.0:
            raise ValueError(f"lambda_overhang must be finite >= 0, got {lambda_overhang!r}")
        if not math.isfinite(lambda_brand) or lambda_brand < 0.0:
            raise ValueError(f"lambda_brand must be finite >= 0, got {lambda_brand!r}")
        problem = KallistoProblem(system_model, tariff)
        super().__init__(problem=problem, system_model=system_model)
        self.kallisto_model = system_model
        self.kallisto_problem = problem
        self.tariff = tariff
        self.sku_ids = tuple(sku_ids)
        self.init_slope_scale = float(init_slope_scale)
        self.release_fraction = float(release_fraction)
        self.update_alpha = float(update_alpha)
        self.lambda_overhang = float(lambda_overhang)
        self.lambda_brand = float(lambda_brand)
        self.enforce_margin_shield = bool(enforce_margin_shield)
        self.action_shield = action_shield or FlashActionShield()
        self.approximators: dict[tuple[int, str], PiecewiseLinearCaveApproximator] = {}
        for sku in sku_ids:
            p0 = base_prices[sku]
            salvage_slope = p0 * tariff.salvage_value_ratio
            for z in range(6):
                loc_bonus = 3.5 if z > 0 else 0.0
                init_slope = max(0.0, (p0 * 0.55 - p0 * tariff.cogs_ratio) + loc_bonus)
                init_slope = max(init_slope, salvage_slope * 0.25) * self.init_slope_scale
                self.approximators[(z, sku)] = PiecewiseLinearCaveApproximator(
                    domain_min=0.0,
                    domain_max=max_stock_per_node,
                    initial_slope=init_slope,
                    base_value=0.0,
                )

    @property
    def policy_class(self) -> PolicyClass:
        return PolicyClass.VFA

    def verify_all_concave(self) -> bool:
        """Verify INV-06 concavity across every (zone, sku) CAVE value curve."""
        return all(approx.is_concave() for approx in self.approximators.values())

    def approximate_value(self, post_state: PostDecisionState[Any, Any, Any], t: int) -> float:
        """Evaluate separable sum_z,i V_hat_{z,i}(R^x_{z,i}) via CAVE static evaluator."""
        if not isinstance(post_state, KallistoPostDecisionState):
            raise TypeError(f"Expected KallistoPostDecisionState, got {type(post_state).__name__}")
        horizon = max(1, post_state.I_x_t.campaign_horizon_hours)
        horizon_factor = max(0.10, float(horizon - t) / float(horizon))
        ordered_approx: list[PiecewiseLinearCaveApproximator] = []
        ordered_counts: list[float] = []
        for sku in self.sku_ids:
            for z in range(6):
                ordered_approx.append(self.approximators[(z, sku)])
                ordered_counts.append(float(post_state.R_x_t.zone_states[(z, sku)].on_hand_units))
        return horizon_factor * PiecewiseLinearCaveApproximator.evaluate_separable(
            ordered_approx, ordered_counts
        )

    def expected_continuation_value(
        self,
        post_state: KallistoPostDecisionState,
        t: int,
    ) -> float:
        """Evaluate CAVE value on expected post-sales remaining stock at end of hour t."""
        horizon = max(1, post_state.I_x_t.campaign_horizon_hours)
        remaining_hours = max(0, horizon - 1 - t)
        horizon_factor = float(remaining_hours) / float(horizon)
        ordered_approx: list[PiecewiseLinearCaveApproximator] = []
        ordered_counts: list[float] = []
        terminal_nrv = 0.0

        for sku in self.sku_ids:
            p0 = post_state.I_x_t.base_prices[sku]
            d_t = post_state.I_x_t.current_markdowns[sku]
            eff_p = round(p0 * (1.0 - d_t), 2)
            cogs = post_state.I_x_t.unit_cogs[sku]
            salvage_minus_cogs = p0 * self.tariff.salvage_value_ratio - cogs
            comp_p = post_state.I_x_t.competitor_prices[sku]
            ref_st = post_state.I_x_t.reference_states[sku]
            elas = post_state.B_x_t.elasticity_means[sku]

            pool_on = float(post_state.R_x_t.zone_states[(0, sku)].on_hand_units)
            pool_avail = float(post_state.R_x_t.zone_states[(0, sku)].atp_units)
            pool_sold = 0.0
            zone_rems: list[float] = []
            for z in range(1, 6):
                rate = self.kallisto_model.compute_expected_demand_rate(
                    sku_id=sku,
                    zone_index=z,
                    effective_price=eff_p,
                    base_price=p0,
                    reference_state=ref_st,
                    competitor_price=comp_p,
                    base_rate=post_state.B_x_t.arrival_rate_estimates[(z, sku)],
                    diurnal_multiplier=post_state.I_x_t.diurnal_multiplier,
                    elasticity=elas,
                )
                z_on = float(post_state.R_x_t.zone_states[(z, sku)].on_hand_units)
                z_avail = float(post_state.R_x_t.zone_states[(z, sku)].atp_units)
                exp_local = min(rate, z_avail)
                exp_rem = max(0.0, rate - exp_local) * 0.70
                exp_pool = min(exp_rem, pool_avail)
                pool_avail -= exp_pool
                pool_sold += exp_pool
                zone_rems.append(max(0.0, z_on - exp_local))

            pool_post = max(0.0, pool_on - pool_sold)
            ordered_approx.append(self.approximators[(0, sku)])
            ordered_counts.append(pool_post)
            rem_total = pool_post
            for z_idx, z_rem in enumerate(zone_rems, start=1):
                ordered_approx.append(self.approximators[(z_idx, sku)])
                ordered_counts.append(z_rem)
                rem_total += z_rem
            terminal_nrv += (
                (1.0 - horizon_factor) * (salvage_minus_cogs - self.lambda_overhang) * rem_total
            )
            if self.lambda_brand > 0.0:
                rem_h = max(1, horizon - t)
                rem_f = self.tariff.reference_smoothing_eta**rem_h
                r_proj = rem_f * ref_st.reference_price + (1.0 - rem_f) * eff_p
                erosion_proj = max(0.0, (p0 - r_proj) / p0)
                excess_erosion = max(0.0, erosion_proj - 0.18)
                terminal_nrv -= self.lambda_brand * excess_erosion * max(1.0, rem_total)

        cave_future = horizon_factor * PiecewiseLinearCaveApproximator.evaluate_separable(
            ordered_approx, ordered_counts
        )
        return cave_future + terminal_nrv

    def observe_and_update_slopes(
        self,
        *,
        zone_index: int,
        sku_id: str,
        stock_level: float,
        pi_minus: float,
        pi_plus: float,
        alpha: float = 0.20,
    ) -> bool:
        """Update CAVE slopes using Godfrey-Powell sample subgradients and verify concavity."""
        approx = self.approximators[(zone_index, sku_id)]
        approx.update(
            s=stock_level,
            pi_minus=pi_minus,
            pi_plus=pi_plus,
            alpha=alpha,
            epsilon_minus=2.0,
            epsilon_plus=2.0,
        )
        return approx.is_concave()

    def _compute_cave_rebalances(
        self,
        state: KallistoPreDecisionState,
    ) -> dict[str, tuple[int, int, int, int, int]]:
        """Allocate pool units toward zones with highest marginal CAVE shadow value."""
        rebalances: dict[str, tuple[int, int, int, int, int]] = {}
        for sku in state.I_t.base_prices:
            pool_atp = state.R_t.zone_states[(0, sku)].atp_units
            if pool_atp <= 0:
                rebalances[sku] = (0, 0, 0, 0, 0)
                continue
            marginal_gains: list[float] = []
            pool_val_diff = self.approximators[(0, sku)].evaluate(float(pool_atp)) - (
                self.approximators[(0, sku)].evaluate(float(max(0, pool_atp - 1)))
            )
            for z in range(1, 6):
                z_on = float(state.R_t.zone_states[(z, sku)].on_hand_units)
                z_gain = self.approximators[(z, sku)].evaluate(z_on + 1.0) - self.approximators[
                    (z, sku)
                ].evaluate(z_on)
                demand_pull = state.B_t.arrival_rate_estimates[(z, sku)] / (1.0 + z_on)
                net_gain = max(0.0, z_gain - pool_val_diff + demand_pull)
                marginal_gains.append(net_gain)
            total_gain = sum(marginal_gains)
            if total_gain <= 1e-9:
                rebalances[sku] = (0, 0, 0, 0, 0)
            else:
                release = round(pool_atp * self.release_fraction)
                reqs = tuple(round(release * g / total_gain) for g in marginal_gains)
                rebalances[sku] = (reqs[0], reqs[1], reqs[2], reqs[3], reqs[4])
        return rebalances

    def _score_single_sku_candidate(
        self,
        *,
        state: KallistoPreDecisionState,
        sku: str,
        d_cand: float,
        post_pool_oh: int,
        post_pool_alloc: int,
        post_zone_oh: tuple[int, int, int, int, int],
        post_zone_alloc: tuple[int, int, int, int, int],
        hour: int,
    ) -> float:
        """Score one SKU's exact additive immediate + CAVE continuation value in O(1) SKUs."""
        horizon = max(1, state.I_t.campaign_horizon_hours)
        remaining_hours = max(0, horizon - 1 - hour)
        horizon_factor = float(remaining_hours) / float(horizon)

        p0 = state.I_t.base_prices[sku]
        eff_p = round(p0 * (1.0 - d_cand), 2)
        net_p = eff_p * (1.0 - self.tariff.return_reserve_gamma)
        cogs = state.I_t.unit_cogs[sku]
        salvage_minus_cogs = p0 * self.tariff.salvage_value_ratio - cogs
        comp_p = state.I_t.competitor_prices[sku]
        ref_st = state.I_t.reference_states[sku]
        elas = state.B_t.elasticity_means[sku]

        pool_on = float(post_pool_oh)
        pool_avail_imm = float(max(0, post_pool_oh - post_pool_alloc))
        pool_avail_cont = pool_avail_imm
        pool_sold = 0.0
        expected_rev = 0.0
        expected_var_cost = 0.0
        holding_sku = self.tariff.holding_cost_for_zone(0) * post_pool_oh
        zone_rems: list[float] = []

        for z in range(1, 6):
            z_on_int = post_zone_oh[z - 1]
            z_on = float(z_on_int)
            z_avail = float(max(0, z_on_int - post_zone_alloc[z - 1]))
            holding_sku += self.tariff.holding_cost_for_zone(z) * z_on_int
            rate = self.kallisto_model.compute_expected_demand_rate(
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

            exp_pool_imm = min(exp_rem, pool_avail_imm)
            pool_avail_imm -= exp_pool_imm
            expected_rev += (exp_local + exp_pool_imm) * net_p
            expected_var_cost += exp_local * (
                cogs + self.tariff.pick_cost_for_zone(z) + self.tariff.ship_cost_for_zone(z)
            )
            expected_var_cost += exp_pool_imm * (
                cogs + self.tariff.pick_cost_for_zone(0) + self.tariff.ship_cost_for_zone(0)
            )

            exp_pool_cont = min(exp_rem, pool_avail_cont)
            pool_avail_cont -= exp_pool_cont
            pool_sold += exp_pool_cont
            zone_rems.append(max(0.0, z_on - exp_local))

        imm_reward_sku = expected_rev - expected_var_cost - holding_sku
        pool_post = max(0.0, pool_on - pool_sold)
        cave_sum = self.approximators[(0, sku)].evaluate(pool_post)
        rem_total = pool_post
        for z_idx, z_rem in enumerate(zone_rems, start=1):
            cave_sum += self.approximators[(z_idx, sku)].evaluate(z_rem)
            rem_total += z_rem

        terminal_nrv = (
            (1.0 - horizon_factor) * (salvage_minus_cogs - self.lambda_overhang) * rem_total
        )
        if self.lambda_brand > 0.0:
            rem_h = max(1, horizon - hour)
            rem_f = self.tariff.reference_smoothing_eta**rem_h
            r_proj = rem_f * ref_st.reference_price + (1.0 - rem_f) * eff_p
            erosion_proj = max(0.0, (p0 - r_proj) / p0)
            excess_erosion = max(0.0, erosion_proj - 0.18)
            terminal_nrv -= self.lambda_brand * excess_erosion * max(1.0, rem_total)

        return imm_reward_sku + horizon_factor * cave_sum + terminal_nrv

    def get_action(
        self,
        state: PreDecisionState[Any, Any, Any],
        feasible_actions: list[KallistoMacroAction] | None = None,
        t: int = 0,
    ) -> KallistoMacroAction:
        """Select argmax_x [C(S_t, x) + V_bar_t(S^x_t)] using concave CAVE continuation."""
        if not isinstance(state, KallistoPreDecisionState):
            raise TypeError(f"Expected KallistoPreDecisionState, got {type(state).__name__}")
        hour = state.I_t.macro_hour if t == 0 else t
        if feasible_actions:
            best_a = feasible_actions[0]
            best_q = -math.inf
            for cand in feasible_actions:
                imm = self.kallisto_problem.contribution(state, cand, hour)
                post_st = self.kallisto_model.decision_transition(state, cand, hour)
                q_val = imm + self.expected_continuation_value(post_st, hour)
                if q_val > best_q:
                    best_q = q_val
                    best_a = cand
            return best_a

        rebalances = self._compute_cave_rebalances(state)
        chosen_md = dict(state.I_t.current_markdowns)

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
            pool_st = state.R_t.zone_states[(0, sku)]
            reqs = rebalances.get(sku, (0, 0, 0, 0, 0))
            rationed = compute_hamilton_water_filling(
                pool_stock=pool_st.atp_units,
                requested_allocations=reqs,
            )
            post_pool_oh = pool_st.on_hand_units - sum(rationed)
            post_zone_oh_list: list[int] = []
            post_zone_alloc_list: list[int] = []
            for z in range(1, 6):
                prev_z = state.R_t.zone_states[(z, sku)]
                post_zone_oh_list.append(prev_z.on_hand_units + rationed[z - 1])
                post_zone_alloc_list.append(prev_z.allocated_units)
            post_zone_oh = (
                post_zone_oh_list[0],
                post_zone_oh_list[1],
                post_zone_oh_list[2],
                post_zone_oh_list[3],
                post_zone_oh_list[4],
            )
            post_zone_alloc = (
                post_zone_alloc_list[0],
                post_zone_alloc_list[1],
                post_zone_alloc_list[2],
                post_zone_alloc_list[3],
                post_zone_alloc_list[4],
            )

            best_d = tiers[0]
            best_q = -math.inf
            for d_cand in tiers:
                q_val = self._score_single_sku_candidate(
                    state=state,
                    sku=sku,
                    d_cand=d_cand,
                    post_pool_oh=post_pool_oh,
                    post_pool_alloc=pool_st.allocated_units,
                    post_zone_oh=post_zone_oh,
                    post_zone_alloc=post_zone_alloc,
                    hour=hour,
                )
                if q_val > best_q:
                    best_q = q_val
                    best_d = d_cand
            chosen_md[sku] = best_d

        return KallistoMacroAction(
            macro_hour=hour,
            markdown_depths=chosen_md,
            rebalance_requests=rebalances,
            propensity=1.0,
            policy_name="CaveInventoryVFA",
        )
