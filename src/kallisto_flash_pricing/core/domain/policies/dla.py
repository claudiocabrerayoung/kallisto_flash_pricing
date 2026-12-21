"""Class 4 Direct Lookahead Approximation (DLA): Causal-Prefix HiGHS Receding-Horizon Policy.

Subclasses DLAPolicy and solves remaining-horizon continuous LP relaxations strictly over
causal state F_t (zero future shock leakage) via SciPyHiGHSSolver. Extracts LP shadow prices
(profit-clipped via FlashActionShield) to guide Hamilton water-filling replenishment.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import math
from typing import Any

from kallisto_flash_pricing._kernels.core.bridging_framework import PolicyClass
from kallisto_flash_pricing._kernels.core.policies.meta_classes import DLAPolicy
from kallisto_flash_pricing._kernels.core.powell_core import PreDecisionState
from kallisto_flash_pricing._kernels.domains.optimization_solvers import SciPyHiGHSSolver
from kallisto_flash_pricing.core.domain.action_shield import FlashActionShield
from kallisto_flash_pricing.core.domain.constants import (
    DEFAULT_TARIFF_SCHEDULE,
    KallistoTariffSchedule,
)
from kallisto_flash_pricing.core.domain.umf_engine import (
    KallistoMacroAction,
    KallistoPreDecisionState,
    KallistoSystemModel,
    margin_safe_markdown_tiers,
)


class RollingHorizonDLA(DLAPolicy[KallistoMacroAction]):
    """Causal-prefix receding-horizon LP/MPC lookahead powered by SciPyHiGHSSolver.

    Supports MILP/LP-to-CFA parameterization (DeJans Jr., 2025) via ``theta_buffer`` and
    optional Lagrangian guardrails ``(lambda_overhang, lambda_brand)``:
    - ``theta_buffer = 0.0``: untuned myopic certainty-equivalent lookahead (baseline).
    - ``theta_buffer > 0.0``: receding-horizon LP-CFA adding continuation value beyond the
      lookahead window and a reference-price erosion guard proportional to remaining horizon share.
    """

    def __init__(
        self,
        *,
        system_model: KallistoSystemModel,
        lookahead_horizon: int = 6,
        theta_buffer: float = 0.0,
        lambda_overhang: float = 0.0,
        lambda_brand: float = 0.0,
        enforce_margin_shield: bool = True,
        policy_name_override: str | None = None,
        tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE,
        action_shield: FlashActionShield | None = None,
    ) -> None:
        super().__init__(lookahead_horizon=lookahead_horizon)
        if not math.isfinite(theta_buffer) or theta_buffer < 0.0:
            raise ValueError(f"theta_buffer must be finite and >= 0.0, got {theta_buffer!r}")
        if not math.isfinite(lambda_overhang) or lambda_overhang < 0.0:
            raise ValueError(f"lambda_overhang must be finite >= 0, got {lambda_overhang!r}")
        if not math.isfinite(lambda_brand) or lambda_brand < 0.0:
            raise ValueError(f"lambda_brand must be finite >= 0, got {lambda_brand!r}")
        self.system_model = system_model
        self.theta_buffer = float(theta_buffer)
        self.lambda_overhang = float(lambda_overhang)
        self.lambda_brand = float(lambda_brand)
        self.enforce_margin_shield = bool(enforce_margin_shield)
        self.policy_name = policy_name_override or "RollingHorizonDLA"
        self.tariff = tariff
        self.action_shield = action_shield or FlashActionShield()
        self.last_shadow_prices: dict[str, float] = {}

    @property
    def policy_class(self) -> PolicyClass:
        return PolicyClass.DLA

    def _solve_sku_lookahead_lp(
        self,
        *,
        state: KallistoPreDecisionState,
        sku_id: str,
        current_hour: int,
        markdown_depth: float,
    ) -> tuple[float, list[float]]:
        """Solve remaining-horizon LP strictly from causal F_t expectations via HiGHS."""
        horizon = state.I_t.campaign_horizon_hours
        eff_h = min(self.lookahead_horizon, max(1, horizon - current_hour))
        p0 = state.I_t.base_prices[sku_id]
        eff_p = round(p0 * (1.0 - markdown_depth), 2)
        net_p = eff_p * (1.0 - self.tariff.return_reserve_gamma)
        cogs = state.I_t.unit_cogs[sku_id]
        salvage = p0 * self.tariff.salvage_value_ratio
        comp_p = state.I_t.competitor_prices[sku_id]
        ref_st = state.I_t.reference_states[sku_id]
        elas = state.B_t.elasticity_means[sku_id]

        solver = SciPyHiGHSSolver(method="highs")
        solver.build_model(f"kallisto_dla_{sku_id}_h{current_hour}")
        obj: dict[str, float] = {}

        total_init_pool = float(state.R_t.zone_states[(0, sku_id)].atp_units)
        zone_inits = [float(state.R_t.zone_states[(z, sku_id)].atp_units) for z in range(1, 6)]
        total_sku_stock = total_init_pool + sum(zone_inits)
        rem_total_hours = max(1, horizon - current_hour)
        terminal_weight = float(eff_h) / float(rem_total_hours)
        # Network-wide mass-conservation identity:
        #   -w_term * lambda_overhang * (R_tot - sum(sl + sp))
        # prevents evading overhang penalties by dumping Pool 0 stock into zones via tr_z.
        overhang_unit_bonus = terminal_weight * self.lambda_overhang
        total_pool_expr: dict[str, float] = {}

        for z in range(1, 6):
            zone_sales_expr: dict[str, float] = {}
            margin_local = (
                net_p - cogs - self.tariff.pick_cost_for_zone(z) - self.tariff.ship_cost_for_zone(z)
            )
            margin_pool = (
                net_p - cogs - self.tariff.pick_cost_for_zone(0) - self.tariff.ship_cost_for_zone(0)
            )
            for step in range(eff_h):
                h_abs = current_hour + step
                diurnal = self.system_model.diurnal_intensity(h_abs, horizon)
                demand = self.system_model.compute_expected_demand_rate(
                    sku_id=sku_id,
                    zone_index=z,
                    effective_price=eff_p,
                    base_price=p0,
                    reference_state=ref_st,
                    competitor_price=comp_p,
                    base_rate=state.B_t.arrival_rate_estimates[(z, sku_id)],
                    diurnal_multiplier=diurnal,
                    elasticity=elas,
                )
                vl = f"sl_{step}_{z}"
                vp = f"sp_{step}_{z}"
                solver.add_variable(vl, lower_bound=0.0, upper_bound=demand)
                solver.add_variable(vp, lower_bound=0.0, upper_bound=demand)
                obj[vl] = (
                    margin_local
                    + self.tariff.zone_holding_per_hour * float(eff_h - step)
                    + overhang_unit_bonus
                )
                obj[vp] = (
                    margin_pool
                    + self.tariff.pool_holding_per_hour * float(eff_h - step)
                    + overhang_unit_bonus
                )
                solver.add_constraint({vl: 1.0, vp: 1.0}, "<=", demand, name=f"dem_{step}_{z}")
                zone_sales_expr[vl] = 1.0
                total_pool_expr[vp] = 1.0
            vr = f"tr_{z}"
            solver.add_variable(vr, lower_bound=0.0, upper_bound=total_init_pool)
            zone_sales_expr[vr] = -1.0
            solver.add_constraint(zone_sales_expr, "<=", zone_inits[z - 1], name=f"zcap_{z}")
            total_pool_expr[vr] = 1.0
            obj[vr] = -self.tariff.zone_holding_per_hour * 0.5

        solver.add_constraint(total_pool_expr, "<=", total_init_pool, name="pool_cap")
        pool_use_total = dict(total_pool_expr)
        v_rem_pool = "rem_pool"
        solver.add_variable(v_rem_pool, lower_bound=0.0, upper_bound=total_init_pool)
        pool_use_total[v_rem_pool] = 1.0
        solver.add_constraint(pool_use_total, "==", total_init_pool, name="pool_bal")
        if self.theta_buffer > 0.0:
            min_fulfill = min(
                self.tariff.pick_cost_for_zone(z) + self.tariff.ship_cost_for_zone(z)
                for z in range(6)
            )
            full_price_unit_margin = max(
                0.0, p0 * (1.0 - self.tariff.return_reserve_gamma) - cogs - min_fulfill
            )
            continuation_credit = (
                (1.0 - terminal_weight) * self.theta_buffer * full_price_unit_margin
            )
            erosion_guard = (1.0 - terminal_weight) * self.theta_buffer * 0.5 * p0 * markdown_depth
            obj[v_rem_pool] = (
                terminal_weight * (salvage - cogs) + continuation_credit - erosion_guard
            )
        else:
            obj[v_rem_pool] = salvage - cogs

        solver.set_objective(obj, maximize=True)
        res = solver.solve()
        if res["status"] != "OPTIMAL":
            return 0.0, [0.0, 0.0, 0.0, 0.0, 0.0]

        shadow = res.get("shadow_prices", {})
        for k, v in shadow.items():
            self.last_shadow_prices[f"{sku_id}:{k}"] = float(v)

        vars_out = res.get("variables", {})
        transfers = [max(0.0, float(vars_out.get(f"tr_{z}", 0.0))) for z in range(1, 6)]
        lp_score = float(res["objective_value"]) - overhang_unit_bonus * total_sku_stock
        if self.lambda_brand > 0.0:
            rem_f = self.tariff.reference_smoothing_eta**rem_total_hours
            r_proj = rem_f * ref_st.reference_price + (1.0 - rem_f) * eff_p
            erosion_proj = max(0.0, (p0 - r_proj) / p0)
            excess_erosion = max(0.0, erosion_proj - 0.18)
            lp_score -= self.lambda_brand * excess_erosion * max(1.0, total_sku_stock)
        return lp_score, transfers

    def solve_lookahead_model(
        self,
        state: PreDecisionState[Any, Any, Any],
        feasible_actions: list[KallistoMacroAction],
        t: int,
    ) -> KallistoMacroAction:
        """Select optimal causal lookahead action via HiGHS LP over remaining horizon."""
        if not isinstance(state, KallistoPreDecisionState):
            raise TypeError(f"Expected KallistoPreDecisionState, got {type(state).__name__}")
        if feasible_actions:
            best_a = feasible_actions[0]
            best_v = -math.inf
            for a in feasible_actions:
                total_v = sum(
                    self._solve_sku_lookahead_lp(
                        state=state,
                        sku_id=sku,
                        current_hour=t,
                        markdown_depth=a.markdown_depths.get(sku, state.I_t.current_markdowns[sku]),
                    )[0]
                    for sku in state.I_t.base_prices
                )
                if total_v > best_v:
                    best_v = total_v
                    best_a = a
            return best_a

        chosen_md: dict[str, float] = {}
        rebalances: dict[str, tuple[int, int, int, int, int]] = {}
        for sku, base_price in state.I_t.base_prices.items():
            prev_d = state.I_t.current_markdowns[sku]
            tiers = margin_safe_markdown_tiers(
                sku_id=sku,
                macro_hour=t,
                base_price=base_price,
                unit_cogs=state.I_t.unit_cogs[sku],
                previous_markdown=prev_d,
                tariff=self.tariff,
                enforce_margin_shield=self.enforce_margin_shield,
                action_shield=self.action_shield,
            )
            best_d = tiers[0]
            best_val = -math.inf
            best_transfers = [0.0, 0.0, 0.0, 0.0, 0.0]
            for d_cand in tiers:
                val, transfers = self._solve_sku_lookahead_lp(
                    state=state,
                    sku_id=sku,
                    current_hour=t,
                    markdown_depth=d_cand,
                )
                if val > best_val:
                    best_val = val
                    best_d = d_cand
                    best_transfers = transfers
            chosen_md[sku] = best_d
            reqs = tuple(round(tr * 0.85) for tr in best_transfers)
            rebalances[sku] = (reqs[0], reqs[1], reqs[2], reqs[3], reqs[4])

        return KallistoMacroAction(
            macro_hour=t,
            markdown_depths=chosen_md,
            rebalance_requests=rebalances,
            propensity=1.0,
            policy_name=self.policy_name,
        )

    def get_action(
        self,
        state: PreDecisionState[Any, Any, Any],
        feasible_actions: list[KallistoMacroAction] | None = None,
        t: int = 0,
    ) -> KallistoMacroAction:
        """Compute causal-prefix receding-horizon action at macro hour t."""
        if not isinstance(state, KallistoPreDecisionState):
            raise TypeError(f"Expected KallistoPreDecisionState, got {type(state).__name__}")
        hour = state.I_t.macro_hour if t == 0 else t
        return self.solve_lookahead_model(state, feasible_actions or [], hour)
