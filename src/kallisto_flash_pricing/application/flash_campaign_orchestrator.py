"""Application Composition Root for Project Kallisto.

Coordinates macro/micro campaigns across all 4 Powell Policy Meta-Classes, Action Shield,
GAAP Principal Accounting, Checkout Saga, SRE/ChAP gates, and the fail-closed
GateD30ReadinessReport anti-synthetic capitalization guard.
Zero direct infrastructure imports inside application/.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import poisson

from kallisto_flash_pricing._kernels.core.bridging_framework import PolicyClass
from kallisto_flash_pricing._kernels.domains.optimization_solvers import SciPyHiGHSSolver
from kallisto_flash_pricing.core.domain.action_shield import FlashActionShield
from kallisto_flash_pricing.core.domain.allotment_domain import ZoneAllotmentState
from kallisto_flash_pricing.core.domain.constants import (
    DEFAULT_TARIFF_SCHEDULE,
    DISCRETE_MARKDOWN_TIERS,
    KallistoTariffSchedule,
)
from kallisto_flash_pricing.core.domain.operational_framing import KallistoOperationalFraming
from kallisto_flash_pricing.core.domain.order import FlashSaleOrder
from kallisto_flash_pricing.core.domain.policies import (
    CaveInventoryVFA,
    ParametricMarkupCFA,
    RollingHorizonDLA,
    StaticMarkdownPFA,
)
from kallisto_flash_pricing.core.domain.umf_engine import (
    KallistoCRNPathStep,
    KallistoExogenousShock,
    KallistoHourSettlement,
    KallistoMacroAction,
    KallistoPreDecisionState,
    KallistoSystemModel,
    build_initial_flash_state,
)
from kallisto_flash_pricing.core.services.checkout_saga_service import KallistoShardStore
from kallisto_flash_pricing.core.services.decision_factory_service import (
    KallistoDecisionFactoryReport,
    KallistoDecisionFactoryService,
    KallistoEmpiricalCalibrationProfile,
    KallistoFrontierPoint,
    KallistoPairedProfitComparison,
    KallistoParityAuditSummary,
    KallistoStressMatrixSummary,
)
from kallisto_flash_pricing.core.services.gaap_accounting_service import (
    FlashCampaignGAAPStatement,
    KallistoGAAPAccountingService,
)

_SYNTHETIC_LABEL_REGEX = re.compile(
    r"(synthetic|demo|fixture|mock|calibrat|simulat|toy|dummy|test)",
    re.IGNORECASE,
)
_OPEN_BENCHMARK_LABEL_REGEX = re.compile(
    r"(open_benchmark|open-benchmark|frn50k|msom_2020|public_benchmark)",
    re.IGNORECASE,
)


def is_synthetic_dataset_label(label: str) -> bool:
    """Return True if a dataset label denotes non-production synthetic/calibration data."""
    return bool(_SYNTHETIC_LABEL_REGEX.search(label))


def is_open_benchmark_dataset_label(label: str) -> bool:
    """Return True if a dataset label denotes historical open academic benchmark data."""
    return bool(_OPEN_BENCHMARK_LABEL_REGEX.search(label))


def _digest_crn_bank(paths: Sequence[Sequence[KallistoCRNPathStep]], tag: str) -> str:
    """Compute deterministic SHA-256 hex digest over a CRN scenario bank."""
    hasher = hashlib.sha256()
    hasher.update(tag.encode("utf-8"))
    for path in paths:
        for step in path:
            u_items = sorted(
                (f"{z}:{s}", round(v, 8)) for (z, s), v in step.arrival_uniforms.items()
            )
            c_items = sorted((s, round(v, 8)) for s, v in step.competitor_shock_factors.items())
            f_items = sorted((z, round(v, 8)) for z, v in step.fallback_accept_rates.items())
            payload = json.dumps(
                [
                    step.macro_hour,
                    u_items,
                    c_items,
                    f_items,
                    step.competitor_crash_ratio,
                    step.carrier_fault_rate,
                ],
                separators=(",", ":"),
            )
            hasher.update(payload.encode("utf-8"))
    return hasher.hexdigest()[:16]


@dataclasses.dataclass(frozen=True, slots=True)
class GateD30ReadinessReport:
    """Fail-closed 3-tier readiness gate separating synthetic, open-benchmark, and live prod."""

    dataset_label: str
    is_synthetic_data: bool
    is_open_benchmark: bool
    campaigns_evaluated: int
    sell_through_efficiency: float
    overhang_ratio_p95: float
    max_reference_price_erosion: float
    p99_micro_checkout_latency_us: float
    empirical_benchmark_certified: bool
    production_capitalization_unlocked: bool
    blocking_reasons: tuple[str, ...]

    @classmethod
    def evaluate(
        cls,
        *,
        dataset_label: str,
        campaigns_evaluated: int,
        sell_through_efficiency: float,
        overhang_ratio_p95: float,
        max_reference_price_erosion: float,
        p99_micro_checkout_latency_us: float,
        is_live_production_merchant_stream: bool | None = None,
        parity_stage2_passed: bool = True,
        parity_verdict: str = "PARITY_PASSED_FIT_TO_RANK",
    ) -> GateD30ReadinessReport:
        """Evaluate operational hurdles + 3-tier epistemic provenance gate."""
        is_synth = is_synthetic_dataset_label(dataset_label)
        is_open = is_open_benchmark_dataset_label(dataset_label)
        is_live = (
            (not is_synth and not is_open)
            if is_live_production_merchant_stream is None
            else bool(is_live_production_merchant_stream)
        )
        hurdle_reasons: list[str] = []
        if campaigns_evaluated < 30:
            hurdle_reasons.append(f"Insufficient campaign sample size: {campaigns_evaluated} < 30.")
        if sell_through_efficiency < 0.96:
            hurdle_reasons.append(f"Sell-through {sell_through_efficiency:.4f} < 0.96 target.")
        if overhang_ratio_p95 > 0.04:
            hurdle_reasons.append(f"p95 overhang {overhang_ratio_p95:.4f} > 0.04 ceiling.")
        if max_reference_price_erosion > 0.18:
            hurdle_reasons.append(
                f"Reference erosion {max_reference_price_erosion:.4f} > 0.18 ceiling."
            )
        if p99_micro_checkout_latency_us > 1500.0:
            hurdle_reasons.append(
                f"p99 micro checkout latency {p99_micro_checkout_latency_us:.1f} us > 1500 us SLA."
            )

        empirical_certified = (not is_synth) and len(hurdle_reasons) == 0

        reasons: list[str] = []
        if is_synth:
            reasons.append(
                f"EVSI=0 anti-synthetic gate: dataset '{dataset_label}' is synthetic/calibration; "
                "real empirical JD.com/Amazon stream in data/raw/ required."
            )
        elif not is_live:
            reasons.append(
                f"Non-live empirical benchmark '{dataset_label}': unlocks open-benchmark "
                "certification only; live 2026+ merchant stream with competitor scrapes required "
                "for production capitalization."
            )
        if not parity_stage2_passed:
            reasons.append(
                f"Stage 2 simulator parity check flagged mismatch ({parity_verdict}); "
                "resolve regime gap before live deployment."
            )
        reasons.extend(hurdle_reasons)

        return cls(
            dataset_label=dataset_label,
            is_synthetic_data=is_synth,
            is_open_benchmark=is_open,
            campaigns_evaluated=campaigns_evaluated,
            sell_through_efficiency=sell_through_efficiency,
            overhang_ratio_p95=overhang_ratio_p95,
            max_reference_price_erosion=max_reference_price_erosion,
            p99_micro_checkout_latency_us=p99_micro_checkout_latency_us,
            empirical_benchmark_certified=empirical_certified,
            production_capitalization_unlocked=(not is_synth) and is_live and len(reasons) == 0,
            blocking_reasons=tuple(reasons),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class PolicyTournamentRow:
    """Verified benchmark metrics for one policy across paired CRN 24h campaigns."""

    policy_name: str
    policy_class: str
    campaigns: int
    mean_net_gaap_cny: float
    mean_recognized_revenue_cny: float
    mean_sell_through: float
    p95_overhang_ratio: float
    max_reference_erosion: float
    mean_regret_vs_oracle_cny: float
    p50_macro_decision_latency_us: float
    p95_macro_decision_latency_us: float
    p99_macro_decision_latency_us: float
    max_macro_decision_latency_us: float
    p99_micro_checkout_latency_us: float


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoTournamentSummary:
    """Complete paired CRN 4-policy + Clairvoyant Oracle + parity-first evaluation results."""

    dataset_label: str
    is_synthetic_calibration: bool
    seed: int
    campaigns: int
    horizon_hours: int
    oracle_mean_net_gaap_cny: float
    champion_policy_name: str
    evpi_cny: float
    vss_vs_pfa_cny: float
    regret_scaling_alpha: float
    rows: tuple[PolicyTournamentRow, ...]
    gate_d30: GateD30ReadinessReport
    decision_factory: KallistoDecisionFactoryReport | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize cleanly into JSON-safe dict for fixtures and CLI export."""
        return dataclasses.asdict(self)


def build_default_hero_catalog() -> tuple[
    tuple[str, ...],
    dict[str, float],
    dict[str, int],
    dict[str, tuple[int, int, int, int, int]],
]:
    """Build deterministic 20-SKU calibration catalog across Pool 0 + 5 regional zones."""
    sku_ids = tuple(f"SKU_{i:02d}" for i in range(1, 21))
    base_prices: dict[str, float] = {}
    pool_stock: dict[str, int] = {}
    zone_stock: dict[str, tuple[int, int, int, int, int]] = {}
    for idx, sku in enumerate(sku_ids):
        base_prices[sku] = float(120 + (idx % 5) * 45 + (idx // 5) * 15)
        # Asymmetric scarcity stress (40% buffer in Pool 0, lean regional staging)
        pool_stock[sku] = 160
        zone_stock[sku] = (24, 24, 24, 24, 24)
    return sku_ids, base_prices, pool_stock, zone_stock


class KallistoClairvoyantOracle:
    """Stock-feasible hindsight-optimal upper bound sharing identical GAAP tariff basis."""

    def __init__(
        self,
        tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE,
        hourly_diurnal_profile: Sequence[float] | None = None,
        fallback_beta_params: tuple[float, float] = (7.0, 3.0),
    ) -> None:
        self.tariff = tariff
        self.hourly_diurnal_profile = (
            tuple(float(v) for v in hourly_diurnal_profile)
            if hourly_diurnal_profile is not None
            else None
        )
        self.fallback_beta_params = fallback_beta_params

    def solve_hindsight_upper_bound(
        self,
        *,
        initial_state: KallistoPreDecisionState,
        realized_shocks: Sequence[KallistoExogenousShock] | None = None,
        crn_path: Sequence[KallistoCRNPathStep] | None = None,
    ) -> float:
        """Solve stock-feasible hindsight LP over CRN elastic quantiles or fixed shocks."""
        if crn_path is None and realized_shocks is None:
            raise ValueError("Either crn_path or realized_shocks must be provided")
        sys_model = KallistoSystemModel(
            self.tariff,
            hourly_diurnal_profile=self.hourly_diurnal_profile,
            fallback_beta_params=self.fallback_beta_params,
        )
        min_hold = min(self.tariff.pool_holding_per_hour, self.tariff.zone_holding_per_hour)
        total_net = 0.0
        horizon = len(crn_path) if crn_path is not None else len(realized_shocks or ())
        for sku, p0 in initial_state.I_t.base_prices.items():
            cogs = initial_state.I_t.unit_cogs[sku]
            salvage = p0 * self.tariff.salvage_value_ratio
            init_total = float(initial_state.R_t.total_on_hand_for_sku(sku))

            solver = SciPyHiGHSSolver(method="highs")
            solver.build_model(f"oracle_{sku}")
            obj: dict[str, float] = {}
            cap_expr: dict[str, float] = {}

            if crn_path is not None:
                prev_comp = initial_state.I_t.competitor_prices[sku]
                ref_upper = initial_state.I_t.reference_states[sku]
                elas = initial_state.B_t.elasticity_means[sku]
                for h, step in enumerate(crn_path):
                    if step.competitor_crash_ratio is not None:
                        comp_p = round(p0 * step.competitor_crash_ratio, 2)
                    else:
                        drift = step.competitor_shock_factors.get(sku, 0.0)
                        comp_p = max(round(p0 * 0.50, 2), round(prev_comp * (1.0 + drift), 2))
                    diurnal_h = sys_model.diurnal_intensity(h, horizon)
                    for z in range(1, 6):
                        min_fulfill = min(
                            self.tariff.pick_cost_for_zone(z) + self.tariff.ship_cost_for_zone(z),
                            self.tariff.pick_cost_for_zone(0) + self.tariff.ship_cost_for_zone(0),
                        )
                        u_val = max(0.001, min(0.999, step.arrival_uniforms[(z, sku)]))
                        base_rate = initial_state.B_t.arrival_rate_estimates[(z, sku)]
                        tier_expr: dict[str, float] = {}
                        for t_idx, d_tier in enumerate(DISCRETE_MARKDOWN_TIERS):
                            eff_p = round(p0 * (1.0 - d_tier), 2)
                            net_p = eff_p * (1.0 - self.tariff.return_reserve_gamma)
                            rate = sys_model.compute_expected_demand_rate(
                                sku_id=sku,
                                zone_index=z,
                                effective_price=eff_p,
                                base_price=p0,
                                reference_state=ref_upper,
                                competitor_price=comp_p,
                                base_rate=base_rate,
                                diurnal_multiplier=diurnal_h,
                                elasticity=elas,
                            )
                            demand = float(max(0, int(poisson.ppf(u_val, rate))))
                            if demand <= 0.0:
                                continue
                            vname = f"x_{h}_{z}_{t_idx}"
                            solver.add_variable(vname, lower_bound=0.0, upper_bound=demand)
                            obj[vname] = net_p - cogs - min_fulfill + min_hold * float(horizon - h)
                            cap_expr[vname] = 1.0
                            tier_expr[vname] = 1.0 / demand
                        if tier_expr:
                            solver.add_constraint(tier_expr, "<=", 1.0, name=f"tier_{h}_{z}")
                    prev_comp = comp_p
                    ref_upper = ref_upper.update_with_market_observation(
                        effective_price=p0,
                        next_hour=min(horizon, h + 1),
                        competitor_price=comp_p,
                        competitor_weight=self.tariff.competitor_anchor_weight,
                    )
            else:
                assert realized_shocks is not None
                for h, shock in enumerate(realized_shocks):
                    eff_p = round(p0 * (1.0 - DISCRETE_MARKDOWN_TIERS[0]), 2)
                    net_p = eff_p * (1.0 - self.tariff.return_reserve_gamma)
                    for z in range(1, 6):
                        demand = float(shock.arrivals_by_zone_sku.get((z, sku), 0))
                        if demand <= 0.0:
                            continue
                        min_fulfill = min(
                            self.tariff.pick_cost_for_zone(z) + self.tariff.ship_cost_for_zone(z),
                            self.tariff.pick_cost_for_zone(0) + self.tariff.ship_cost_for_zone(0),
                        )
                        vname = f"x_{h}_{z}"
                        solver.add_variable(vname, lower_bound=0.0, upper_bound=demand)
                        obj[vname] = net_p - cogs - min_fulfill + min_hold * float(horizon - h)
                        cap_expr[vname] = 1.0

            v_unsold = "unsold_term"
            solver.add_variable(v_unsold, lower_bound=0.0, upper_bound=init_total)
            cap_expr[v_unsold] = 1.0
            obj[v_unsold] = -max(0.0, cogs - salvage)
            solver.add_constraint(cap_expr, "==", init_total, name="mass_bal")
            solver.set_objective(obj, maximize=True)
            res = solver.solve()
            if res["status"] == "OPTIMAL":
                total_net += float(res["objective_value"]) - init_total * min_hold * float(horizon)
        return total_net


class KallistoCampaignOrchestrator:
    """Headless composition root executing full 24h flash campaigns under any Powell policy."""

    def __init__(
        self,
        tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE,
        hourly_diurnal_profile: Sequence[float] | None = None,
        fallback_beta_params: tuple[float, float] = (7.0, 3.0),
    ) -> None:
        self.tariff = tariff
        self.system_model = KallistoSystemModel(
            tariff,
            hourly_diurnal_profile=hourly_diurnal_profile,
            fallback_beta_params=fallback_beta_params,
        )
        self.gaap_service = KallistoGAAPAccountingService(tariff)

    def run_single_campaign(
        self,
        *,
        policy: Any,
        initial_state: KallistoPreDecisionState,
        shocks: Sequence[KallistoExogenousShock] | None = None,
        crn_path: Sequence[KallistoCRNPathStep] | None = None,
        seed: int = 42,
        competitor_crash_hour: int | None = None,
        carrier_fault_rate: float = 0.0,
    ) -> tuple[FlashCampaignGAAPStatement, list[float], list[KallistoExogenousShock]]:
        """Execute one full 24-hour campaign, recording exact macro decision latency (us)."""
        state = initial_state
        horizon = initial_state.I_t.campaign_horizon_hours
        rng = np.random.default_rng(np.random.PCG64(seed))
        settlements: list[KallistoHourSettlement] = []
        latencies_us: list[float] = []
        used_shocks: list[KallistoExogenousShock] = []

        for hour in range(horizon):
            t0 = time.perf_counter()
            action: KallistoMacroAction = policy.get_action(state, None, hour)
            latencies_us.append((time.perf_counter() - t0) * 1e6)

            post_state, _commits, _plans = self.system_model.apply_macro_decision(state, action)
            if crn_path is not None:
                shock = self.system_model.realize_shock_from_crn(post_state, crn_path[hour])
            elif shocks is not None:
                shock = shocks[hour]
            else:
                shock = self.system_model.sample_causal_exogenous_shock(
                    post_state,
                    rng,
                    competitor_crash_hour=competitor_crash_hour,
                    carrier_fault_rate=carrier_fault_rate,
                )
            used_shocks.append(shock)
            state, settlement = self.system_model.exogenous_transition(post_state, shock)
            settlements.append(settlement)

            # Online CAVE slope update from realized marginal unit economics
            if isinstance(policy, CaveInventoryVFA):
                avg_unit_margin = (
                    settlement.recognized_revenue
                    - settlement.cogs_total
                    - settlement.picking_costs
                    - settlement.shipping_costs
                ) / max(1, settlement.units_sold)
                for sku in initial_state.I_t.base_prices:
                    if settlement.units_sold > 0:
                        st_pool = state.R_t.zone_states[(0, sku)].on_hand_units
                        policy.observe_and_update_slopes(
                            zone_index=0,
                            sku_id=sku,
                            stock_level=float(st_pool),
                            pi_minus=max(0.0, avg_unit_margin * 1.05),
                            pi_plus=max(0.0, avg_unit_margin * 0.85),
                            alpha=float(getattr(policy, "update_alpha", 0.10)),
                        )

        statement = self.gaap_service.build_campaign_statement(
            settlements=settlements,
            initial_state=initial_state,
            terminal_state=state,
        )
        return statement, latencies_us, used_shocks


def _estimate_regret_alpha(cumulative_regrets: Sequence[float]) -> float:
    """Estimate OLS log-log scaling exponent alpha in R_T ~ c * T^alpha (Lattimore 2020)."""
    n = len(cumulative_regrets)
    if n < 2:
        return 0.0
    xs: list[float] = []
    ys: list[float] = []
    for idx, reg in enumerate(cumulative_regrets, start=1):
        if reg > 1e-6:
            xs.append(math.log(float(idx)))
            ys.append(math.log(reg))
    if len(xs) < 2:
        return 0.0
    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    slope, _intercept = np.polyfit(x_arr, y_arr, 1)
    return float(slope)


class KallistoGrandTournamentHarness:
    """Paired CRN 4-policy + Clairvoyant Oracle benchmark with fail-closed GateD30 report."""

    def __init__(self, tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE) -> None:
        self.tariff = tariff
        self.orchestrator = KallistoCampaignOrchestrator(tariff)
        self.oracle = KallistoClairvoyantOracle(tariff)
        self.decision_factory = KallistoDecisionFactoryService()

    def _benchmark_micro_checkout_p99_us(
        self,
        *,
        sku_ids: Sequence[str],
        base_prices: dict[str, float],
        pool_stock: dict[str, int],
        zone_stock: dict[str, tuple[int, int, int, int, int]],
    ) -> float:
        """Measure pure-core micro-checkout p99 latency (shield + CAS reserve + GAAP)."""
        init_states: dict[tuple[int, str], ZoneAllotmentState] = {}
        for sku in sku_ids:
            init_states[(0, sku)] = ZoneAllotmentState(0, sku, 0, pool_stock[sku], 0)
            for z in range(1, 6):
                init_states[(z, sku)] = ZoneAllotmentState(z, sku, 0, zone_stock[sku][z - 1], 0)
        shard_store = KallistoShardStore(init_states)
        shield = FlashActionShield()
        gaap = self.orchestrator.gaap_service
        micro_lats: list[float] = []

        for idx in range(48):
            sku = sku_ids[idx % len(sku_ids)]
            z_id = (idx % 5) + 1
            p0 = base_prices[sku]
            order = FlashSaleOrder(
                order_id=f"ORD_BENCH_{idx:04d}",
                customer_id=f"CUST_{idx:04d}",
                campaign_id="CMP_BENCH_2026",
                macro_hour=idx % 24,
                micro_step=idx + 1,
                sku_id=sku,
                category_id="CAT_HERO",
                zone_id=z_id,
                quantity=1,
                listed_base_price=p0,
                applied_markdown=0.10,
                effective_unit_price=round(p0 * 0.90, 2),
                customer_lat=31.23,
                customer_lng=121.47,
                postal_prefix="20001",
                accepts_pool_fallback_hint=True,
            )
            t0 = time.perf_counter()
            z_atp = shard_store.get_state(order.zone_id, order.sku_id).atp_units
            p_atp = shard_store.get_state(0, order.sku_id).atp_units
            target_z = shield.verify_checkout_order(order, z_atp, p_atp)
            reserved, _retries = shard_store.try_reserve_cas(target_z, order.sku_id, order.quantity)
            if reserved:
                shard_store.commit_dispatch_cas(target_z, order.sku_id, order.quantity)
                _ = gaap.evaluate_micro_checkout_contribution(
                    unit_price=order.effective_unit_price,
                    unit_cogs=round(p0 * self.tariff.cogs_ratio, 2),
                    quantity=order.quantity,
                    fulfilled_zone=target_z,
                    is_carrier_dispatched_asc606=True,
                )
            micro_lats.append((time.perf_counter() - t0) * 1e6)

        return float(np.percentile(np.asarray(micro_lats, dtype=float), 99))

    def _run_two_stage_parity_audit(
        self,
        *,
        orchestrator: KallistoCampaignOrchestrator,
        initial_state: KallistoPreDecisionState,
        sku_ids: Sequence[str],
        init_total: dict[str, int],
        held_out_paths: Sequence[Sequence[KallistoCRNPathStep]],
        pfa_held_out_profits: Sequence[float],
        pfa_held_out_gross_revs: Sequence[float],
        calibration_profile: KallistoEmpiricalCalibrationProfile | None,
        seed: int,
    ) -> KallistoParityAuditSummary:
        """Execute non-tautological Two-Stage Simulator Parity Audit before tuning.

        - Stage 1 (``DETERMINISTIC_TRANSITION_REPLAY_CHECK``) verifies deterministic transition
          and accounting replay consistency via an independent ``KallistoSystemModel`` instance
          (note: JD.com MSOM 2020 has no hourly flash-warehouse stock ledger for ERP replay).
        - Stage 2 NEVER compares simulated paths against their own median:
          * Empirical mode (``EMPIRICAL_JD_31DAY_REVENUE``): compares real 31-day scaled JD.com
            Top-5 1P median gross revenue against simulated ``StaticMarkdownPFA`` gross revenues.
          * Synthetic mode (``SYNTHETIC_INDEPENDENT_HOLDOUT_CHECK``): compares an independent
            matched-regime OOS block mean against matched 2-campaign mixed-regime block means
            (or a single no-crash OOS draw when fewer than 4 campaigns are available).
        """
        pfa_replay = StaticMarkdownPFA(initial_total_by_sku=init_total, tariff=self.tariff)
        state = initial_state
        ref_path = held_out_paths[0]
        actual_states: list[float] = []
        replayed_states: list[float] = []
        actual_profits: list[float] = []
        replayed_profits: list[float] = []
        for hour in range(initial_state.I_t.campaign_horizon_hours):
            action = pfa_replay.get_action(state, None, hour)
            post_a, _c1, _p1 = orchestrator.system_model.apply_macro_decision(state, action)
            shock_a = orchestrator.system_model.realize_shock_from_crn(post_a, ref_path[hour])
            next_a, set_a = orchestrator.system_model.exogenous_transition(post_a, shock_a)

            fresh_sys = KallistoSystemModel(
                self.tariff,
                hourly_diurnal_profile=orchestrator.system_model.hourly_diurnal_profile,
                fallback_beta_params=orchestrator.system_model.fallback_beta_params,
            )
            post_b, _c2, _p2 = fresh_sys.apply_macro_decision(state, action)
            next_b, set_b = fresh_sys.exogenous_transition(post_b, shock_a)

            actual_states.append(float(next_a.R_t.total_on_hand_all()))
            replayed_states.append(float(next_b.R_t.total_on_hand_all()))
            prof_a = (
                set_a.recognized_revenue
                - set_a.cogs_total
                - set_a.picking_costs
                - set_a.shipping_costs
                - set_a.holding_costs
            )
            prof_b = (
                set_b.recognized_revenue
                - set_b.cogs_total
                - set_b.picking_costs
                - set_b.shipping_costs
                - set_b.holding_costs
            )
            actual_profits.append(prof_a)
            replayed_profits.append(prof_b)
            state = next_a

        use_empirical = (
            calibration_profile is not None
            and len(calibration_profile.empirical_5sku_scaled_daily_rev_cny) >= 2
            and len(sku_ids) == 5
        )
        if use_empirical and calibration_profile is not None:
            parity_mode = "EMPIRICAL_JD_31DAY_REVENUE"
            hist_ref = float(
                np.median(
                    np.asarray(calibration_profile.empirical_5sku_scaled_daily_rev_cny, dtype=float)
                )
            )
            sim_dist = list(pfa_held_out_gross_revs)
        else:
            parity_mode = "SYNTHETIC_INDEPENDENT_HOLDOUT_CHECK"
            if len(pfa_held_out_profits) >= 4:
                pfa_oos = StaticMarkdownPFA(initial_total_by_sku=init_total, tariff=self.tariff)
                oos_even_path = orchestrator.system_model.sample_crn_path(
                    sku_ids=sku_ids,
                    horizon_hours=initial_state.I_t.campaign_horizon_hours,
                    seed=seed + 777_777,
                    competitor_crash_hour=None,
                )
                oos_odd_path = orchestrator.system_model.sample_crn_path(
                    sku_ids=sku_ids,
                    horizon_hours=initial_state.I_t.campaign_horizon_hours,
                    seed=seed + 777_874,
                    competitor_crash_hour=10,
                )
                oos_even_stmt, _le, _se = orchestrator.run_single_campaign(
                    policy=pfa_oos,
                    initial_state=initial_state,
                    crn_path=oos_even_path,
                )
                oos_odd_stmt, _lo, _so = orchestrator.run_single_campaign(
                    policy=pfa_oos,
                    initial_state=initial_state,
                    crn_path=oos_odd_path,
                )
                hist_ref = 0.5 * (
                    float(oos_even_stmt.net_gaap_contribution)
                    + float(oos_odd_stmt.net_gaap_contribution)
                )
                sim_dist = [
                    0.5 * (pfa_held_out_profits[2 * k] + pfa_held_out_profits[2 * k + 1])
                    for k in range(len(pfa_held_out_profits) // 2)
                ]
            else:
                oos_path = orchestrator.system_model.sample_crn_path(
                    sku_ids=sku_ids,
                    horizon_hours=initial_state.I_t.campaign_horizon_hours,
                    seed=seed + 777_777,
                    competitor_crash_hour=None,
                )
                oos_stmt, _l, _s = orchestrator.run_single_campaign(
                    policy=StaticMarkdownPFA(initial_total_by_sku=init_total, tariff=self.tariff),
                    initial_state=initial_state,
                    crn_path=oos_path,
                )
                hist_ref = float(oos_stmt.net_gaap_contribution)
                sim_dist = list(pfa_held_out_profits)

        diag = self.decision_factory.audit_two_stage_simulator_parity(
            actual_states=actual_states,
            replayed_states=replayed_states,
            actual_profits=actual_profits,
            replayed_profits=replayed_profits,
            historical_actual_profit=hist_ref,
            simulated_path_profits=sim_dist,
        )
        st2 = diag.stage2
        return KallistoParityAuditSummary(
            verdict=diag.verdict.value,
            stage1_passed=diag.stage1.passed,
            stage1_max_abs_state_error=diag.stage1.max_abs_state_error,
            stage1_relative_total_cost_error=diag.stage1.relative_total_cost_error,
            stage2_passed=st2.passed if st2 is not None else False,
            stage2_empirical_pit_quantile=st2.empirical_pit_quantile if st2 is not None else 0.0,
            stage2_planner_override_rate=st2.planner_override_rate if st2 is not None else 0.0,
            parity_mode=parity_mode,
            historical_reference_value=hist_ref,
            simulated_mean_value=float(np.mean(np.asarray(sim_dist, dtype=float))),
            stage1_mode="DETERMINISTIC_TRANSITION_REPLAY_CHECK",
        )

    def _run_out_of_model_stress_matrix(
        self,
        *,
        s0: KallistoPreDecisionState,
        sku_ids: Sequence[str],
        base_prices: dict[str, float],
        init_total: dict[str, int],
        diurnal_profile: Sequence[float] | None,
        fallback_beta: tuple[float, float],
        best_theta: tuple[float, float, float],
        best_vfa_params: tuple[float, float],
        best_dla_buffer: float,
        seed: int,
        stress_paths_count: int,
    ) -> KallistoStressMatrixSummary:
        """Evaluate 5 perturbed out-of-model worlds for ranking flips & minimax regret."""
        flat_diurnal = tuple([1.25] * 24)
        worlds_cfg: list[tuple[str, float, int | None, float, float, Sequence[float] | None]] = [
            ("as_modeled", 1.0, None, 0.0, 1.0, diurnal_profile),
            ("elasticity_minus_25pct", 0.75, None, 0.0, 1.0, diurnal_profile),
            ("rival_crash_35pct", 1.0, 10, 0.0, 0.65, diurnal_profile),
            ("carrier_outage_20pct", 1.0, None, 0.20, 1.0, diurnal_profile),
            ("no_frn50k_transfer_flat_diurnal", 1.0, None, 0.0, 1.0, flat_diurnal),
        ]
        world_policy_profits: dict[str, dict[str, float]] = {}
        world_oracle_profits: dict[str, float] = {}
        vfa_slope_scale, vfa_release_frac = best_vfa_params

        for w_name, elas_mult, crash_hr, fault_rate, crash_factor, w_diurnal in worlds_cfg:
            w_orch = KallistoCampaignOrchestrator(
                self.tariff,
                hourly_diurnal_profile=w_diurnal,
                fallback_beta_params=fallback_beta,
            )
            w_oracle = KallistoClairvoyantOracle(
                self.tariff,
                hourly_diurnal_profile=w_diurnal,
                fallback_beta_params=fallback_beta,
            )
            w_s0 = KallistoPreDecisionState(
                R_t=s0.R_t,
                I_t=(
                    dataclasses.replace(s0.I_t, diurnal_multiplier=float(w_diurnal[0]))
                    if w_diurnal is not None
                    else s0.I_t
                ),
                B_t=dataclasses.replace(
                    s0.B_t,
                    elasticity_means={
                        s: max(0.25, v * elas_mult) for s, v in s0.B_t.elasticity_means.items()
                    },
                ),
            )
            w_paths = [
                w_orch.system_model.sample_crn_path(
                    sku_ids=sku_ids,
                    horizon_hours=24,
                    seed=seed + 50_000 + i * 131,
                    competitor_crash_hour=crash_hr,
                    crash_factor=crash_factor,
                    carrier_fault_rate=fault_rate,
                )
                for i in range(stress_paths_count)
            ]
            world_oracle_profits[w_name] = float(
                np.mean(
                    [
                        w_oracle.solve_hindsight_upper_bound(initial_state=w_s0, crn_path=p)
                        for p in w_paths
                    ]
                )
            )
            w_policies: list[tuple[str, Any]] = [
                (
                    "StaticMarkdownPFA",
                    StaticMarkdownPFA(initial_total_by_sku=init_total, tariff=self.tariff),
                ),
                (
                    "ParametricMarkupCFA",
                    ParametricMarkupCFA(
                        system_model=w_orch.system_model, theta=best_theta, tariff=self.tariff
                    ),
                ),
                (
                    "CaveInventoryVFA",
                    CaveInventoryVFA(
                        system_model=w_orch.system_model,
                        sku_ids=sku_ids,
                        base_prices=base_prices,
                        init_slope_scale=vfa_slope_scale,
                        release_fraction=vfa_release_frac,
                        tariff=self.tariff,
                    ),
                ),
                (
                    "RollingHorizonDLA",
                    RollingHorizonDLA(
                        system_model=w_orch.system_model,
                        lookahead_horizon=6,
                        theta_buffer=best_dla_buffer,
                        tariff=self.tariff,
                    ),
                ),
            ]
            p_map: dict[str, float] = {}
            for pname, pol in w_policies:
                profs = [
                    w_orch.run_single_campaign(policy=pol, initial_state=w_s0, crn_path=p)[
                        0
                    ].net_gaap_contribution
                    for p in w_paths
                ]
                p_map[pname] = float(np.mean(profs))
            world_policy_profits[w_name] = p_map

        _rep, summary = self.decision_factory.evaluate_stress_worlds(
            world_policy_profits,
            world_oracle_profits=world_oracle_profits,
        )
        return summary

    def run_guardrail_efficient_frontier(
        self,
        *,
        campaigns: int = 10,
        seed: int = 2026,
        sku_subset: int = 5,
        dataset_label: str = "EMPIRICAL_OPEN_BENCHMARK_JD_MSOM_2020_FRN50K",
        calibration_profile: KallistoEmpiricalCalibrationProfile | None = None,
        tuned_cfa_theta: tuple[float, float, float] = (0.30, 0.25, 0.35),
        tuned_dla_theta_buffer: float = 0.85,
        lambda_pairs: Sequence[tuple[float, float]] = (
            (0.0, 0.0),
            (20.0, 0.0),
            (50.0, 0.0),
            (50.0, 250.0),
            (50.0, 600.0),
            (80.0, 250.0),
            (120.0, 600.0),
        ),
    ) -> dict[str, Any]:
        """Sweep Lagrangian (lambda_overhang, lambda_brand) frontier on tuned CFA & LP-CFA."""
        if calibration_profile is not None:
            sku_ids = calibration_profile.sku_ids[:sku_subset]
            base_prices = {s: calibration_profile.base_prices[s] for s in sku_ids}
            pool_stock = {s: calibration_profile.initial_pool_stock[s] for s in sku_ids}
            zone_stock = {s: calibration_profile.initial_zone_stock[s] for s in sku_ids}
            diurnal_profile: Sequence[float] | None = calibration_profile.hourly_diurnal_profile
            fallback_beta = (
                calibration_profile.fallback_beta_alpha,
                calibration_profile.fallback_beta_beta,
            )
            arrival_overrides: dict[tuple[int, str], float] | None = {
                (z, s): calibration_profile.arrival_rates_by_zone_sku[(z, s)]
                for s in sku_ids
                for z in range(1, 6)
                if (z, s) in calibration_profile.arrival_rates_by_zone_sku
            }
            elasticity_overrides: dict[str, float] | None = {
                s: calibration_profile.elasticity_by_sku[s]
                for s in sku_ids
                if s in calibration_profile.elasticity_by_sku
            }
        else:
            all_skus, all_prices, all_pool, all_zones = build_default_hero_catalog()
            sku_ids = all_skus[:sku_subset]
            base_prices = {s: all_prices[s] for s in sku_ids}
            pool_stock = {s: all_pool[s] for s in sku_ids}
            zone_stock = {s: all_zones[s] for s in sku_ids}
            diurnal_profile = None
            fallback_beta = (7.0, 3.0)
            arrival_overrides = None
            elasticity_overrides = None

        orchestrator = KallistoCampaignOrchestrator(
            self.tariff,
            hourly_diurnal_profile=diurnal_profile,
            fallback_beta_params=fallback_beta,
        )
        s0 = build_initial_flash_state(
            sku_ids=sku_ids,
            base_prices=base_prices,
            initial_pool_stock=pool_stock,
            initial_zone_stock=zone_stock,
            tariff=self.tariff,
            horizon_hours=24,
            base_arrival_rate=1.45,
            hourly_diurnal_profile=diurnal_profile,
            arrival_rate_overrides=arrival_overrides,
            elasticity_overrides=elasticity_overrides,
            fallback_alpha_overrides=(
                dict.fromkeys(range(1, 6), fallback_beta[0]) if calibration_profile else None
            ),
            fallback_beta_overrides=(
                dict.fromkeys(range(1, 6), fallback_beta[1]) if calibration_profile else None
            ),
        )
        paths = [
            orchestrator.system_model.sample_crn_path(
                sku_ids=sku_ids,
                horizon_hours=24,
                seed=seed + c_idx * 97,
                competitor_crash_hour=10 if (c_idx % 2 == 1) else None,
            )
            for c_idx in range(campaigns)
        ]

        points: list[KallistoFrontierPoint] = []
        for lam_o, lam_b in lambda_pairs:
            candidates: list[tuple[str, Any]] = [
                (
                    "ParametricMarkupCFA",
                    ParametricMarkupCFA(
                        system_model=orchestrator.system_model,
                        theta=tuned_cfa_theta,
                        lambda_overhang=lam_o,
                        lambda_brand=lam_b,
                        enforce_margin_shield=True,
                        tariff=self.tariff,
                    ),
                ),
                (
                    "RecedingHorizonLP_CFA",
                    RollingHorizonDLA(
                        system_model=orchestrator.system_model,
                        lookahead_horizon=6,
                        theta_buffer=tuned_dla_theta_buffer,
                        lambda_overhang=lam_o,
                        lambda_brand=lam_b,
                        enforce_margin_shield=True,
                        policy_name_override="RecedingHorizonLP_CFA",
                        tariff=self.tariff,
                    ),
                ),
            ]
            for pname, pol in candidates:
                stmts = [
                    orchestrator.run_single_campaign(policy=pol, initial_state=s0, crn_path=p)[0]
                    for p in paths
                ]
                mean_net = float(np.mean([s.net_gaap_contribution for s in stmts]))
                mean_st = float(np.mean([s.sell_through_ratio for s in stmts]))
                p95_oh = float(
                    np.percentile(
                        np.asarray([s.unsold_overhang_ratio for s in stmts], dtype=float), 95
                    )
                )
                max_er = float(max(s.max_reference_price_erosion for s in stmts))
                passes = mean_st >= 0.96 and p95_oh <= 0.04 and max_er <= 0.18
                points.append(
                    KallistoFrontierPoint(
                        policy_name=pname,
                        lambda_overhang=float(lam_o),
                        lambda_brand=float(lam_b),
                        mean_net_gaap_cny=mean_net,
                        mean_sell_through=mean_st,
                        p95_overhang_ratio=p95_oh,
                        max_reference_erosion=max_er,
                        passes_operational_hurdles=passes,
                    )
                )

        return {
            "dataset_label": dataset_label,
            "seed": seed,
            "campaigns": campaigns,
            "sku_subset": len(sku_ids),
            "tuned_cfa_theta": list(tuned_cfa_theta),
            "tuned_dla_theta_buffer": float(tuned_dla_theta_buffer),
            "lambda_pairs": [[float(lo), float(lb)] for lo, lb in lambda_pairs],
            "points": [dataclasses.asdict(pt) for pt in points],
        }

    def run_tournament(
        self,
        *,
        campaigns: int = 4,
        seed: int = 2026,
        sku_subset: int = 5,
        dataset_label: str = "SYNTHETIC_CALIBRATION_CATALOG_V1",
        calibration_profile: KallistoEmpiricalCalibrationProfile | None = None,
        train_campaigns: int = 2,
        run_stress_matrix: bool = True,
    ) -> KallistoTournamentSummary:
        """Execute parity-first train/held-out CRN 4-policy + Clairvoyant Oracle tournament."""
        if campaigns < 1:
            raise ValueError("campaigns must be >= 1")
        if train_campaigns < 1:
            raise ValueError("train_campaigns must be >= 1")

        # 0. Method-neutral framing audit (zero solver lenses in problem statement)
        framing = KallistoOperationalFraming.create_canonical_framing()
        frame_audit = self.decision_factory.audit_framing(framing)

        if calibration_profile is not None:
            sku_ids = calibration_profile.sku_ids[:sku_subset]
            base_prices = {s: calibration_profile.base_prices[s] for s in sku_ids}
            pool_stock = {s: calibration_profile.initial_pool_stock[s] for s in sku_ids}
            zone_stock = {s: calibration_profile.initial_zone_stock[s] for s in sku_ids}
            diurnal_profile: Sequence[float] | None = calibration_profile.hourly_diurnal_profile
            fallback_beta = (
                calibration_profile.fallback_beta_alpha,
                calibration_profile.fallback_beta_beta,
            )
            arrival_overrides: dict[tuple[int, str], float] | None = {
                (z, s): calibration_profile.arrival_rates_by_zone_sku[(z, s)]
                for s in sku_ids
                for z in range(1, 6)
                if (z, s) in calibration_profile.arrival_rates_by_zone_sku
            }
            elasticity_overrides: dict[str, float] | None = {
                s: calibration_profile.elasticity_by_sku[s]
                for s in sku_ids
                if s in calibration_profile.elasticity_by_sku
            }
            effective_label = dataset_label
        else:
            all_skus, all_prices, all_pool, all_zones = build_default_hero_catalog()
            sku_ids = all_skus[:sku_subset]
            base_prices = {s: all_prices[s] for s in sku_ids}
            pool_stock = {s: all_pool[s] for s in sku_ids}
            zone_stock = {s: all_zones[s] for s in sku_ids}
            diurnal_profile = None
            fallback_beta = (7.0, 3.0)
            arrival_overrides = None
            elasticity_overrides = None
            effective_label = dataset_label

        init_total = {s: pool_stock[s] + sum(zone_stock[s]) for s in sku_ids}
        orchestrator = KallistoCampaignOrchestrator(
            self.tariff,
            hourly_diurnal_profile=diurnal_profile,
            fallback_beta_params=fallback_beta,
        )
        oracle = KallistoClairvoyantOracle(
            self.tariff,
            hourly_diurnal_profile=diurnal_profile,
            fallback_beta_params=fallback_beta,
        )

        s0 = build_initial_flash_state(
            sku_ids=sku_ids,
            base_prices=base_prices,
            initial_pool_stock=pool_stock,
            initial_zone_stock=zone_stock,
            tariff=self.tariff,
            horizon_hours=24,
            base_arrival_rate=1.45,
            hourly_diurnal_profile=diurnal_profile,
            arrival_rate_overrides=arrival_overrides,
            elasticity_overrides=elasticity_overrides,
            fallback_alpha_overrides=(
                dict.fromkeys(range(1, 6), fallback_beta[0]) if calibration_profile else None
            ),
            fallback_beta_overrides=(
                dict.fromkeys(range(1, 6), fallback_beta[1]) if calibration_profile else None
            ),
        )

        # 1. Distinct TRAIN vs SEALED HELD-OUT CRN scenario banks & incumbent baseline
        train_paths = [
            orchestrator.system_model.sample_crn_path(
                sku_ids=sku_ids,
                horizon_hours=24,
                seed=seed + 100_000 + t_idx * 101,
                competitor_crash_hour=10 if (t_idx % 2 == 1) else None,
            )
            for t_idx in range(train_campaigns)
        ]
        held_out_paths = [
            orchestrator.system_model.sample_crn_path(
                sku_ids=sku_ids,
                horizon_hours=24,
                seed=seed + c_idx * 97,
                competitor_crash_hour=10 if (c_idx % 2 == 1) else None,
            )
            for c_idx in range(campaigns)
        ]
        train_digest = _digest_crn_bank(train_paths, f"train|{seed}|{effective_label}")
        held_out_digest = _digest_crn_bank(held_out_paths, f"held_out|{seed}|{effective_label}")

        oracle_vals = [
            oracle.solve_hindsight_upper_bound(initial_state=s0, crn_path=path)
            for path in held_out_paths
        ]
        micro_p99_us = self._benchmark_micro_checkout_p99_us(
            sku_ids=sku_ids,
            base_prices=base_prices,
            pool_stock=pool_stock,
            zone_stock=zone_stock,
        )

        # Evaluate incumbent baseline (StaticMarkdownPFA) first for parity-first gate
        pfa_pol = StaticMarkdownPFA(initial_total_by_sku=init_total, tariff=self.tariff)
        pfa_stmts: list[FlashCampaignGAAPStatement] = []
        pfa_all_lats: list[float] = []
        pfa_cum_regrets: list[float] = []
        pfa_profits: list[float] = []
        pfa_held_out_gross_revs: list[float] = []
        pfa_running_reg = 0.0
        for c_idx in range(campaigns):
            st, lats, _sh = orchestrator.run_single_campaign(
                policy=pfa_pol,
                initial_state=s0,
                crn_path=held_out_paths[c_idx],
            )
            pfa_stmts.append(st)
            pfa_all_lats.extend(lats)
            pfa_profits.append(st.net_gaap_contribution)
            pfa_held_out_gross_revs.append(st.gross_revenue)
            pfa_running_reg += max(0.0, oracle_vals[c_idx] - st.net_gaap_contribution)
            pfa_cum_regrets.append(pfa_running_reg)
        pfa_lat_arr = np.asarray(pfa_all_lats, dtype=float)
        pfa_overhangs = np.asarray([s.unsold_overhang_ratio for s in pfa_stmts], dtype=float)
        pfa_row_pre = PolicyTournamentRow(
            policy_name="StaticMarkdownPFA",
            policy_class="PFA",
            campaigns=campaigns,
            mean_net_gaap_cny=float(np.mean(pfa_profits)),
            mean_recognized_revenue_cny=float(np.mean([s.recognized_revenue for s in pfa_stmts])),
            mean_sell_through=float(np.mean([s.sell_through_ratio for s in pfa_stmts])),
            p95_overhang_ratio=float(np.percentile(pfa_overhangs, 95)),
            max_reference_erosion=float(max(s.max_reference_price_erosion for s in pfa_stmts)),
            mean_regret_vs_oracle_cny=pfa_running_reg / float(campaigns),
            p50_macro_decision_latency_us=float(np.percentile(pfa_lat_arr, 50)),
            p95_macro_decision_latency_us=float(np.percentile(pfa_lat_arr, 95)),
            p99_macro_decision_latency_us=float(np.percentile(pfa_lat_arr, 99)),
            max_macro_decision_latency_us=float(np.max(pfa_lat_arr)),
            p99_micro_checkout_latency_us=micro_p99_us,
        )

        # 2. Two-Stage Simulator Parity Audit BEFORE tuning or ranking counterfactuals
        parity_summary = self._run_two_stage_parity_audit(
            orchestrator=orchestrator,
            initial_state=s0,
            sku_ids=sku_ids,
            init_total=init_total,
            held_out_paths=held_out_paths,
            pfa_held_out_profits=pfa_profits,
            pfa_held_out_gross_revs=pfa_held_out_gross_revs,
            calibration_profile=calibration_profile,
            seed=seed,
        )

        referee = self.decision_factory.create_held_out_referee(train_digest, held_out_digest)

        # 3. Tune CFA theta, VFA params, and LP-CFA theta_buffer strictly on TRAIN bank
        pfa_train_profits = [
            orchestrator.run_single_campaign(
                policy=StaticMarkdownPFA(initial_total_by_sku=init_total, tariff=self.tariff),
                initial_state=s0,
                crn_path=path,
            )[0].net_gaap_contribution
            for path in train_paths
        ]

        cand_thetas = [
            (0.15, 0.40, 0.25),
            (0.30, 0.25, 0.35),
            (0.45, 0.15, 0.40),
            (0.25, 0.35, 0.30),
        ]

        def _eval_theta(theta: tuple[float, float, float]) -> float:
            trial = ParametricMarkupCFA(
                system_model=orchestrator.system_model,
                theta=theta,
                tariff=self.tariff,
            )
            profs = [
                orchestrator.run_single_campaign(policy=trial, initial_state=s0, crn_path=path)[
                    0
                ].net_gaap_contribution
                for path in train_paths
            ]
            if len(profs) >= 2:
                paired_t, _ = self.decision_factory.evaluate_profit_paired_crn(
                    profs, pfa_train_profits, candidate_id=f"CFA_{theta}"
                )
                referee.record_train_evaluation(
                    candidate_id=f"CFA_{theta}",
                    policy_class=PolicyClass.CFA,
                    proposer_type="human",
                    code_or_param_digest=referee.digest_payload(f"CFA|{theta}"),
                    paired_result=paired_t,
                )
            return float(np.mean(profs))

        best_theta, _best_cfa_score = ParametricMarkupCFA.calibrate_with_boed(
            candidate_thetas=cand_thetas, evaluator_fn=_eval_theta, n_rounds=4
        )

        # Equal 4-point train-split tuning for CaveInventoryVFA (zero held-out leakage!)
        vfa_grid: tuple[tuple[float, float], ...] = (
            (0.75, 0.25),
            (1.00, 0.35),
            (1.30, 0.40),
            (1.60, 0.50),
        )
        best_vfa_params: tuple[float, float] = vfa_grid[1]
        best_vfa_train = -math.inf
        for slope_scale, rel_frac in vfa_grid:
            trial_vfa = CaveInventoryVFA(
                system_model=orchestrator.system_model,
                sku_ids=sku_ids,
                base_prices=base_prices,
                init_slope_scale=slope_scale,
                release_fraction=rel_frac,
                tariff=self.tariff,
            )
            profs_vfa = [
                orchestrator.run_single_campaign(policy=trial_vfa, initial_state=s0, crn_path=path)[
                    0
                ].net_gaap_contribution
                for path in train_paths
            ]
            mean_vfa = float(np.mean(profs_vfa))
            if len(profs_vfa) >= 2:
                paired_v, _ = self.decision_factory.evaluate_profit_paired_crn(
                    profs_vfa,
                    pfa_train_profits,
                    candidate_id=f"VFA_s{slope_scale}_r{rel_frac}",
                )
                referee.record_train_evaluation(
                    candidate_id=f"VFA_s{slope_scale}_r{rel_frac}",
                    policy_class=PolicyClass.VFA,
                    proposer_type="human",
                    code_or_param_digest=referee.digest_payload(f"VFA|{slope_scale}|{rel_frac}"),
                    paired_result=paired_v,
                )
            if mean_vfa > best_vfa_train:
                best_vfa_train = mean_vfa
                best_vfa_params = (slope_scale, rel_frac)

        # Tune LP-to-CFA continuation buffer on TRAIN bank (equal 4-point budget)
        dla_grid = (0.0, 0.45, 0.85, 1.25)
        best_dla_buffer = 0.0
        best_dla_train = -math.inf
        for buf in dla_grid:
            trial_dla = RollingHorizonDLA(
                system_model=orchestrator.system_model,
                lookahead_horizon=6,
                theta_buffer=buf,
                tariff=self.tariff,
            )
            profs_dla = [
                orchestrator.run_single_campaign(policy=trial_dla, initial_state=s0, crn_path=path)[
                    0
                ].net_gaap_contribution
                for path in train_paths
            ]
            mean_dla = float(np.mean(profs_dla))
            if len(profs_dla) >= 2:
                paired_d, _ = self.decision_factory.evaluate_profit_paired_crn(
                    profs_dla, pfa_train_profits, candidate_id=f"DLA_buf_{buf}"
                )
                referee.record_train_evaluation(
                    candidate_id=f"DLA_buf_{buf}",
                    policy_class=PolicyClass.DLA,
                    proposer_type="human",
                    code_or_param_digest=referee.digest_payload(f"DLA|{buf}"),
                    paired_result=paired_d,
                )
            if mean_dla > best_dla_train:
                best_dla_train = mean_dla
                best_dla_buffer = buf

        # 4. Freeze candidates & score EXACTLY ONCE on SEALED HELD-OUT vault
        vfa_slope_star, vfa_release_star = best_vfa_params
        policies: list[tuple[str, str, PolicyClass, str, Any]] = [
            (
                "StaticMarkdownPFA",
                "PFA",
                PolicyClass.PFA,
                referee.digest_payload("StaticMarkdownPFA|margin_safe"),
                pfa_pol,
            ),
            (
                "ParametricMarkupCFA",
                "CFA",
                PolicyClass.CFA,
                referee.digest_payload(f"ParametricMarkupCFA|{best_theta}"),
                ParametricMarkupCFA(
                    system_model=orchestrator.system_model,
                    theta=best_theta,
                    tariff=self.tariff,
                ),
            ),
            (
                "CaveInventoryVFA",
                "VFA",
                PolicyClass.VFA,
                referee.digest_payload(f"CaveInventoryVFA|{best_vfa_params}"),
                CaveInventoryVFA(
                    system_model=orchestrator.system_model,
                    sku_ids=sku_ids,
                    base_prices=base_prices,
                    init_slope_scale=vfa_slope_star,
                    release_fraction=vfa_release_star,
                    tariff=self.tariff,
                ),
            ),
            (
                "RollingHorizonDLA",
                "DLA",
                PolicyClass.DLA,
                referee.digest_payload(f"RollingHorizonDLA|theta={best_dla_buffer}"),
                RollingHorizonDLA(
                    system_model=orchestrator.system_model,
                    lookahead_horizon=6,
                    theta_buffer=best_dla_buffer,
                    tariff=self.tariff,
                ),
            ),
        ]

        rows: list[PolicyTournamentRow] = [pfa_row_pre]
        regret_curves: dict[str, list[float]] = {"StaticMarkdownPFA": pfa_cum_regrets}
        held_out_profits_by_policy: dict[str, list[float]] = {"StaticMarkdownPFA": pfa_profits}
        oracle_mean = float(np.mean(oracle_vals))

        for pname, pcls_str, _pcls_enum, _digest, pol in policies:
            if pname == "StaticMarkdownPFA":
                continue
            stmts: list[FlashCampaignGAAPStatement] = []
            all_lats: list[float] = []
            cum_regrets: list[float] = []
            path_profits: list[float] = []
            running_reg = 0.0
            for c_idx in range(campaigns):
                st, lats, _sh = orchestrator.run_single_campaign(
                    policy=pol,
                    initial_state=s0,
                    crn_path=held_out_paths[c_idx],
                )
                stmts.append(st)
                all_lats.extend(lats)
                path_profits.append(st.net_gaap_contribution)
                running_reg += max(0.0, oracle_vals[c_idx] - st.net_gaap_contribution)
                cum_regrets.append(running_reg)
            regret_curves[pname] = cum_regrets
            held_out_profits_by_policy[pname] = path_profits

            lat_arr = np.asarray(all_lats, dtype=float)
            overhangs = np.asarray([s.unsold_overhang_ratio for s in stmts], dtype=float)
            rows.append(
                PolicyTournamentRow(
                    policy_name=pname,
                    policy_class=pcls_str,
                    campaigns=campaigns,
                    mean_net_gaap_cny=float(np.mean(path_profits)),
                    mean_recognized_revenue_cny=float(
                        np.mean([s.recognized_revenue for s in stmts])
                    ),
                    mean_sell_through=float(np.mean([s.sell_through_ratio for s in stmts])),
                    p95_overhang_ratio=float(np.percentile(overhangs, 95)),
                    max_reference_erosion=float(max(s.max_reference_price_erosion for s in stmts)),
                    mean_regret_vs_oracle_cny=running_reg / float(campaigns),
                    p50_macro_decision_latency_us=float(np.percentile(lat_arr, 50)),
                    p95_macro_decision_latency_us=float(np.percentile(lat_arr, 95)),
                    p99_macro_decision_latency_us=float(np.percentile(lat_arr, 99)),
                    max_macro_decision_latency_us=float(np.max(lat_arr)),
                    p99_micro_checkout_latency_us=micro_p99_us,
                )
            )

        # Also evaluate untuned DLA (theta_buffer=0.0) once to quantify LP-to-CFA tuning lift
        if best_dla_buffer > 0.0:
            untuned_dla = RollingHorizonDLA(
                system_model=orchestrator.system_model,
                lookahead_horizon=6,
                theta_buffer=0.0,
                policy_name_override="RollingHorizonDLA_Untuned",
                tariff=self.tariff,
            )
            untuned_profits = [
                orchestrator.run_single_campaign(
                    policy=untuned_dla, initial_state=s0, crn_path=path
                )[0].net_gaap_contribution
                for path in held_out_paths
            ]
            dla_untuned_mean = float(np.mean(untuned_profits))
        else:
            untuned_profits = list(held_out_profits_by_policy["RollingHorizonDLA"])
            dla_untuned_mean = float(np.mean(untuned_profits))
        dla_tuned_mean = float(np.mean(held_out_profits_by_policy["RollingHorizonDLA"]))

        # Score frozen policies through single-shot HeldOutVaultReferee (cost = -profit)
        paired_cost_by_name: dict[str, Any] = {}
        paired_profit_rows: list[KallistoPairedProfitComparison] = []
        if campaigns >= 2:
            for pname, _pcls_str, pcls_enum, p_digest, _pol in policies:
                if pname == "StaticMarkdownPFA":
                    continue
                pcost, pprof, _rec = self.decision_factory.score_held_out_profit_once(
                    referee=referee,
                    candidate_id=pname,
                    policy_class=pcls_enum,
                    proposer_type="human",
                    code_or_param_digest=p_digest,
                    candidate_path_profits=held_out_profits_by_policy[pname],
                    baseline_path_profits=pfa_profits,
                    baseline_id="StaticMarkdownPFA",
                )
                paired_cost_by_name[pname] = pcost
                paired_profit_rows.append(pprof)
            if best_dla_buffer > 0.0:
                self.decision_factory.score_held_out_profit_once(
                    referee=referee,
                    candidate_id="RollingHorizonDLA_Untuned",
                    policy_class=PolicyClass.DLA,
                    proposer_type="human",
                    code_or_param_digest=referee.digest_payload("RollingHorizonDLA|theta=0.0"),
                    candidate_path_profits=untuned_profits,
                    baseline_path_profits=pfa_profits,
                    baseline_id="StaticMarkdownPFA",
                )

        champion = max(rows, key=lambda r: r.mean_net_gaap_cny)
        pfa_row = next(r for r in rows if r.policy_class == "PFA")
        evpi = max(0.0, oracle_mean - champion.mean_net_gaap_cny)
        vss = champion.mean_net_gaap_cny - pfa_row.mean_net_gaap_cny
        alpha = _estimate_regret_alpha(regret_curves[champion.policy_name])

        gap_report = self.decision_factory.compute_evpi_gap_closed(
            baseline_profit_cny=pfa_row.mean_net_gaap_cny,
            candidate_profit_cny=champion.mean_net_gaap_cny,
            oracle_profit_cny=oracle_mean,
        )

        # Complexity-earns-its-place check vs best *tuned* simpler baseline
        complexity_rank = {"PFA": 1, "CFA": 2, "VFA": 3, "DLA": 4}
        param_counts = {
            "StaticMarkdownPFA": 1,
            "ParametricMarkupCFA": 3,
            "CaveInventoryVFA": 2,
            "RollingHorizonDLA": 1,
        }
        champ_rank = complexity_rank[champion.policy_class]
        tuned_simpler_rows = [
            r
            for r in rows
            if complexity_rank[r.policy_class] < champ_rank
            and r.policy_name in {"ParametricMarkupCFA", "CaveInventoryVFA"}
        ]
        if champion.policy_name in paired_cost_by_name and tuned_simpler_rows:
            simpler_row = max(tuned_simpler_rows, key=lambda r: r.mean_net_gaap_cny)
            simpler_name = simpler_row.policy_name
            simpler_enum = next(p[2] for p in policies if p[0] == simpler_name)
            champ_enum = next(p[2] for p in policies if p[0] == champion.policy_name)
            paired_vs_simpler, _ = self.decision_factory.evaluate_profit_paired_crn(
                held_out_profits_by_policy[champion.policy_name],
                held_out_profits_by_policy[simpler_name],
                candidate_id=champion.policy_name,
                baseline_id=simpler_name,
            )
            complexity_v = self.decision_factory.verify_policy_complexity(
                paired_vs_simpler,
                simpler_class=simpler_enum,
                richer_class=champ_enum,
                min_relative_gain=0.005,
                simpler_num_params=param_counts[simpler_name],
                richer_num_params=param_counts[champion.policy_name],
            )
            comp_baseline_name = simpler_name
            comp_promoted = complexity_v.promoted
            comp_rationale = complexity_v.rationale
        elif champion.policy_name in paired_cost_by_name:
            champ_enum = next(p[2] for p in policies if p[0] == champion.policy_name)
            complexity_v = self.decision_factory.verify_policy_complexity(
                paired_cost_by_name[champion.policy_name],
                simpler_class=PolicyClass.PFA,
                richer_class=champ_enum,
                min_relative_gain=0.005,
                simpler_num_params=1,
                richer_num_params=param_counts[champion.policy_name],
            )
            comp_baseline_name = "StaticMarkdownPFA"
            comp_promoted = complexity_v.promoted
            comp_rationale = complexity_v.rationale
        else:
            comp_baseline_name = "StaticMarkdownPFA"
            comp_promoted = True
            comp_rationale = "Champion is simplest baseline policy (StaticMarkdownPFA)."

        # 5. Out-of-model 5-world stress matrix (including flat-diurnal ablation)
        stress_summary: KallistoStressMatrixSummary | None = None
        if run_stress_matrix:
            stress_summary = self._run_out_of_model_stress_matrix(
                s0=s0,
                sku_ids=sku_ids,
                base_prices=base_prices,
                init_total=init_total,
                diurnal_profile=diurnal_profile,
                fallback_beta=fallback_beta,
                best_theta=best_theta,
                best_vfa_params=best_vfa_params,
                best_dla_buffer=best_dla_buffer,
                seed=seed,
                stress_paths_count=min(3, campaigns),
            )

        taxonomy_note = (
            "Untuned RollingHorizonDLA (theta_buffer=0.0) is a pure myopic certainty-equivalent "
            "LP lookahead (Powell Class 4 DLA). When theta_buffer > 0.0, the tuned model operates "
            f"as a RecedingHorizonLP_CFA hybrid (theta_buffer*={best_dla_buffer:.2f}) adding "
            "continuation-value and reference-erosion parameterization (DeJans Jr., 2025)."
        )

        df_report = KallistoDecisionFactoryReport(
            framing_is_valid=frame_audit.is_valid,
            framing_failures=tuple(f.value for f in frame_audit.failures),
            train_scenario_digest=train_digest,
            held_out_scenario_digest=held_out_digest,
            train_campaigns=train_campaigns,
            held_out_campaigns=campaigns,
            tuned_cfa_theta=best_theta,
            tuned_dla_theta_buffer=best_dla_buffer,
            dla_untuned_mean_profit_cny=dla_untuned_mean,
            dla_tuned_mean_profit_cny=dla_tuned_mean,
            dla_tuning_gain_cny=dla_tuned_mean - dla_untuned_mean,
            parity=parity_summary,
            paired_vs_pfa=tuple(paired_profit_rows),
            complexity_verdict_promoted=comp_promoted,
            complexity_verdict_rationale=comp_rationale,
            evpi_remaining_cny=gap_report.evpi_remaining,
            evpi_reachable_gap_cny=gap_report.reachable_gap,
            share_of_reachable_gap_closed=gap_report.share_of_reachable_gap_closed,
            stress_matrix=stress_summary,
            lineage_records=tuple(dataclasses.asdict(r) for r in referee.lineage_log),
            tuned_vfa_params=best_vfa_params,
            dla_policy_taxonomy_note=taxonomy_note,
            complexity_baseline_name=comp_baseline_name,
            parity_evaluated_before_tuning=True,
        )

        gate = GateD30ReadinessReport.evaluate(
            dataset_label=effective_label,
            campaigns_evaluated=campaigns,
            sell_through_efficiency=champion.mean_sell_through,
            overhang_ratio_p95=champion.p95_overhang_ratio,
            max_reference_price_erosion=champion.max_reference_erosion,
            p99_micro_checkout_latency_us=champion.p99_micro_checkout_latency_us,
            parity_stage2_passed=parity_summary.stage2_passed,
            parity_verdict=parity_summary.verdict,
        )

        return KallistoTournamentSummary(
            dataset_label=effective_label,
            is_synthetic_calibration=is_synthetic_dataset_label(effective_label),
            seed=seed,
            campaigns=campaigns,
            horizon_hours=24,
            oracle_mean_net_gaap_cny=oracle_mean,
            champion_policy_name=champion.policy_name,
            evpi_cny=evpi,
            vss_vs_pfa_cny=vss,
            regret_scaling_alpha=alpha,
            rows=tuple(rows),
            gate_d30=gate,
            decision_factory=df_report,
        )
