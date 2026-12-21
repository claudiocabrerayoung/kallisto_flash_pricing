"""Two-Timescale Universal Modeling Framework (UMF) 5-Tuple Engine for Project Kallisto.

Implements Warren B. Powell (2022) Pre-/Post-Decision State decomposition (S -> S^x -> S_{t+1}),
single-accrual macro holding conservation (eliminating 3,600x micro-tick inflation),
strictly causal step-by-step exogenous shock generation, market-anchored Prospect-Theory kink
activation, and deterministic SHA-256/PCG64 seeding (zero Python built-in hash()).
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import poisson

from kallisto_flash_pricing._kernels.core.powell_core import (
    PostDecisionState,
    PreDecisionState,
    SystemModel,
)
from kallisto_flash_pricing.core.domain.action_shield import (
    ActionShieldViolationError,
    FlashActionShield,
)
from kallisto_flash_pricing.core.domain.allotment_domain import (
    AllotmentRebalancePlan,
    ZoneAllotmentState,
    compute_hamilton_water_filling,
)
from kallisto_flash_pricing.core.domain.constants import (
    DEFAULT_TARIFF_SCHEDULE,
    DISCRETE_MARKDOWN_TIERS,
    KallistoTariffSchedule,
)
from kallisto_flash_pricing.core.domain.pricing_domain import (
    MarkdownLadderCommitment,
    ReferencePriceState,
)


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoPhysicalState:
    """Physical resource subspace R_{t,tau} enforcing strict mass conservation."""

    zone_states: dict[tuple[int, str], ZoneAllotmentState]
    sold_units: dict[tuple[int, str], int]
    contract_liability_cny: float = 0.0
    dispatched_units: int = 0

    def total_on_hand_for_sku(self, sku_id: str) -> int:
        """Sum physical on-hand stock across Pool 0 and Zones 1..5 for a SKU."""
        return sum(
            st.on_hand_units
            for (z, s), st in self.zone_states.items()
            if s == sku_id and 0 <= z <= 5
        )

    def total_on_hand_all(self) -> int:
        """Sum physical on-hand stock across the entire network."""
        return sum(st.on_hand_units for st in self.zone_states.values())

    def total_allocated_all(self) -> int:
        """Sum soft-hold allocated units across the entire network."""
        return sum(st.allocated_units for st in self.zone_states.values())

    def zone_inventory_vector(self, sku_id: str) -> tuple[int, ...]:
        """Return 6-tuple of ATP units across nodes z=0..5 for a given SKU."""
        return tuple(self.zone_states[(z, sku_id)].atp_units for z in range(6))


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoInformationState:
    """Deterministic information subspace I_{t,tau}."""

    macro_hour: int
    micro_step: int
    campaign_horizon_hours: int
    base_prices: dict[str, float]
    unit_cogs: dict[str, float]
    current_markdowns: dict[str, float]
    reference_states: dict[str, ReferencePriceState]
    competitor_prices: dict[str, float]
    diurnal_multiplier: float = 1.0


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoBeliefState:
    """Epistemic belief subspace B_{t,tau}."""

    arrival_rate_estimates: dict[tuple[int, str], float]
    elasticity_means: dict[str, float]
    elasticity_variances: dict[str, float]
    fallback_alpha: dict[int, float]
    fallback_beta: dict[int, float]
    smc_ess: float = 200.0


class KallistoPreDecisionState(
    PreDecisionState[KallistoPhysicalState, KallistoInformationState, KallistoBeliefState]
):
    """Pre-decision Markov state S_{t,tau} = (R, I, B) inheriting PreDecisionState."""


class KallistoPostDecisionState(
    PostDecisionState[KallistoPhysicalState, KallistoInformationState, KallistoBeliefState]
):
    """Post-decision Markov state S^x_{t,tau} = (R^x, I^x, B^x) inheriting PostDecisionState."""


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoMacroAction:
    """Macro-epoch action committed at hourly boundary (t, tau=0), with OPE propensity."""

    macro_hour: int
    markdown_depths: dict[str, float]
    rebalance_requests: dict[str, tuple[int, int, int, int, int]]
    propensity: float = 1.0
    policy_name: str = ""

    def __post_init__(self) -> None:
        """Enforce finite honest OPE logging propensity in (0, 1]."""
        if isinstance(self.macro_hour, bool) or not (0 <= self.macro_hour <= 23):
            raise ValueError(f"macro_hour must be in [0, 23], got {self.macro_hour!r}")
        if (
            isinstance(self.propensity, bool)
            or not math.isfinite(self.propensity)
            or not (0.0 < self.propensity <= 1.0)
        ):
            raise ValueError(f"propensity must be finite in (0, 1], got {self.propensity!r}")


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoExogenousShock:
    """Exogenous information innovation W_{t,tau+1} arriving after macro decision."""

    macro_hour: int
    arrivals_by_zone_sku: dict[tuple[int, str], int]
    fallback_accept_rates: dict[int, float]
    competitor_prices: dict[str, float]
    carrier_fault_rate: float = 0.0
    diurnal_next: float = 1.0


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoCRNPathStep:
    """Price-agnostic Common Random Numbers (CRN) quantile draw for one macro hour."""

    macro_hour: int
    arrival_uniforms: dict[tuple[int, str], float]
    fallback_accept_rates: dict[int, float]
    competitor_shock_factors: dict[str, float]
    competitor_crash_ratio: float | None = None
    carrier_fault_rate: float = 0.0
    diurnal_next: float = 1.0


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoHourSettlement:
    """Exact accounting & operational telemetry emitted for one completed macro hour."""

    macro_hour: int
    gross_revenue: float
    return_reserve: float
    recognized_revenue: float
    cogs_total: float
    picking_costs: float
    shipping_costs: float
    holding_costs: float
    units_sold: int
    units_censored: int
    local_fulfilled: int
    pool_fallback_fulfilled: int
    competitor_undercut_triggered: bool


def diurnal_countdown_intensity(macro_hour: int, horizon_hours: int = 24) -> float:
    """Bimodal flash-sale launch (t=0..2) and terminal countdown (t=20..23) urgency wave."""
    launch_spike = 1.15 * math.exp(-0.5 * (macro_hour / 1.8) ** 2)
    midday_wave = 0.35 * math.sin(math.pi * macro_hour / max(1, horizon_hours))
    countdown_spike = 1.35 * math.exp(-0.5 * ((horizon_hours - 1 - macro_hour) / 2.2) ** 2)
    return 0.70 + launch_spike + midday_wave + countdown_spike


def feasible_markdown_tiers(previous_markdown: float, max_step: float = 0.20) -> tuple[float, ...]:
    """Return discrete monotonic markdown tiers reachable from previous_markdown (INV-02)."""
    return tuple(
        tier
        for tier in DISCRETE_MARKDOWN_TIERS
        if tier >= previous_markdown - 1e-9 and (tier - previous_markdown) <= max_step + 1e-9
    )


def margin_safe_markdown_tiers(
    *,
    sku_id: str,
    macro_hour: int,
    base_price: float,
    unit_cogs: float,
    previous_markdown: float,
    tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE,
    enforce_margin_shield: bool = True,
    max_step: float | None = None,
    action_shield: FlashActionShield | None = None,
) -> tuple[float, ...]:
    """Filter monotonic markdown tiers through local-zone FlashActionShield margin floor.

    Always preserves ``tiers[0]`` (identity hold at ``previous_markdown``) so policies remain
    feasible if a SKU's already-committed tier is tight or already breaches the margin floor.
    """
    step = tariff.max_hourly_markdown_step if max_step is None else max_step
    tiers = feasible_markdown_tiers(previous_markdown, step)
    if not enforce_margin_shield or not tiers:
        return tiers
    shield = action_shield or FlashActionShield()
    local_pick = tariff.pick_cost_for_zone(1)
    local_ship = tariff.ship_cost_for_zone(1)
    safe: list[float] = [tiers[0]]
    for d_cand in tiers[1:]:
        eff_p = round(base_price * (1.0 - d_cand), 2)
        commitment = MarkdownLadderCommitment(
            macro_hour=macro_hour,
            sku_id=sku_id,
            previous_markdown=previous_markdown,
            committed_markdown=d_cand,
            effective_price=eff_p,
            base_price=base_price,
        )
        try:
            shield.verify_macro_commitment(
                commitment=commitment,
                unit_cogs=unit_cogs,
                zone_pick_cost=local_pick,
                zone_ship_cost=local_ship,
                min_unit_margin_floor=tariff.min_unit_margin_floor_cny,
                allow_negative_margin_clearance=False,
                return_reserve_gamma=tariff.return_reserve_gamma,
            )
            safe.append(d_cand)
        except ActionShieldViolationError:
            continue
    return tuple(safe)


def build_initial_flash_state(
    *,
    sku_ids: Sequence[str],
    base_prices: dict[str, float],
    initial_pool_stock: dict[str, int],
    initial_zone_stock: dict[str, tuple[int, int, int, int, int]],
    tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE,
    horizon_hours: int = 24,
    base_arrival_rate: float = 5.0,
    hourly_diurnal_profile: Sequence[float] | None = None,
    arrival_rate_overrides: dict[tuple[int, str], float] | None = None,
    elasticity_overrides: dict[str, float] | None = None,
    fallback_alpha_overrides: dict[int, float] | None = None,
    fallback_beta_overrides: dict[int, float] | None = None,
) -> KallistoPreDecisionState:
    """Construct an immutable, balanced initial campaign state S_{0,0}."""
    zone_states: dict[tuple[int, str], ZoneAllotmentState] = {}
    sold_units: dict[tuple[int, str], int] = {}
    unit_cogs: dict[str, float] = {}
    current_markdowns: dict[str, float] = {}
    reference_states: dict[str, ReferencePriceState] = {}
    competitor_prices: dict[str, float] = {}
    arrival_rates: dict[tuple[int, str], float] = {}
    elas_means: dict[str, float] = {}
    elas_vars: dict[str, float] = {}

    for sku in sku_ids:
        p0 = base_prices[sku]
        unit_cogs[sku] = round(p0 * tariff.cogs_ratio, 2)
        current_markdowns[sku] = 0.0
        reference_states[sku] = ReferencePriceState(
            sku_id=sku,
            macro_hour=0,
            reference_price=p0,
            base_price=p0,
            smoothing_factor=tariff.reference_smoothing_eta,
        )
        competitor_prices[sku] = p0
        elas_means[sku] = (
            float(elasticity_overrides[sku])
            if (elasticity_overrides is not None and sku in elasticity_overrides)
            else 2.1
        )
        elas_vars[sku] = 0.25

        zone_states[(0, sku)] = ZoneAllotmentState(
            zone_index=0,
            sku_id=sku,
            macro_hour=0,
            on_hand_units=initial_pool_stock[sku],
            allocated_units=0,
        )
        sold_units[(0, sku)] = 0
        z_allocs = initial_zone_stock[sku]
        for z in range(1, 6):
            zone_states[(z, sku)] = ZoneAllotmentState(
                zone_index=z,
                sku_id=sku,
                macro_hour=0,
                on_hand_units=z_allocs[z - 1],
                allocated_units=0,
            )
            sold_units[(z, sku)] = 0
            arrival_rates[(z, sku)] = (
                float(arrival_rate_overrides[(z, sku)])
                if (arrival_rate_overrides is not None and (z, sku) in arrival_rate_overrides)
                else base_arrival_rate
            )

    diurnal_0 = (
        float(hourly_diurnal_profile[0])
        if (hourly_diurnal_profile is not None and len(hourly_diurnal_profile) > 0)
        else diurnal_countdown_intensity(0, horizon_hours)
    )
    fb_alpha = (
        {z: max(0.5, float(fallback_alpha_overrides.get(z, 7.0))) for z in range(1, 6)}
        if fallback_alpha_overrides is not None
        else dict.fromkeys(range(1, 6), 7.0)
    )
    fb_beta = (
        {z: max(0.5, float(fallback_beta_overrides.get(z, 3.0))) for z in range(1, 6)}
        if fallback_beta_overrides is not None
        else dict.fromkeys(range(1, 6), 3.0)
    )

    return KallistoPreDecisionState(
        R_t=KallistoPhysicalState(zone_states=zone_states, sold_units=sold_units),
        I_t=KallistoInformationState(
            macro_hour=0,
            micro_step=0,
            campaign_horizon_hours=horizon_hours,
            base_prices=dict(base_prices),
            unit_cogs=unit_cogs,
            current_markdowns=current_markdowns,
            reference_states=reference_states,
            competitor_prices=competitor_prices,
            diurnal_multiplier=diurnal_0,
        ),
        B_t=KallistoBeliefState(
            arrival_rate_estimates=arrival_rates,
            elasticity_means=elas_means,
            elasticity_variances=elas_vars,
            fallback_alpha=fb_alpha,
            fallback_beta=fb_beta,
            smc_ess=200.0,
        ),
    )


class KallistoSystemModel(SystemModel):
    """Two-timescale Powell SystemModel enforcing markdown, allotment, and holding invariants."""

    def __init__(
        self,
        tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE,
        hourly_diurnal_profile: Sequence[float] | None = None,
        fallback_beta_params: tuple[float, float] = (7.0, 3.0),
    ) -> None:
        self.tariff = tariff
        if hourly_diurnal_profile is not None:
            if len(hourly_diurnal_profile) == 0 or any(
                not math.isfinite(float(v)) or float(v) <= 0.0 for v in hourly_diurnal_profile
            ):
                raise ValueError("hourly_diurnal_profile must contain finite positive floats")
            self.hourly_diurnal_profile: tuple[float, ...] | None = tuple(
                float(v) for v in hourly_diurnal_profile
            )
        else:
            self.hourly_diurnal_profile = None
        alpha_p, beta_p = fallback_beta_params
        if alpha_p <= 0.0 or beta_p <= 0.0:
            raise ValueError("fallback_beta_params must be strictly positive")
        self.fallback_beta_params: tuple[float, float] = (float(alpha_p), float(beta_p))

    def diurnal_intensity(self, macro_hour: int, horizon_hours: int = 24) -> float:
        """Return empirical diurnal profile value if calibrated, else synthetic wave."""
        if self.hourly_diurnal_profile is not None:
            return self.hourly_diurnal_profile[macro_hour % len(self.hourly_diurnal_profile)]
        return diurnal_countdown_intensity(macro_hour, horizon_hours)

    def apply_macro_decision(
        self,
        state: KallistoPreDecisionState,
        action: KallistoMacroAction,
    ) -> tuple[
        KallistoPostDecisionState,
        list[MarkdownLadderCommitment],
        list[AllotmentRebalancePlan],
    ]:
        """Commit monotonic markdowns & Hamilton water-filling pool-to-zone transfers."""
        commitments: list[MarkdownLadderCommitment] = []
        rebalance_plans: list[AllotmentRebalancePlan] = []

        new_zone_states = dict(state.R_t.zone_states)
        new_markdowns = dict(state.I_t.current_markdowns)

        for sku, base_price in state.I_t.base_prices.items():
            prev_d = state.I_t.current_markdowns[sku]
            prop_d = action.markdown_depths.get(sku, prev_d)
            eff_price = round(base_price * (1.0 - prop_d), 2)
            commitment = MarkdownLadderCommitment(
                macro_hour=action.macro_hour,
                sku_id=sku,
                previous_markdown=prev_d,
                committed_markdown=prop_d,
                effective_price=eff_price,
                base_price=base_price,
            )
            commitments.append(commitment)
            new_markdowns[sku] = prop_d

            pool_st = new_zone_states[(0, sku)]
            reqs = action.rebalance_requests.get(sku, (0, 0, 0, 0, 0))
            rationed = compute_hamilton_water_filling(
                pool_stock=pool_st.atp_units,
                requested_allocations=reqs,
            )
            total_sent = sum(rationed)
            plan = AllotmentRebalancePlan(
                macro_hour=action.macro_hour,
                sku_id=sku,
                pool_stock_before=pool_st.on_hand_units,
                requested_allocations=reqs,
                rationed_allocations=rationed,
                pool_stock_after=pool_st.on_hand_units - total_sent,
            )
            rebalance_plans.append(plan)

            new_zone_states[(0, sku)] = ZoneAllotmentState(
                zone_index=0,
                sku_id=sku,
                macro_hour=action.macro_hour,
                on_hand_units=pool_st.on_hand_units - total_sent,
                allocated_units=pool_st.allocated_units,
            )
            for z in range(1, 6):
                prev_z = new_zone_states[(z, sku)]
                new_zone_states[(z, sku)] = ZoneAllotmentState(
                    zone_index=z,
                    sku_id=sku,
                    macro_hour=action.macro_hour,
                    on_hand_units=prev_z.on_hand_units + rationed[z - 1],
                    allocated_units=prev_z.allocated_units,
                )

        post_state = KallistoPostDecisionState(
            R_x_t=KallistoPhysicalState(
                zone_states=new_zone_states,
                sold_units=dict(state.R_t.sold_units),
                contract_liability_cny=state.R_t.contract_liability_cny,
                dispatched_units=state.R_t.dispatched_units,
            ),
            I_x_t=KallistoInformationState(
                macro_hour=action.macro_hour,
                micro_step=0,
                campaign_horizon_hours=state.I_t.campaign_horizon_hours,
                base_prices=dict(state.I_t.base_prices),
                unit_cogs=dict(state.I_t.unit_cogs),
                current_markdowns=new_markdowns,
                reference_states=dict(state.I_t.reference_states),
                competitor_prices=dict(state.I_t.competitor_prices),
                diurnal_multiplier=state.I_t.diurnal_multiplier,
            ),
            B_x_t=state.B_t,
        )
        return post_state, commitments, rebalance_plans

    def decision_transition(
        self,
        state: KallistoPreDecisionState,
        action: KallistoMacroAction,
        t: int = 0,
    ) -> KallistoPostDecisionState:
        """VFAPolicy-compatible deterministic post-decision transition S_t -> S^x_t."""
        _ = t
        post_state, _, _ = self.apply_macro_decision(state, action)
        return post_state

    def compute_expected_demand_rate(
        self,
        *,
        sku_id: str,
        zone_index: int,
        effective_price: float,
        base_price: float,
        reference_state: ReferencePriceState,
        competitor_price: float,
        base_rate: float,
        diurnal_multiplier: float,
        elasticity: float,
    ) -> float:
        """Compute behavioral Prospect-Theory price-response Poisson arrival intensity."""
        _ = zone_index
        price_ratio = effective_price / base_price
        perceived_gain_loss = reference_state.compute_perceived_gain_loss(
            offered_price=effective_price,
            loss_aversion_lambda=self.tariff.prospect_loss_lambda,
        )
        ref_rel = perceived_gain_loss / base_price
        comp_gap = (competitor_price - effective_price) / base_price
        log_mult = -elasticity * (price_ratio - 1.0) + 1.15 * ref_rel + 0.65 * comp_gap
        log_mult = max(-4.0, min(3.0, log_mult))
        return max(0.05, base_rate * diurnal_multiplier * math.exp(log_mult))

    def sample_causal_exogenous_shock(
        self,
        post_state: KallistoPostDecisionState,
        rng: np.random.Generator,
        *,
        competitor_crash_hour: int | None = None,
        crash_factor: float = 0.65,
        carrier_fault_rate: float = 0.0,
    ) -> KallistoExogenousShock:
        """Sample shock strictly from the evolved post_state (causal non-anticipativity)."""
        hour = post_state.I_x_t.macro_hour
        horizon = post_state.I_x_t.campaign_horizon_hours
        comp_prices: dict[str, float] = {}
        arrivals: dict[tuple[int, str], int] = {}

        for sku, p0 in post_state.I_x_t.base_prices.items():
            prev_comp = post_state.I_x_t.competitor_prices[sku]
            if competitor_crash_hour is not None and hour == competitor_crash_hour:
                comp_p = round(p0 * crash_factor, 2)
            else:
                drift = float(rng.normal(0.0, 0.015))
                comp_p = max(round(p0 * 0.50, 2), round(prev_comp * (1.0 + drift), 2))
            comp_prices[sku] = comp_p

            d_t = post_state.I_x_t.current_markdowns[sku]
            eff_p = round(p0 * (1.0 - d_t), 2)
            ref_st = post_state.I_x_t.reference_states[sku]
            elas = post_state.B_x_t.elasticity_means[sku]
            for z in range(1, 6):
                rate = self.compute_expected_demand_rate(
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
                arrivals[(z, sku)] = int(rng.poisson(rate))

        fb_a, fb_b = self.fallback_beta_params
        fallback_rates = {z: float(rng.beta(fb_a, fb_b)) for z in range(1, 6)}
        next_hour = min(horizon - 1, hour + 1)
        return KallistoExogenousShock(
            macro_hour=hour,
            arrivals_by_zone_sku=arrivals,
            fallback_accept_rates=fallback_rates,
            competitor_prices=comp_prices,
            carrier_fault_rate=carrier_fault_rate,
            diurnal_next=self.diurnal_intensity(next_hour, horizon),
        )

    def sample_crn_path(
        self,
        *,
        sku_ids: Sequence[str],
        horizon_hours: int,
        seed: int,
        competitor_crash_hour: int | None = None,
        crash_factor: float = 0.65,
        carrier_fault_rate: float = 0.0,
    ) -> list[KallistoCRNPathStep]:
        """Generate price-agnostic CRN uniform quantiles for paired elastic policy replay."""
        rng = np.random.default_rng(np.random.PCG64(seed))
        steps: list[KallistoCRNPathStep] = []
        for hour in range(horizon_hours):
            uniforms: dict[tuple[int, str], float] = {}
            comp_factors: dict[str, float] = {}
            for sku in sku_ids:
                comp_factors[sku] = float(rng.normal(0.0, 0.015))
                for z in range(1, 6):
                    u_val = float(rng.uniform(0.001, 0.999))
                    uniforms[(z, sku)] = max(0.001, min(0.999, u_val))
            fb_a, fb_b = self.fallback_beta_params
            fallback_rates = {z: float(rng.beta(fb_a, fb_b)) for z in range(1, 6)}
            crash_ratio = (
                crash_factor
                if (competitor_crash_hour is not None and hour == competitor_crash_hour)
                else None
            )
            next_hour = min(horizon_hours - 1, hour + 1)
            steps.append(
                KallistoCRNPathStep(
                    macro_hour=hour,
                    arrival_uniforms=uniforms,
                    fallback_accept_rates=fallback_rates,
                    competitor_shock_factors=comp_factors,
                    competitor_crash_ratio=crash_ratio,
                    carrier_fault_rate=carrier_fault_rate,
                    diurnal_next=self.diurnal_intensity(next_hour, horizon_hours),
                )
            )
        return steps

    def realize_shock_from_crn(
        self,
        post_state: KallistoPostDecisionState,
        crn_step: KallistoCRNPathStep,
    ) -> KallistoExogenousShock:
        """Map price-agnostic CRN quantiles to price-elastic Poisson arrivals via PPF."""
        hour = post_state.I_x_t.macro_hour
        comp_prices: dict[str, float] = {}
        arrivals: dict[tuple[int, str], int] = {}

        for sku, p0 in post_state.I_x_t.base_prices.items():
            prev_comp = post_state.I_x_t.competitor_prices[sku]
            if crn_step.competitor_crash_ratio is not None:
                comp_p = round(p0 * crn_step.competitor_crash_ratio, 2)
            else:
                drift = crn_step.competitor_shock_factors.get(sku, 0.0)
                comp_p = max(round(p0 * 0.50, 2), round(prev_comp * (1.0 + drift), 2))
            comp_prices[sku] = comp_p

            d_t = post_state.I_x_t.current_markdowns[sku]
            eff_p = round(p0 * (1.0 - d_t), 2)
            ref_st = post_state.I_x_t.reference_states[sku]
            elas = post_state.B_x_t.elasticity_means[sku]
            for z in range(1, 6):
                rate = self.compute_expected_demand_rate(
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
                u_val = max(0.001, min(0.999, crn_step.arrival_uniforms[(z, sku)]))
                draw = int(poisson.ppf(u_val, rate))
                arrivals[(z, sku)] = max(0, draw)

        return KallistoExogenousShock(
            macro_hour=hour,
            arrivals_by_zone_sku=arrivals,
            fallback_accept_rates=dict(crn_step.fallback_accept_rates),
            competitor_prices=comp_prices,
            carrier_fault_rate=crn_step.carrier_fault_rate,
            diurnal_next=crn_step.diurnal_next,
        )

    def exogenous_transition(
        self,
        post_state: KallistoPostDecisionState,
        shock: KallistoExogenousShock,
    ) -> tuple[KallistoPreDecisionState, KallistoHourSettlement]:
        """Advance S^x_{t,0} -> S_{t+1,0}, accruing holding cost strictly ONCE per hour (INV-05)."""
        hour = post_state.I_x_t.macro_hour
        next_hour = hour + 1
        zone_states = dict(post_state.R_x_t.zone_states)
        sold_units = dict(post_state.R_x_t.sold_units)

        gross_rev = 0.0
        cogs_total = 0.0
        pick_total = 0.0
        ship_total = 0.0
        units_sold = 0
        units_censored = 0
        local_fulfilled = 0
        pool_fallback_fulfilled = 0
        undercut_triggered = False

        new_refs: dict[str, ReferencePriceState] = {}
        new_fb_alpha = dict(post_state.B_x_t.fallback_alpha)
        new_fb_beta = dict(post_state.B_x_t.fallback_beta)

        for sku, p0 in post_state.I_x_t.base_prices.items():
            d_t = post_state.I_x_t.current_markdowns[sku]
            eff_p = round(p0 * (1.0 - d_t), 2)
            unit_c = post_state.I_x_t.unit_cogs[sku]
            comp_p = shock.competitor_prices.get(sku, post_state.I_x_t.competitor_prices[sku])
            if comp_p < eff_p:
                undercut_triggered = True

            # Process regional demand arrivals (local fulfillment -> Pool 0 fallback -> censored)
            for z in range(1, 6):
                demand = shock.arrivals_by_zone_sku.get((z, sku), 0)
                if demand <= 0:
                    continue
                # Apply carrier fault loss (compensated, 0 recognized revenue)
                dispatchable = round(demand * (1.0 - shock.carrier_fault_rate))
                z_st = zone_states[(z, sku)]
                take_local = min(dispatchable, z_st.atp_units)
                if take_local > 0:
                    zone_states[(z, sku)] = ZoneAllotmentState(
                        zone_index=z,
                        sku_id=sku,
                        macro_hour=next_hour,
                        on_hand_units=z_st.on_hand_units - take_local,
                        allocated_units=z_st.allocated_units,
                    )
                    sold_units[(z, sku)] = sold_units.get((z, sku), 0) + take_local
                    gross_rev += take_local * eff_p
                    cogs_total += take_local * unit_c
                    pick_total += take_local * self.tariff.pick_cost_for_zone(z)
                    ship_total += take_local * self.tariff.ship_cost_for_zone(z)
                    units_sold += take_local
                    local_fulfilled += take_local

                rem = dispatchable - take_local
                if rem > 0:
                    accept_rate = shock.fallback_accept_rates.get(z, 0.7)
                    pool_demand = round(rem * accept_rate)
                    pool_st = zone_states[(0, sku)]
                    take_pool = min(pool_demand, pool_st.atp_units)
                    if take_pool > 0:
                        zone_states[(0, sku)] = ZoneAllotmentState(
                            zone_index=0,
                            sku_id=sku,
                            macro_hour=next_hour,
                            on_hand_units=pool_st.on_hand_units - take_pool,
                            allocated_units=pool_st.allocated_units,
                        )
                        sold_units[(0, sku)] = sold_units.get((0, sku), 0) + take_pool
                        gross_rev += take_pool * eff_p
                        cogs_total += take_pool * unit_c
                        pick_total += take_pool * self.tariff.pick_cost_for_zone(0)
                        ship_total += take_pool * self.tariff.ship_cost_for_zone(0)
                        units_sold += take_pool
                        pool_fallback_fulfilled += take_pool
                        new_fb_alpha[z] += float(take_pool)
                    lost = rem - take_pool
                    if lost > 0:
                        units_censored += lost
                        new_fb_beta[z] += float(max(0, rem - pool_demand))

            # Advance reference price anchor with market observation
            new_refs[sku] = post_state.I_x_t.reference_states[sku].update_with_market_observation(
                effective_price=eff_p,
                next_hour=min(post_state.I_x_t.campaign_horizon_hours, next_hour),
                competitor_price=comp_p,
                competitor_weight=self.tariff.competitor_anchor_weight,
            )

        # Single-accrual macro holding charge ONCE per hour (Theorem INV-05)
        holding_total = sum(
            self.tariff.holding_cost_for_zone(z) * st.on_hand_units
            for (z, _sku), st in zone_states.items()
        )
        return_reserve = gross_rev * self.tariff.return_reserve_gamma
        recognized_rev = gross_rev - return_reserve

        next_zone_states = {
            k: ZoneAllotmentState(
                zone_index=st.zone_index,
                sku_id=st.sku_id,
                macro_hour=next_hour,
                on_hand_units=st.on_hand_units,
                allocated_units=st.allocated_units,
            )
            for k, st in zone_states.items()
        }

        next_state = KallistoPreDecisionState(
            R_t=KallistoPhysicalState(
                zone_states=next_zone_states,
                sold_units=sold_units,
                contract_liability_cny=post_state.R_x_t.contract_liability_cny,
                dispatched_units=post_state.R_x_t.dispatched_units + units_sold,
            ),
            I_t=KallistoInformationState(
                macro_hour=next_hour,
                micro_step=0,
                campaign_horizon_hours=post_state.I_x_t.campaign_horizon_hours,
                base_prices=dict(post_state.I_x_t.base_prices),
                unit_cogs=dict(post_state.I_x_t.unit_cogs),
                current_markdowns=dict(post_state.I_x_t.current_markdowns),
                reference_states=new_refs,
                competitor_prices=dict(shock.competitor_prices),
                diurnal_multiplier=shock.diurnal_next,
            ),
            B_t=KallistoBeliefState(
                arrival_rate_estimates=dict(post_state.B_x_t.arrival_rate_estimates),
                elasticity_means=dict(post_state.B_x_t.elasticity_means),
                elasticity_variances=dict(post_state.B_x_t.elasticity_variances),
                fallback_alpha=new_fb_alpha,
                fallback_beta=new_fb_beta,
                smc_ess=post_state.B_x_t.smc_ess,
            ),
        )

        settlement = KallistoHourSettlement(
            macro_hour=hour,
            gross_revenue=gross_rev,
            return_reserve=return_reserve,
            recognized_revenue=recognized_rev,
            cogs_total=cogs_total,
            picking_costs=pick_total,
            shipping_costs=ship_total,
            holding_costs=holding_total,
            units_sold=units_sold,
            units_censored=units_censored,
            local_fulfilled=local_fulfilled,
            pool_fallback_fulfilled=pool_fallback_fulfilled,
            competitor_undercut_triggered=undercut_triggered,
        )
        return next_state, settlement


def compute_single_accrual_holding_comparison(
    hourly_ending_stock: Sequence[int],
    holding_rate_per_hour: float,
    micro_ticks_per_hour: int = 3600,
) -> tuple[float, float, float]:
    """Prove Theorem INV-05: single macro accrual vs 3,600x micro-tick double counting."""
    macro_total = sum(holding_rate_per_hour * float(s) for s in hourly_ending_stock)
    naive_micro_total = macro_total * float(micro_ticks_per_hour)
    inflation_ratio = naive_micro_total / macro_total if macro_total > 0.0 else 1.0
    return macro_total, naive_micro_total, inflation_ratio


class KallistoProblem:
    """Powell Problem wrapper supplying expected single-hour contribution for VFAPolicy."""

    def __init__(
        self,
        system_model: KallistoSystemModel,
        tariff: KallistoTariffSchedule = DEFAULT_TARIFF_SCHEDULE,
    ) -> None:
        self.system_model = system_model
        self.tariff = tariff

    def contribution(
        self,
        state: KallistoPreDecisionState,
        action: KallistoMacroAction,
        t: int = 0,
    ) -> float:
        """Expected single-hour Principal GAAP ASC 606 net contribution for decision x_t."""
        _ = t
        post_state = self.system_model.decision_transition(state, action, t)
        expected_rev = 0.0
        expected_var_cost = 0.0
        for sku, p0 in post_state.I_x_t.base_prices.items():
            d_t = post_state.I_x_t.current_markdowns[sku]
            eff_p = round(p0 * (1.0 - d_t), 2)
            net_p = eff_p * (1.0 - self.tariff.return_reserve_gamma)
            cogs = post_state.I_x_t.unit_cogs[sku]
            comp_p = post_state.I_x_t.competitor_prices[sku]
            ref_st = post_state.I_x_t.reference_states[sku]
            elas = post_state.B_x_t.elasticity_means[sku]
            pool_avail = float(post_state.R_x_t.zone_states[(0, sku)].atp_units)
            for z in range(1, 6):
                rate = self.system_model.compute_expected_demand_rate(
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
                z_avail = float(post_state.R_x_t.zone_states[(z, sku)].atp_units)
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
        holding = sum(
            self.tariff.holding_cost_for_zone(z) * st.on_hand_units
            for (z, _sku), st in post_state.R_x_t.zone_states.items()
        )
        return expected_rev - expected_var_cost - holding
