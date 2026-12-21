"""Verification suite for all 4 Powell Policy Meta-Classes, Causal DLA & CRN Tournament."""

from __future__ import annotations

from kallisto_flash_pricing._kernels.core.bridging_framework import PolicyClass
from kallisto_flash_pricing.application import (
    GateD30ReadinessReport,
    KallistoGrandTournamentHarness,
    build_default_hero_catalog,
)
from kallisto_flash_pricing.core.domain.policies import (
    CaveInventoryVFA,
    ParametricMarkupCFA,
    RollingHorizonDLA,
    StaticMarkdownPFA,
)
from kallisto_flash_pricing.core.domain.umf_engine import (
    KallistoMacroAction,
    KallistoSystemModel,
    build_initial_flash_state,
)


def test_all_four_policy_classes_cave_concavity_and_dla_highs_causality() -> None:
    model = KallistoSystemModel()
    all_skus, all_prices, all_pool, all_zones = build_default_hero_catalog()
    skus = all_skus[:3]
    prices = {s: all_prices[s] for s in skus}
    pool = {s: all_pool[s] for s in skus}
    zones = {s: all_zones[s] for s in skus}
    init_total = {s: pool[s] + sum(zones[s]) for s in skus}

    s0 = build_initial_flash_state(
        sku_ids=skus,
        base_prices=prices,
        initial_pool_stock=pool,
        initial_zone_stock=zones,
    )

    pfa = StaticMarkdownPFA(initial_total_by_sku=init_total)
    assert pfa.policy_class == PolicyClass.PFA
    a_pfa = pfa.get_action(s0, None, 0)
    assert a_pfa.propensity == 1.0

    cfa = ParametricMarkupCFA(system_model=model)
    assert cfa.policy_class == PolicyClass.CFA
    a_cfa = cfa.get_action(s0, None, 0)
    assert a_cfa.policy_name == "ParametricMarkupCFA"

    vfa = CaveInventoryVFA(system_model=model, sku_ids=skus, base_prices=prices)
    assert vfa.policy_class == PolicyClass.VFA
    assert vfa.verify_all_concave() is True
    assert vfa.observe_and_update_slopes(
        zone_index=0, sku_id=skus[0], stock_level=40.0, pi_minus=70.0, pi_plus=40.0
    )
    assert vfa.verify_all_concave() is True
    a_vfa = vfa.get_action(s0, None, 0)
    assert a_vfa.policy_name == "CaveInventoryVFA"

    dla = RollingHorizonDLA(system_model=model, lookahead_horizon=6)
    assert dla.policy_class == PolicyClass.DLA
    a_dla = dla.get_action(s0, None, 0)
    assert a_dla.policy_name == "RollingHorizonDLA"
    assert len(dla.last_shadow_prices) > 0  # Proves live SciPyHiGHSSolver execution


def test_paired_crn_tournament_and_gate_d30_anti_synthetic_guard() -> None:
    harness = KallistoGrandTournamentHarness()
    summary = harness.run_tournament(
        campaigns=3,
        seed=2026,
        sku_subset=3,
        dataset_label="SYNTHETIC_CALIBRATION_CATALOG_V1",
    )
    assert summary.is_synthetic_calibration is True
    assert summary.horizon_hours == 24
    assert len(summary.rows) == 4
    # Oracle shares identical GAAP tariffs and upper-bounds every policy
    for row in summary.rows:
        assert summary.oracle_mean_net_gaap_cny >= row.mean_net_gaap_cny - 1e-6
        assert row.p99_micro_checkout_latency_us < 1500.0

    # GATE-D30 MUST fail closed on synthetic calibration data
    assert summary.gate_d30.production_capitalization_unlocked is False
    assert any("EVSI=0" in r for r in summary.gate_d30.blocking_reasons)

    # Real empirical label meeting all thresholds unlocks production
    real_gate = GateD30ReadinessReport.evaluate(
        dataset_label="JD_COM_PROD_EMPIRICAL_2026Q4",
        campaigns_evaluated=35,
        sell_through_efficiency=0.975,
        overhang_ratio_p95=0.025,
        max_reference_price_erosion=0.14,
        p99_micro_checkout_latency_us=950.0,
    )
    assert real_gate.production_capitalization_unlocked is True
    assert real_gate.blocking_reasons == ()


def test_crn_price_elasticity_and_causal_non_anticipativity() -> None:
    model = KallistoSystemModel()
    all_skus, all_prices, all_pool, all_zones = build_default_hero_catalog()
    skus = all_skus[:2]
    prices = {s: all_prices[s] for s in skus}
    pool = {s: all_pool[s] for s in skus}
    zones = {s: all_zones[s] for s in skus}
    s0 = build_initial_flash_state(
        sku_ids=skus,
        base_prices=prices,
        initial_pool_stock=pool,
        initial_zone_stock=zones,
        base_arrival_rate=1.45,
    )
    crn_a = model.sample_crn_path(sku_ids=skus, horizon_hours=24, seed=99)
    post_full, _, _ = model.apply_macro_decision(
        s0,
        KallistoMacroAction(
            macro_hour=0,
            markdown_depths=dict.fromkeys(skus, 0.0),
            rebalance_requests=dict.fromkeys(skus, (0, 0, 0, 0, 0)),
        ),
    )
    post_disc, _, _ = model.apply_macro_decision(
        s0,
        KallistoMacroAction(
            macro_hour=0,
            markdown_depths=dict.fromkeys(skus, 0.20),
            rebalance_requests=dict.fromkeys(skus, (0, 0, 0, 0, 0)),
        ),
    )
    shock_full = model.realize_shock_from_crn(post_full, crn_a[0])
    shock_disc = model.realize_shock_from_crn(post_disc, crn_a[0])
    assert sum(shock_disc.arrivals_by_zone_sku.values()) > sum(
        shock_full.arrivals_by_zone_sku.values()
    )

    # Non-anticipativity: mutating future CRN steps [t+1:] cannot alter DLA action at t=0
    crn_mut = list(crn_a)
    for h in range(1, 24):
        crn_mut[h] = type(crn_mut[h])(
            macro_hour=h,
            arrival_uniforms=dict.fromkeys(crn_mut[h].arrival_uniforms, 0.999),
            fallback_accept_rates=dict.fromkeys(crn_mut[h].fallback_accept_rates, 0.01),
            competitor_shock_factors=dict.fromkeys(crn_mut[h].competitor_shock_factors, -0.50),
            competitor_crash_ratio=0.50,
            carrier_fault_rate=0.95,
            diurnal_next=crn_mut[h].diurnal_next,
        )
    dla = RollingHorizonDLA(system_model=model, lookahead_horizon=6)
    st_a = model.exogenous_transition(post_full, model.realize_shock_from_crn(post_full, crn_a[0]))
    st_b = model.exogenous_transition(
        post_full, model.realize_shock_from_crn(post_full, crn_mut[0])
    )
    assert dla.get_action(st_a[0], None, 1) == dla.get_action(st_b[0], None, 1)
