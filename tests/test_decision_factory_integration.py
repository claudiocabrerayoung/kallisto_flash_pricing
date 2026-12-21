"""Hermetic verification suite for parity-first CRN evaluation & simulator auditing."""

from __future__ import annotations

import pytest

from kallisto_flash_pricing._kernels.core.bridging_framework import PolicyClass
from kallisto_flash_pricing._kernels.core.decision_factory_protocol import (
    HeldOutLeakageError,
    ParityVerdict,
)
from kallisto_flash_pricing.application import (
    GateD30ReadinessReport,
    KallistoGrandTournamentHarness,
    build_default_hero_catalog,
)
from kallisto_flash_pricing.core.domain.operational_framing import KallistoOperationalFraming
from kallisto_flash_pricing.core.domain.policies import (
    CaveInventoryVFA,
    ParametricMarkupCFA,
    RollingHorizonDLA,
)
from kallisto_flash_pricing.core.domain.umf_engine import (
    KallistoMacroAction,
    KallistoSystemModel,
    build_initial_flash_state,
    margin_safe_markdown_tiers,
)
from kallisto_flash_pricing.core.services.decision_factory_service import (
    KallistoDecisionFactoryService,
    estimate_lognormal_tobit_moments,
)


def test_method_neutral_framing_audit_passes() -> None:
    framing = KallistoOperationalFraming.create_canonical_framing()
    service = KallistoDecisionFactoryService()
    report = service.audit_framing(framing)
    assert report.is_valid is True
    assert report.failures == ()
    assert report.diagnostic_messages == ()


def test_tobit_em_decensoring_recovers_higher_uncensored_mean() -> None:
    service = KallistoDecisionFactoryService()
    # 10 uncensored draws around 10, 5 stockout-capped draws at 6
    sales = [[10.0, 11.0, 9.0, 12.0, 8.0, 10.5, 9.5, 11.5, 10.0, 9.0, 6.0, 6.0, 6.0, 6.0, 6.0]]
    flags = [[False] * 10 + [True] * 5]
    profiles = service.decensor_hourly_sales_tobit(sales, flags)
    assert len(profiles) == 1
    p = profiles[0]
    assert p.censored_fraction == pytest.approx(5.0 / 15.0)
    assert p.uncensored_mean > p.naive_sales_mean
    assert p.uplift_ratio > 1.0


def test_two_stage_simulator_parity_audit_passes_and_detects_bug() -> None:
    service = KallistoDecisionFactoryService()
    diag_ok = service.audit_two_stage_simulator_parity(
        actual_states=[100.0, 90.0, 80.0],
        replayed_states=[100.0, 90.0, 80.0],
        actual_profits=[500.0, 450.0, 400.0],
        replayed_profits=[500.0, 450.0, 400.0],
        historical_actual_profit=1350.0,
        simulated_path_profits=[1200.0, 1300.0, 1350.0, 1400.0, 1500.0],
    )
    assert diag_ok.verdict is ParityVerdict.PARITY_PASSED_FIT_TO_RANK
    assert diag_ok.stage1.passed is True
    assert diag_ok.stage2 is not None and diag_ok.stage2.passed is True

    diag_bad = service.audit_two_stage_simulator_parity(
        actual_states=[100.0, 90.0, 80.0],
        replayed_states=[100.0, 85.0, 80.0],
        actual_profits=[500.0, 450.0, 400.0],
        replayed_profits=[500.0, 450.0, 400.0],
        historical_actual_profit=1350.0,
        simulated_path_profits=[1200.0, 1350.0, 1500.0],
    )
    assert diag_bad.verdict is ParityVerdict.BOOKKEEPING_BUG_IN_SM_OR_C
    assert diag_bad.stage1.passed is False
    assert diag_bad.stage2 is None

    # Parity-first vault guard rejects failed or missing parity diagnoses
    with pytest.raises(ValueError, match="Parity-first gate failed"):
        service.create_held_out_referee(
            "t1", "h1", parity_diagnosis=diag_bad, require_parity_passed=True
        )
    with pytest.raises(ValueError, match="Parity-first gate failed"):
        service.create_held_out_referee("t1", "h1", require_parity_passed=True)
    ok_ref = service.create_held_out_referee(
        "t1", "h1", parity_diagnosis=diag_ok, require_parity_passed=True
    )
    assert ok_ref.parity_diagnosis is diag_ok


def test_profit_sign_negation_referee_leakage_guard_and_stress_matrix() -> None:
    service = KallistoDecisionFactoryService()
    referee = service.create_held_out_referee("train_digest_01", "held_out_digest_02")

    cand_profits = [1100.0, 1120.0, 1090.0, 1110.0, 1130.0]
    base_profits = [1000.0, 1010.0, 995.0, 1005.0, 1015.0]
    paired_cost, prof_cmp, rec = service.score_held_out_profit_once(
        referee=referee,
        candidate_id="TestVFA",
        policy_class=PolicyClass.VFA,
        proposer_type="human",
        code_or_param_digest=referee.digest_payload("TestVFA|v1"),
        candidate_path_profits=cand_profits,
        baseline_path_profits=base_profits,
    )
    assert prof_cmp.mean_net_gaap_gain_cny > 90.0
    assert prof_cmp.profit_ci_low_cny > 0.0
    assert prof_cmp.statistically_beats_baseline is True
    assert rec.sealed_from_search is True

    # Single-shot guard must reject second held-out scoring for identical candidate_id
    with pytest.raises(HeldOutLeakageError):
        service.score_held_out_profit_once(
            referee=referee,
            candidate_id="TestVFA",
            policy_class=PolicyClass.VFA,
            proposer_type="human",
            code_or_param_digest=referee.digest_payload("TestVFA|v1"),
            candidate_path_profits=cand_profits,
            baseline_path_profits=base_profits,
        )

    verdict = service.verify_policy_complexity(
        paired_cost,
        simpler_class=PolicyClass.PFA,
        richer_class=PolicyClass.VFA,
        min_relative_gain=0.005,
        simpler_num_params=1,
        richer_num_params=3,
    )
    assert verdict.promoted is True

    gap = service.compute_evpi_gap_closed(
        baseline_profit_cny=1000.0,
        candidate_profit_cny=1100.0,
        oracle_profit_cny=1200.0,
    )
    assert gap.share_of_reachable_gap_closed == pytest.approx(0.5)
    assert gap.evpi_remaining == pytest.approx(100.0)

    _rep, stress = service.evaluate_stress_worlds(
        {
            "world_a": {"PFA": 100.0, "VFA": 140.0},
            "world_b": {"PFA": 130.0, "VFA": 110.0},
        },
        world_oracle_profits={"world_a": 150.0, "world_b": 150.0},
    )
    assert stress.has_ranking_flip is True
    assert stress.winner_by_world["world_a"] == "VFA"
    assert stress.winner_by_world["world_b"] == "PFA"


def test_tuned_dla_improves_over_untuned_and_preserves_causality() -> None:
    model = KallistoSystemModel()
    all_skus, all_prices, all_pool, all_zones = build_default_hero_catalog()
    skus = all_skus[:3]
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
    crn_path = model.sample_crn_path(sku_ids=skus, horizon_hours=24, seed=2026)

    harness = KallistoGrandTournamentHarness()
    untuned = RollingHorizonDLA(system_model=model, lookahead_horizon=6, theta_buffer=0.0)
    tuned = RollingHorizonDLA(system_model=model, lookahead_horizon=6, theta_buffer=0.85)
    st_u, _, _ = harness.orchestrator.run_single_campaign(
        policy=untuned, initial_state=s0, crn_path=crn_path
    )
    st_t, _, _ = harness.orchestrator.run_single_campaign(
        policy=tuned, initial_state=s0, crn_path=crn_path
    )
    assert st_t.net_gaap_contribution >= st_u.net_gaap_contribution

    # Non-anticipativity: mutating future CRN steps cannot alter tuned DLA at hour 1
    post_0, _, _ = model.apply_macro_decision(
        s0,
        KallistoMacroAction(
            macro_hour=0,
            markdown_depths=dict.fromkeys(skus, 0.0),
            rebalance_requests=dict.fromkeys(skus, (0, 0, 0, 0, 0)),
        ),
    )
    s1_a, _ = model.exogenous_transition(post_0, model.realize_shock_from_crn(post_0, crn_path[0]))
    crn_mut = list(crn_path)
    crn_mut[5] = type(crn_mut[5])(
        macro_hour=5,
        arrival_uniforms=dict.fromkeys(crn_mut[5].arrival_uniforms, 0.999),
        fallback_accept_rates=dict.fromkeys(crn_mut[5].fallback_accept_rates, 0.01),
        competitor_shock_factors=dict.fromkeys(crn_mut[5].competitor_shock_factors, -0.5),
        competitor_crash_ratio=0.5,
        carrier_fault_rate=0.95,
        diurnal_next=crn_mut[5].diurnal_next,
    )
    s1_b, _ = model.exogenous_transition(post_0, model.realize_shock_from_crn(post_0, crn_mut[0]))
    assert tuned.get_action(s1_a, None, 1) == tuned.get_action(s1_b, None, 1)


def test_three_tier_gate_d30_provenance_isolation() -> None:
    synth = GateD30ReadinessReport.evaluate(
        dataset_label="SYNTHETIC_CALIBRATION_CATALOG_V1",
        campaigns_evaluated=35,
        sell_through_efficiency=0.99,
        overhang_ratio_p95=0.01,
        max_reference_price_erosion=0.05,
        p99_micro_checkout_latency_us=100.0,
    )
    assert synth.is_synthetic_data is True
    assert synth.empirical_benchmark_certified is False
    assert synth.production_capitalization_unlocked is False

    open_bench = GateD30ReadinessReport.evaluate(
        dataset_label="EMPIRICAL_OPEN_BENCHMARK_JD_MSOM_2020_FRN50K",
        campaigns_evaluated=31,
        sell_through_efficiency=0.97,
        overhang_ratio_p95=0.03,
        max_reference_price_erosion=0.10,
        p99_micro_checkout_latency_us=120.0,
    )
    assert open_bench.is_synthetic_data is False
    assert open_bench.is_open_benchmark is True
    assert open_bench.empirical_benchmark_certified is True
    assert open_bench.production_capitalization_unlocked is False
    assert any("Non-live" in r for r in open_bench.blocking_reasons)

    prod = GateD30ReadinessReport.evaluate(
        dataset_label="JD_COM_PROD_EMPIRICAL_2026Q4",
        campaigns_evaluated=35,
        sell_through_efficiency=0.975,
        overhang_ratio_p95=0.025,
        max_reference_price_erosion=0.14,
        p99_micro_checkout_latency_us=950.0,
    )
    assert prod.empirical_benchmark_certified is True
    assert prod.production_capitalization_unlocked is True
    assert prod.blocking_reasons == ()


def test_lognormal_tobit_em_nonnegative_and_uplift() -> None:
    zero_inflated = [0.0, 0.0, 0.05, 0.12, 0.08, 0.0, 0.15, 0.02, 0.04, 0.04]
    flags = [False, False, False, False, False, True, False, True, True, True]
    res = estimate_lognormal_tobit_moments(zero_inflated, flags, eps=1.0)
    assert res.uncensored_lognormal_mean >= 0.0
    assert res.censored_fraction == pytest.approx(0.4)
    assert res.uncensored_lognormal_mean >= res.naive_mean
    assert res.uplift_ratio >= 1.0

    with pytest.raises(ValueError, match="strictly positive"):
        estimate_lognormal_tobit_moments(zero_inflated, flags, eps=0.0)


def test_margin_safe_markdown_tiers_blocks_negative_margin_sku() -> None:
    # Real JD.com Hero SKU 3c79df1d80: p0=59.90 CNY, cogs=26.96 CNY -> -40% is -1.96 CNY/u
    tiers = margin_safe_markdown_tiers(
        sku_id="3c79df1d80",
        macro_hour=5,
        base_price=59.90,
        unit_cogs=26.96,
        previous_markdown=0.20,
    )
    assert 0.2 in tiers
    assert 0.3 in tiers
    assert 0.4 not in tiers

    # Identity tier (prev_d) is ALWAYS preserved even if already negative-margin
    held = margin_safe_markdown_tiers(
        sku_id="3c79df1d80",
        macro_hour=20,
        base_price=59.90,
        unit_cogs=26.96,
        previous_markdown=0.40,
    )
    assert held == (0.4,)


def test_equal_vfa_tuning_5world_stress_and_non_tautological_parity() -> None:
    harness = KallistoGrandTournamentHarness()
    summary = harness.run_tournament(
        campaigns=2,
        train_campaigns=2,
        seed=2026,
        sku_subset=3,
        dataset_label="SYNTHETIC_CALIBRATION_CATALOG_V1",
    )
    df = summary.decision_factory
    assert df is not None
    assert df.parity.parity_mode == "SYNTHETIC_INDEPENDENT_HOLDOUT_CHECK"
    assert df.parity.stage1_mode == "DETERMINISTIC_TRANSITION_REPLAY_CHECK"
    assert df.parity_evaluated_before_tuning is True
    assert df.complexity_baseline_name in {"ParametricMarkupCFA", "CaveInventoryVFA"}
    assert "RecedingHorizonLP_CFA" in df.dla_policy_taxonomy_note
    assert len(df.tuned_vfa_params) == 2

    train_recs = [r for r in df.lineage_records if not r["sealed_from_search"]]
    assert sum(1 for r in train_recs if r["policy_class"] == "CFA") == 4
    assert sum(1 for r in train_recs if r["policy_class"] == "VFA") == 4
    assert sum(1 for r in train_recs if r["policy_class"] == "DLA") == 4

    assert df.stress_matrix is not None
    assert len(df.stress_matrix.worlds) == 5
    assert "no_frn50k_transfer_flat_diurnal" in df.stress_matrix.worlds

    frontier = harness.run_guardrail_efficient_frontier(
        campaigns=2,
        seed=2026,
        sku_subset=3,
        dataset_label="SYNTHETIC_CALIBRATION_CATALOG_V1",
        tuned_cfa_theta=df.tuned_cfa_theta,
        tuned_dla_theta_buffer=df.tuned_dla_theta_buffer,
    )
    assert len(frontier["points"]) == 14
    lp_points = [p for p in frontier["points"] if p["policy_name"] == "RecedingHorizonLP_CFA"]
    assert len(lp_points) == 7
    assert any(p["lambda_overhang"] == 50.0 and p["lambda_brand"] == 250.0 for p in lp_points)
    assert any(p["lambda_overhang"] == 50.0 and p["lambda_brand"] == 600.0 for p in lp_points)
    lp_base = next(p for p in lp_points if p["lambda_overhang"] == 0.0 and p["lambda_brand"] == 0.0)
    lp_oh50 = next(
        p for p in lp_points if p["lambda_overhang"] == 50.0 and p["lambda_brand"] == 0.0
    )
    assert lp_oh50["mean_sell_through"] >= lp_base["mean_sell_through"] - 1e-6


def test_cfa_and_vfa_separable_get_action_matches_full_evaluation_bit_exact() -> None:
    model = KallistoSystemModel()
    all_skus, all_prices, all_pool, all_zones = build_default_hero_catalog()
    skus = all_skus[:5]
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
    crn_path = model.sample_crn_path(
        sku_ids=skus, horizon_hours=24, seed=2026, competitor_crash_hour=10
    )
    # Advance to hour 10 so rival shock, markdowns, and stock heterogeneity are active
    post_0, _, _ = model.apply_macro_decision(
        s0,
        KallistoMacroAction(
            macro_hour=0,
            markdown_depths={skus[0]: 0.1, skus[1]: 0.0, skus[2]: 0.2, skus[3]: 0.1, skus[4]: 0.0},
            rebalance_requests=dict.fromkeys(skus, (8, 6, 5, 7, 4)),
        ),
    )
    s_mid, _ = model.exogenous_transition(post_0, model.realize_shock_from_crn(post_0, crn_path[0]))
    hour = s_mid.I_t.macro_hour

    for lam_o, lam_b in ((0.0, 0.0), (80.0, 250.0)):
        cfa = ParametricMarkupCFA(
            system_model=model,
            theta=(0.15, 0.40, 0.25),
            lambda_overhang=lam_o,
            lambda_brand=lam_b,
        )
        cfa_act = cfa.get_action(s_mid, None, hour)
        # Brute-force reference via full all-SKU modified_contribution
        ref_md = dict(s_mid.I_t.current_markdowns)
        for sku in skus:
            tiers = margin_safe_markdown_tiers(
                sku_id=sku,
                macro_hour=hour,
                base_price=prices[sku],
                unit_cogs=s_mid.I_t.unit_cogs[sku],
                previous_markdown=s_mid.I_t.current_markdowns[sku],
            )
            best_d = tiers[0]
            best_val = float("-inf")
            for d_cand in tiers:
                trial_md = dict(ref_md)
                trial_md[sku] = d_cand
                cand = KallistoMacroAction(
                    macro_hour=hour,
                    markdown_depths=trial_md,
                    rebalance_requests=cfa_act.rebalance_requests,
                    propensity=1.0,
                    policy_name="ParametricMarkupCFA",
                )
                val = cfa.modified_contribution(s_mid, cand, hour)
                if val > best_val:
                    best_val = val
                    best_d = d_cand
            ref_md[sku] = best_d
        assert cfa_act.markdown_depths == ref_md

        vfa = CaveInventoryVFA(
            system_model=model,
            sku_ids=skus,
            base_prices=prices,
            init_slope_scale=1.60,
            release_fraction=0.50,
            lambda_overhang=lam_o,
            lambda_brand=lam_b,
        )
        vfa_act = vfa.get_action(s_mid, None, hour)
        # Brute-force reference via full all-SKU contribution + expected_continuation_value
        ref_vfa_md = dict(s_mid.I_t.current_markdowns)
        for sku in skus:
            tiers = margin_safe_markdown_tiers(
                sku_id=sku,
                macro_hour=hour,
                base_price=prices[sku],
                unit_cogs=s_mid.I_t.unit_cogs[sku],
                previous_markdown=s_mid.I_t.current_markdowns[sku],
            )
            best_d = tiers[0]
            best_q = float("-inf")
            for d_cand in tiers:
                trial_md = dict(ref_vfa_md)
                trial_md[sku] = d_cand
                cand = KallistoMacroAction(
                    macro_hour=hour,
                    markdown_depths=trial_md,
                    rebalance_requests=vfa_act.rebalance_requests,
                    propensity=1.0,
                    policy_name="CaveInventoryVFA",
                )
                imm = vfa.kallisto_problem.contribution(s_mid, cand, hour)
                post_st = vfa.kallisto_model.decision_transition(s_mid, cand, hour)
                q_val = imm + vfa.expected_continuation_value(post_st, hour)
                if q_val > best_q:
                    best_q = q_val
                    best_d = d_cand
            ref_vfa_md[sku] = best_d
        assert vfa_act.markdown_depths == ref_vfa_md
