"""Verification suite for Two-Timescale UMF Engine, Principal GAAP & 10 Epistemic Kernels."""

from __future__ import annotations

import math

import numpy as np

from kallisto_flash_pricing.core.domain.umf_engine import (
    KallistoExogenousShock,
    KallistoMacroAction,
    KallistoSystemModel,
    build_initial_flash_state,
    compute_single_accrual_holding_comparison,
)
from kallisto_flash_pricing.core.services.epistemic_belief_service import (
    KallistoEpistemicBeliefService,
)
from kallisto_flash_pricing.core.services.gaap_accounting_service import (
    KallistoGAAPAccountingService,
)


def test_umf_single_accrual_holding_and_mass_conservation() -> None:
    model = KallistoSystemModel()
    gaap = KallistoGAAPAccountingService()
    s0 = build_initial_flash_state(
        sku_ids=("SKU_01",),
        base_prices={"SKU_01": 150.0},
        initial_pool_stock={"SKU_01": 100},
        initial_zone_stock={"SKU_01": (10, 10, 10, 10, 10)},
    )
    assert s0.R_t.total_on_hand_all() == 150

    action = KallistoMacroAction(
        macro_hour=0,
        markdown_depths={"SKU_01": 0.1},
        rebalance_requests={"SKU_01": (10, 10, 10, 10, 10)},
        propensity=1.0,
        policy_name="Test",
    )
    post, commits, plans = model.apply_macro_decision(s0, action)
    assert len(commits) == 1
    assert len(plans) == 1
    assert post.R_x_t.total_on_hand_all() == 150

    shock = KallistoExogenousShock(
        macro_hour=0,
        arrivals_by_zone_sku={(1, "SKU_01"): 5, (2, "SKU_01"): 25},
        fallback_accept_rates={1: 1.0, 2: 1.0},
        competitor_prices={"SKU_01": 110.0},
    )
    s1, settlement = model.exogenous_transition(post, shock)
    assert settlement.local_fulfilled == 25  # 5 in z=1 + 20 in z=2
    assert settlement.pool_fallback_fulfilled == 5
    assert settlement.units_sold == 30
    assert s1.R_t.total_on_hand_all() == 120
    assert settlement.competitor_undercut_triggered is True

    # Holding theorem proof (INV-05): single macro accrual avoids 3,600x inflation
    macro_h, micro_h, ratio = compute_single_accrual_holding_comparison([120], 0.15, 3600)
    assert math.isclose(ratio, 3600.0)
    assert math.isclose(micro_h, macro_h * 3600.0)

    # GAAP ASC 606 reconciliation closure
    stmt = gaap.build_campaign_statement(
        settlements=[settlement], initial_state=s0, terminal_state=s1
    )
    assert stmt.units_sold + stmt.units_unsold == stmt.initial_units == 150
    assert gaap.classify_legal_role(gross_transaction_price=150.0, supplier_cost=67.5) == (
        "PRINCIPAL"
    )
    rev_unshipped, liab_unshipped, net_unshipped = gaap.evaluate_micro_checkout_contribution(
        unit_price=135.0,
        unit_cogs=67.5,
        quantity=2,
        fulfilled_zone=1,
        is_carrier_dispatched_asc606=False,
    )
    assert rev_unshipped == 0.0
    assert liab_unshipped == 270.0
    assert net_unshipped == 0.0


def test_all_ten_epistemic_kernels() -> None:
    svc = KallistoEpistemicBeliefService()

    # 1. Chopin SMC Particle Filter
    smc = svc.filter_viral_intensity_smc([4, 6, 12, 18, 15], n_particles=150, seed=42)
    assert smc.posterior_intensity_multiplier > 1.0
    assert 0.0 < smc.final_ess <= 150.0

    # 2. Settles Censored Demand Active Learner
    post = svc.update_censored_demand_belief(
        demand_grid=[2.0, 5.0, 10.0, 20.0], stocking_level=5.0, observed_sales=5.0
    )
    assert len(post) == 4
    assert math.isclose(sum(post), 1.0, abs_tol=1e-6)

    # 3. Manski Partial Identification & Fractional Minimax Regret
    bounds = svc.compute_censored_demand_partial_bounds(
        observed_mean=80.0,
        uncensored_prob=0.6,
        y_min=0.0,
        y_max=150.0,
        alt_interval=(40.0, 90.0),
    )
    assert bounds.worst_case_lower <= 80.0 <= bounds.worst_case_upper
    assert bounds.minimax_regret_choice_prob_b is not None
    assert 0.0 <= bounds.minimax_regret_choice_prob_b <= 1.0

    # 4. Bühlmann-Straub Credibility Shrinkage
    cred = svc.shrink_sparse_sku_zone_rates(
        risk_observations=[np.array([0.10, 0.12]), np.array([0.30])],
        exposure_weights=[np.array([100.0, 100.0]), np.array([5.0])],
    )
    assert len(cred.credibility_weights) == 2
    assert cred.credibility_weights[0] > cred.credibility_weights[1]

    # 5. SafeBayes eta Selection
    theta_grid = np.array([0.5, 1.0, 1.5])
    prior = np.array([1 / 3, 1 / 3, 1 / 3])
    step_losses = np.array([[0.2, 0.4, 0.9], [0.3, 0.35, 0.85], [0.25, 0.38, 0.95]])
    eta = svc.select_misspecification_safe_eta(
        theta_grid=theta_grid, prior_weights=prior, step_losses_matrix=step_losses
    )
    assert 0.0 < eta <= 1.0

    # 6. Nagle EVE & Promo Renewal Churn Cliff
    eve, be_delta, churn_ratio, is_risky = svc.evaluate_eve_and_promo_churn(
        reference_price=100.0,
        positive_monetary_drivers=30.0,
        negative_monetary_drivers=5.0,
        promo_price=60.0,
        regular_price=100.0,
        unit_variable_cost=45.0,
    )
    assert math.isclose(eve.total_economic_value, 125.0)
    assert be_delta > 0.0
    assert churn_ratio > 0.0
    assert is_risky is True

    # 7. Coles POT-GPD Extreme Value Theory + Expected Shortfall
    rng = np.random.default_rng(np.random.PCG64(7))
    samples = rng.pareto(a=3.0, size=300) * 10.0
    tail = svc.analyze_tail_risk_pot_gpd(
        samples=samples, threshold=float(np.quantile(samples, 0.80)), alpha_risk=0.95
    )
    assert tail.es_alpha >= tail.var_alpha

    # 8. Kaplan-Meier Competing-Risk Aalen-Johansen CIF
    cif = svc.estimate_net_cash_realization_competing_risks(
        times=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        event_types=[1, 1, 2, 0, 1, 2],
    )
    assert 0.0 <= cif.cum_incidence_paid <= 1.0
    assert 0.0 <= cif.cum_incidence_denied <= 1.0

    # 9. Bojinov Minimax Switchback Design & Inference
    outcomes = [100.0 + float(i % 3) * 5.0 for i in range(24)]
    sw = svc.design_and_infer_flash_switchback(
        horizon_t=24, carryover_m=2, outcomes=outcomes, seed=11
    )
    assert len(sw.assignments) == 24
    assert sw.inference is not None

    # 10. SWITCH-DR OPE + G-ESS Axioms & Debiased Sinkhorn OT Drift
    n = 20
    pi_all = np.tile(np.array([0.8, 0.2]), (n, 1))
    mu_all = np.tile(np.array([0.5, 0.5]), (n, 1))
    r_hat = np.tile(np.array([0.6, 0.3]), (n, 1))
    logged = [0 if i % 2 == 0 else 1 for i in range(n)]
    rewards = np.array([0.65 if a == 0 else 0.25 for a in logged], dtype=float)
    ope = svc.evaluate_off_policy_switch_dr(
        rewards=rewards,
        logged_actions=logged,
        pi_all_actions=pi_all,
        mu_all_actions=mu_all,
        r_hat_all_actions=r_hat,
        r_max=1.0,
    )
    assert ope.gess_axioms_all_passed is True
    assert ope.gess_kong > 0.0

    drift = svc.detect_optimal_transport_drift(
        source=rng.normal(0.0, 1.0, size=50),
        target=rng.normal(3.5, 1.0, size=50),
        seed=5,
    )
    assert drift.shift_detected is True
    assert drift.wasserstein_1d > 1.0
