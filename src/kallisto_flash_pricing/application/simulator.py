"""CLI entrypoint for Project Kallisto parity-first CRN policy evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kallisto_flash_pricing.application.flash_campaign_orchestrator import (
    KallistoGrandTournamentHarness,
)
from kallisto_flash_pricing.core.services.decision_factory_service import (
    KallistoEmpiricalCalibrationProfile,
)


def main(argv: list[str] | None = None) -> int:
    """Execute paired CRN 4-policy + Clairvoyant Oracle benchmark and print honest report."""
    parser = argparse.ArgumentParser(
        description="Project Kallisto (FORM-01) Two-Timescale Parity-First CRN Tournament"
    )
    parser.add_argument("--campaigns", type=int, default=4, help="Held-out paired 24h campaigns")
    parser.add_argument("--train-campaigns", type=int, default=2, help="Train-split tuning paths")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic PCG64 seed")
    parser.add_argument("--skus", type=int, default=5, help="Hero SKU count subset (1..20)")
    parser.add_argument(
        "--dataset-label",
        type=str,
        default="SYNTHETIC_CALIBRATION_CATALOG_V1",
        help="Explicit epistemic provenance label",
    )
    parser.add_argument(
        "--calibration-json",
        type=str,
        default="",
        help="Optional path to empirical calibration profile JSON (JD.com + FRN-50K)",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Optional path to export JSON tournament summary fixture",
    )
    parser.add_argument(
        "--frontier-json",
        type=str,
        default="",
        help="Optional path to run and export Lagrangian Guardrail Efficient Frontier JSON",
    )
    args = parser.parse_args(argv)

    cal_profile: KallistoEmpiricalCalibrationProfile | None = None
    label = args.dataset_label
    if args.calibration_json:
        raw_cal = json.loads(Path(args.calibration_json).read_text(encoding="utf-8"))
        cal_profile = KallistoEmpiricalCalibrationProfile.from_dict(raw_cal)
        if args.dataset_label == "SYNTHETIC_CALIBRATION_CATALOG_V1":
            label = cal_profile.dataset_label

    harness = KallistoGrandTournamentHarness()
    summary = harness.run_tournament(
        campaigns=args.campaigns,
        seed=args.seed,
        sku_subset=max(1, min(20, args.skus)),
        dataset_label=label,
        calibration_profile=cal_profile,
        train_campaigns=max(1, args.train_campaigns),
    )

    banner = (
        "EMPIRICAL OPEN-BENCHMARK"
        if (not summary.is_synthetic_calibration and summary.gate_d30.is_open_benchmark)
        else (
            "SYNTHETIC CALIBRATION BENCHMARK"
            if summary.is_synthetic_calibration
            else "PRODUCTION BENCHMARK"
        )
    )
    print("======================================================================")
    print(f"Project Kallisto [{banner}] — Parity-First CRN Evaluation")
    print(f"Dataset: {summary.dataset_label} | Seed: {summary.seed} | {summary.campaigns}x24h")
    print(f"Clairvoyant Oracle Mean Net GAAP: CNY {summary.oracle_mean_net_gaap_cny:,.2f}")
    print("----------------------------------------------------------------------")
    print(
        f"{'Policy':<22} {'Class':<5} {'Net GAAP':>12} {'SellThr':>8} "
        f"{'p95Over':>8} {'Erode':>7} {'MacP99':>9} {'MicP99':>8}"
    )
    for row in summary.rows:
        print(
            f"{row.policy_name:<22} {row.policy_class:<5} "
            f"{row.mean_net_gaap_cny:>12,.2f} {row.mean_sell_through:>7.2%} "
            f"{row.p95_overhang_ratio:>7.2%} {row.max_reference_erosion:>6.2%} "
            f"{row.p99_macro_decision_latency_us:>9.1f} "
            f"{row.p99_micro_checkout_latency_us:>8.1f}"
        )
    print("----------------------------------------------------------------------")
    print(
        f"Champion: {summary.champion_policy_name} | "
        f"VSS vs PFA: CNY {summary.vss_vs_pfa_cny:,.2f} | "
        f"EVPI: CNY {summary.evpi_cny:,.2f}"
    )
    df = summary.decision_factory
    if df is not None:
        print(
            f"Frame Valid: {df.framing_is_valid} | "
            f"Parity First={df.parity_evaluated_before_tuning} ({df.parity.parity_mode}, "
            f"Stage1={df.parity.stage1_mode}): "
            f"{df.parity.verdict} (PIT={df.parity.stage2_empirical_pit_quantile:.3f}) | "
            f"EVPI Gap Closed: {df.share_of_reachable_gap_closed:.1%}"
        )
        print(
            f"Tuned VFA: slope_scale={df.tuned_vfa_params[0]:.2f}, "
            f"release_frac={df.tuned_vfa_params[1]:.2f} | "
            f"CFA theta={df.tuned_cfa_theta}"
        )
        print(
            f"DLA Ladder: theta*= {df.tuned_dla_theta_buffer:.2f} | "
            f"Untuned CNY {df.dla_untuned_mean_profit_cny:,.2f} -> "
            f"Tuned CNY {df.dla_tuned_mean_profit_cny:,.2f} "
            f"(+{df.dla_tuning_gain_cny:,.2f})"
        )
        print(
            f"Complexity Gate vs {df.complexity_baseline_name} Promoted: "
            f"{df.complexity_verdict_promoted}"
        )
        print(f"  {df.complexity_verdict_rationale}")
        if df.stress_matrix is not None:
            print(
                f"Stress Matrix Flip: {df.stress_matrix.has_ranking_flip} | "
                f"Minimax-Regret Winner: {df.stress_matrix.minimax_regret_policy}"
            )
    print(
        f"GATE-D30 Empirical Certified: {summary.gate_d30.empirical_benchmark_certified} | "
        f"Prod Unlocked: {summary.gate_d30.production_capitalization_unlocked}"
    )
    for reason in summary.gate_d30.blocking_reasons:
        print(f"  [BLOCKED] {reason}")
    print("======================================================================")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"Exported JSON summary to {out_path}")

    if args.frontier_json:
        f_path = Path(args.frontier_json)
        f_path.parent.mkdir(parents=True, exist_ok=True)
        tuned_cfa = (
            summary.decision_factory.tuned_cfa_theta
            if summary.decision_factory is not None
            else (0.30, 0.25, 0.35)
        )
        tuned_dla = (
            summary.decision_factory.tuned_dla_theta_buffer
            if summary.decision_factory is not None
            else 0.85
        )
        frontier = harness.run_guardrail_efficient_frontier(
            campaigns=args.campaigns,
            seed=args.seed,
            sku_subset=max(1, min(20, args.skus)),
            dataset_label=label,
            calibration_profile=cal_profile,
            tuned_cfa_theta=tuned_cfa,
            tuned_dla_theta_buffer=tuned_dla,
        )
        f_path.write_text(json.dumps(frontier, indent=2) + "\n", encoding="utf-8")
        print(f"Exported Guardrail Efficient Frontier to {f_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
