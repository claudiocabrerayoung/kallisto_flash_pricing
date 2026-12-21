"""
Parity-First Evaluation Protocol: Framing Audit, Parity Gate, CRN Referee & Lineage Vault.

Theoretical Foundations:
------------------------
Powell, W. B. (2022). "Reinforcement Learning and Stochastic Optimization" (Wiley).
DeJans, A., Jr. (2025). "Rethinking MILP as a Policy" (Bit Bros LLC).
DeJans, A., Jr. (2026). "Decisions Under Uncertainty: Modeling Sequential Decisions
and Designing Policies" (44-slide practitioner mini-course, Bit Bros LLC; companion to
DeJans, A., Jr. & Elam, J. B., "The Decision Factory").

Architectural Purity:
---------------------
Domain-pure Core module (stdlib + NumPy + SciPy stats + sibling core enums only).
Zero infrastructure, database, or network imports.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
from scipy import stats

from kallisto_flash_pricing._kernels.core.bridging_framework import PolicyClass

# ---------------------------------------------------------------------------
# 1. Five-Box Variable Taxonomy & Method-Neutral Frame Validator
# ---------------------------------------------------------------------------


class FramingVariableBox(Enum):
    """Five-box variable taxonomy mapping problem elements onto UMF components."""

    DECISION_NOW = "x_t: chosen now by this decision owner"
    KNOWN_STATE = "R_t, I_t: known exactly at decision time"
    BELIEF_STATE = "B_t: known only as a probability distribution"
    EXOGENOUS_LATER = "W_{t+1}: revealed only after decision x_t"
    SYSTEM_MODEL = "S^M, C: rule governing evolution and cost ledger"


class FramingFailureCode(Enum):
    """Common problem-framing failure modes detected before simulation."""

    METHOD_NAMED_IN_FRAME = "METHOD_NAMED_IN_FRAME"
    FORECAST_TREATED_AS_TRUTH = "FORECAST_TREATED_AS_TRUTH"
    MISSING_PIPELINE_STATE = "MISSING_PIPELINE_STATE"
    FIXED_LEAD_TIME_OR_100PCT_FILL = "FIXED_LEAD_TIME_OR_100PCT_FILL"
    WRONG_DECISION_SCOPE = "WRONG_DECISION_SCOPE"
    POLICY_GRADES_ITSELF = "POLICY_GRADES_ITSELF"


@dataclass(frozen=True, slots=True)
class VariableBoxEntry:
    """Single variable declaration audited by `MethodNeutralFrameValidator`."""

    name: str
    box: FramingVariableBox
    can_change_this_period: bool = False
    known_exactly_now: bool = False
    known_only_as_distribution: bool = False
    observed_only_after_decision: bool = False
    governs_system_evolution: bool = False


@dataclass(frozen=True, slots=True)
class FrameAuditReport:
    """Immutable result of auditing a sequential decision problem frame."""

    is_valid: bool
    failures: tuple[FramingFailureCode, ...]
    diagnostic_messages: tuple[str, ...]


_SOLVER_LENS_PATTERN = re.compile(
    r"\b("
    r"milp|mixed[\s-]+integer|mdp|pomdp|reinforcement[\s-]+learning|rl|"
    r"mpc|model[\s-]+predictive[\s-]+control|neural[\s-]+net(?:work)?|"
    r"q[\s-]*learning|dqn|ppo|linear[\s-]+program(?:ming)?|integer[\s-]+program(?:ming)?"
    r")\b",
    re.IGNORECASE,
)

_BELIEF_UNCERTAINTY_TOKENS = ("error", "sigma", "uncertainty", "cv", "std", "dist", "variance")
_PIPELINE_TOKENS = (
    "pipeline",
    "on_order",
    "on-order",
    "open_po",
    "open po",
    "in_transit",
    "in-transit",
)
_EXOG_SUPPLY_TOKENS = ("lead_time", "lead time", "leadtime", "lt", "receipt", "fill")


class MethodNeutralFrameValidator:
    """
    Separates a method-neutral problem frame from solver assumptions
    and validates UMF placement.
    """

    @staticmethod
    def classify_variable(
        *,
        can_change_this_period: bool = False,
        known_exactly_now: bool = False,
        known_only_as_distribution: bool = False,
        observed_only_after_decision: bool = False,
        governs_system_evolution: bool = False,
    ) -> FramingVariableBox:
        """Applies the five-question classification test; rejects empty or ambiguous flags."""
        matches: list[FramingVariableBox] = []
        if can_change_this_period:
            matches.append(FramingVariableBox.DECISION_NOW)
        if known_exactly_now:
            matches.append(FramingVariableBox.KNOWN_STATE)
        if known_only_as_distribution:
            matches.append(FramingVariableBox.BELIEF_STATE)
        if observed_only_after_decision:
            matches.append(FramingVariableBox.EXOGENOUS_LATER)
        if governs_system_evolution:
            matches.append(FramingVariableBox.SYSTEM_MODEL)

        if len(matches) == 0:
            raise ValueError(
                "Variable classification requires exactly one affirmative test flag; got none."
            )
        if len(matches) > 1:
            names = ", ".join(m.name for m in matches)
            raise ValueError(
                f"Ambiguous variable classification: multiple boxes matched ({names})."
            )
        return matches[0]

    @staticmethod
    def audit_frame(
        problem_statement: str,
        entries: Sequence[VariableBoxEntry],
        *,
        requires_pipeline_state: bool = False,
        requires_stochastic_lead_time: bool = False,
        simulator_independent_of_policy: bool = True,
    ) -> FrameAuditReport:
        """Audits a problem statement and variable declarations against all 6 framing failures."""
        failures: list[FramingFailureCode] = []
        messages: list[str] = []

        # 1. Method-first lens leakage
        lens_match = _SOLVER_LENS_PATTERN.search(problem_statement)
        if lens_match is not None:
            failures.append(FramingFailureCode.METHOD_NAMED_IN_FRAME)
            messages.append(
                f"Frame names solver lens '{lens_match.group(0)}'; express frame in method-neutral UMF terms."
            )

        # 2. Wrong decision scope
        for entry in entries:
            if entry.box is FramingVariableBox.DECISION_NOW and not entry.can_change_this_period:
                if FramingFailureCode.WRONG_DECISION_SCOPE not in failures:
                    failures.append(FramingFailureCode.WRONG_DECISION_SCOPE)
                messages.append(
                    f"Decision variable '{entry.name}' cannot be changed this period by this owner."
                )

        # 3. Forecast treated as truth
        has_forecast_in_known = any(
            entry.box is FramingVariableBox.KNOWN_STATE and "forecast" in entry.name.lower()
            for entry in entries
        )
        has_forecast_error_belief = any(
            entry.box is FramingVariableBox.BELIEF_STATE
            and any(tok in entry.name.lower() for tok in _BELIEF_UNCERTAINTY_TOKENS)
            for entry in entries
        )
        if has_forecast_in_known and not has_forecast_error_belief:
            failures.append(FramingFailureCode.FORECAST_TREATED_AS_TRUTH)
            messages.append(
                "Forecast appears in KNOWN_STATE without a corresponding error/uncertainty distribution in BELIEF_STATE."
            )

        # 4. Missing pipeline state
        if requires_pipeline_state:
            has_pipeline = any(
                entry.box is FramingVariableBox.KNOWN_STATE
                and any(tok in entry.name.lower() for tok in _PIPELINE_TOKENS)
                for entry in entries
            )
            if not has_pipeline:
                failures.append(FramingFailureCode.MISSING_PIPELINE_STATE)
                messages.append(
                    "Physical inventory frame omits open on-order pipeline state from KNOWN_STATE."
                )

        # 5. Fixed lead time or 100% fill assumption
        if requires_stochastic_lead_time:
            has_exog_supply = any(
                entry.box is FramingVariableBox.EXOGENOUS_LATER
                and any(tok in entry.name.lower() for tok in _EXOG_SUPPLY_TOKENS)
                for entry in entries
            )
            if not has_exog_supply:
                failures.append(FramingFailureCode.FIXED_LEAD_TIME_OR_100PCT_FILL)
                messages.append(
                    "Frame excludes stochastic lead time or receipt/fill-rate uncertainty from EXOGENOUS_LATER."
                )

        # 6. Policy grades itself
        if not simulator_independent_of_policy:
            failures.append(FramingFailureCode.POLICY_GRADES_ITSELF)
            messages.append(
                "Evaluation simulator (S^M, C) is not independent of the policy's internal surrogate model."
            )

        return FrameAuditReport(
            is_valid=len(failures) == 0,
            failures=tuple(failures),
            diagnostic_messages=tuple(messages),
        )


# ---------------------------------------------------------------------------
# 2. Two-Stage Simulator Parity Gate & Misspecification Regret
# ---------------------------------------------------------------------------


class ParityVerdict(Enum):
    """Diagnostic verdict returned by the two-stage simulator parity audit."""

    BOOKKEEPING_BUG_IN_SM_OR_C = "BOOKKEEPING_BUG_IN_SM_OR_C"
    EXOGENOUS_W_OR_POLICY_ENCODING_MISMATCH = "EXOGENOUS_W_OR_POLICY_ENCODING_MISMATCH"
    PARITY_PASSED_FIT_TO_RANK = "PARITY_PASSED_FIT_TO_RANK"


@dataclass(frozen=True, slots=True)
class DeterministicReplayParityReport:
    """Stage 1 parity report: replay actual historical decisions/W through S^M and C."""

    max_abs_state_error: float
    mean_abs_cost_error: float
    relative_total_cost_error: float
    passed: bool


@dataclass(frozen=True, slots=True)
class StochasticPolicyParityReport:
    """Stage 2 parity report: replay encoded incumbent policy across simulated paths of W."""

    historical_actual_cost: float
    simulated_mean_cost: float
    simulated_ci_low: float
    simulated_ci_high: float
    empirical_pit_quantile: float
    planner_override_rate: float
    mean_override_magnitude: float
    passed: bool


@dataclass(frozen=True, slots=True)
class TwoStageParityDiagnosis:
    """Combined Stage 1 + Stage 2 diagnosis determining simulator ranking fitness."""

    stage1: DeterministicReplayParityReport
    stage2: StochasticPolicyParityReport | None
    verdict: ParityVerdict


class TwoStageSimulatorParityAuditor:
    """Runs two-stage simulator parity checks (bookkeeping replay and stochastic policy calibration)."""

    @staticmethod
    def audit_stage1_decision_replay(
        actual_states: Sequence[float],
        replayed_states: Sequence[float],
        actual_costs: Sequence[float],
        replayed_costs: Sequence[float],
        *,
        state_tol: float = 1e-6,
        rel_cost_tol: float = 0.01,
    ) -> DeterministicReplayParityReport:
        """Stage 1: verifies S^M state balance and C cost ledger bookkeeping fidelity."""
        if len(actual_states) == 0 or len(actual_states) != len(replayed_states):
            raise ValueError(
                "actual_states and replayed_states must be non-empty and equal length."
            )
        if len(actual_costs) == 0 or len(actual_costs) != len(replayed_costs):
            raise ValueError("actual_costs and replayed_costs must be non-empty and equal length.")

        act_s = np.asarray(actual_states, dtype=np.float64)
        rep_s = np.asarray(replayed_states, dtype=np.float64)
        act_c = np.asarray(actual_costs, dtype=np.float64)
        rep_c = np.asarray(replayed_costs, dtype=np.float64)

        max_state_err = float(np.max(np.abs(act_s - rep_s)))
        mean_cost_err = float(np.mean(np.abs(act_c - rep_c)))
        total_act = float(np.sum(act_c))
        total_rep = float(np.sum(rep_c))
        denom = max(abs(total_act), 1e-12)
        rel_cost_err = float(abs(total_rep - total_act) / denom)
        passed = bool(max_state_err <= state_tol and rel_cost_err <= rel_cost_tol)

        return DeterministicReplayParityReport(
            max_abs_state_error=max_state_err,
            mean_abs_cost_error=mean_cost_err,
            relative_total_cost_error=rel_cost_err,
            passed=passed,
        )

    @staticmethod
    def audit_stage2_policy_replay(
        historical_actual_cost: float,
        simulated_path_costs: Sequence[float],
        *,
        actual_decisions: Sequence[float] | None = None,
        encoded_rule_implied_decisions: Sequence[float] | None = None,
        interval_alpha: float = 0.05,
        override_tol: float = 1e-6,
        max_unmodeled_override_rate: float = 0.35,
    ) -> StochasticPolicyParityReport:
        """Stage 2: checks realized outcome sits within simulated W distribution and audits overrides."""
        if len(simulated_path_costs) < 2:
            raise ValueError("simulated_path_costs must contain at least 2 paths.")
        if not (0.0 < interval_alpha < 1.0):
            raise ValueError("interval_alpha must lie strictly in (0, 1).")

        sim_arr = np.asarray(simulated_path_costs, dtype=np.float64)
        ci_low = float(np.quantile(sim_arr, interval_alpha / 2.0))
        ci_high = float(np.quantile(sim_arr, 1.0 - interval_alpha / 2.0))
        sim_mean = float(np.mean(sim_arr))
        pit = float(np.mean(sim_arr <= historical_actual_cost))

        override_rate = 0.0
        mean_override_mag = 0.0
        if actual_decisions is not None or encoded_rule_implied_decisions is not None:
            if (
                actual_decisions is None
                or encoded_rule_implied_decisions is None
                or len(actual_decisions) != len(encoded_rule_implied_decisions)
                or len(actual_decisions) == 0
            ):
                raise ValueError(
                    "actual_decisions and encoded_rule_implied_decisions must both be non-empty and equal length."
                )
            act_d = np.asarray(actual_decisions, dtype=np.float64)
            imp_d = np.asarray(encoded_rule_implied_decisions, dtype=np.float64)
            diffs = np.abs(act_d - imp_d)
            override_mask = diffs > override_tol
            override_rate = float(np.mean(override_mask))
            mean_override_mag = (
                float(np.mean(diffs[override_mask])) if np.any(override_mask) else 0.0
            )

        in_interval = bool(ci_low <= historical_actual_cost <= ci_high)
        overrides_ok = bool(override_rate <= max_unmodeled_override_rate)
        passed = bool(in_interval and overrides_ok)

        return StochasticPolicyParityReport(
            historical_actual_cost=float(historical_actual_cost),
            simulated_mean_cost=sim_mean,
            simulated_ci_low=ci_low,
            simulated_ci_high=ci_high,
            empirical_pit_quantile=pit,
            planner_override_rate=override_rate,
            mean_override_magnitude=mean_override_mag,
            passed=passed,
        )

    @classmethod
    def run_two_stage_parity(
        cls,
        *,
        actual_states: Sequence[float],
        replayed_states: Sequence[float],
        actual_costs: Sequence[float],
        replayed_costs: Sequence[float],
        historical_actual_cost: float,
        simulated_path_costs: Sequence[float],
        actual_decisions: Sequence[float] | None = None,
        encoded_rule_implied_decisions: Sequence[float] | None = None,
        state_tol: float = 1e-6,
        rel_cost_tol: float = 0.01,
        interval_alpha: float = 0.05,
        override_tol: float = 1e-6,
        max_unmodeled_override_rate: float = 0.35,
    ) -> TwoStageParityDiagnosis:
        """Executes Stage 1 bookkeeping replay then Stage 2 policy replay diagnosis."""
        stage1 = cls.audit_stage1_decision_replay(
            actual_states,
            replayed_states,
            actual_costs,
            replayed_costs,
            state_tol=state_tol,
            rel_cost_tol=rel_cost_tol,
        )
        if not stage1.passed:
            return TwoStageParityDiagnosis(
                stage1=stage1,
                stage2=None,
                verdict=ParityVerdict.BOOKKEEPING_BUG_IN_SM_OR_C,
            )

        stage2 = cls.audit_stage2_policy_replay(
            historical_actual_cost,
            simulated_path_costs,
            actual_decisions=actual_decisions,
            encoded_rule_implied_decisions=encoded_rule_implied_decisions,
            interval_alpha=interval_alpha,
            override_tol=override_tol,
            max_unmodeled_override_rate=max_unmodeled_override_rate,
        )
        verdict = (
            ParityVerdict.PARITY_PASSED_FIT_TO_RANK
            if stage2.passed
            else ParityVerdict.EXOGENOUS_W_OR_POLICY_ENCODING_MISMATCH
        )
        return TwoStageParityDiagnosis(stage1=stage1, stage2=stage2, verdict=verdict)

    @staticmethod
    def compute_simulator_misspecification_regret(
        real_costs_by_theta: Sequence[float],
        sim_costs_by_theta: Sequence[float],
    ) -> dict[str, float]:
        """
        Computes real-world regret from optimizing theta on a misspecified simulator:
        regret = F_real(argmin_theta F_sim(theta)) - min_theta F_real(theta) >= 0.
        """
        if len(real_costs_by_theta) == 0 or len(real_costs_by_theta) != len(sim_costs_by_theta):
            raise ValueError(
                "real_costs_by_theta and sim_costs_by_theta must be non-empty and equal length."
            )

        real_arr = np.asarray(real_costs_by_theta, dtype=np.float64)
        sim_arr = np.asarray(sim_costs_by_theta, dtype=np.float64)
        if not (np.all(np.isfinite(real_arr)) and np.all(np.isfinite(sim_arr))):
            raise ValueError("Cost arrays must contain only finite values.")

        theta_sim_idx = int(np.argmin(sim_arr))
        theta_real_idx = int(np.argmin(real_arr))
        deployed_real_cost = float(real_arr[theta_sim_idx])
        optimal_real_cost = float(real_arr[theta_real_idx])
        real_regret = max(0.0, deployed_real_cost - optimal_real_cost)

        return {
            "theta_sim_idx": float(theta_sim_idx),
            "theta_real_idx": float(theta_real_idx),
            "deployed_real_cost": deployed_real_cost,
            "optimal_real_cost": optimal_real_cost,
            "real_regret": real_regret,
        }


# ---------------------------------------------------------------------------
# 3. CRN Paired Evaluation, Complexity Gate, EVPI Ruler & Stress Matrix
# ---------------------------------------------------------------------------


class HeldOutLeakageError(RuntimeError):
    """Raised when a search loop attempts to score a candidate on the held-out vault more than once."""


@dataclass(frozen=True, slots=True)
class PairedComparisonResult:
    """Paired Common Random Numbers (CRN) comparison (cost minimization: delta < 0 is better)."""

    candidate_id: str
    baseline_id: str
    n_paths: int
    candidate_mean: float
    baseline_mean: float
    mean_paired_delta: float
    paired_se: float
    independent_se: float
    ci_low: float
    ci_high: float
    relative_delta_pct: float
    relative_ci_half_width_pct: float
    candidate_p95: float
    candidate_cvar95: float
    statistically_beats_baseline: bool


def evaluate_paired_crn(
    candidate_path_costs: Sequence[float],
    baseline_path_costs: Sequence[float],
    *,
    candidate_id: str = "candidate",
    baseline_id: str = "baseline",
    alpha: float = 0.05,
) -> PairedComparisonResult:
    """Computes paired CRN cost difference CIs, tail P95, and CVaR_0.95 across matched paths."""
    n = len(candidate_path_costs)
    if n < 2 or n != len(baseline_path_costs):
        raise ValueError("candidate_path_costs and baseline_path_costs must share length >= 2.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")

    cand = np.asarray(candidate_path_costs, dtype=np.float64)
    base = np.asarray(baseline_path_costs, dtype=np.float64)
    deltas = cand - base

    cand_mean = float(np.mean(cand))
    base_mean = float(np.mean(base))
    mean_delta = float(np.mean(deltas))

    sd_delta = float(np.std(deltas, ddof=1))
    paired_se = sd_delta / math.sqrt(n)
    var_cand = float(np.var(cand, ddof=1))
    var_base = float(np.var(base, ddof=1))
    indep_se = math.sqrt((var_cand + var_base) / n)

    if paired_se == 0.0:
        ci_low = mean_delta
        ci_high = mean_delta
    else:
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        ci_low = mean_delta - t_crit * paired_se
        ci_high = mean_delta + t_crit * paired_se

    denom = max(abs(base_mean), 1e-12)
    rel_delta_pct = 100.0 * mean_delta / denom
    rel_ci_half_width_pct = 100.0 * (0.5 * (ci_high - ci_low)) / denom

    p95 = float(np.quantile(cand, 0.95))
    tail_count = max(1, math.ceil(0.05 * n))
    sorted_desc = np.sort(cand)[::-1]
    cvar95 = float(np.mean(sorted_desc[:tail_count]))

    return PairedComparisonResult(
        candidate_id=candidate_id,
        baseline_id=baseline_id,
        n_paths=n,
        candidate_mean=cand_mean,
        baseline_mean=base_mean,
        mean_paired_delta=mean_delta,
        paired_se=paired_se,
        independent_se=indep_se,
        ci_low=ci_low,
        ci_high=ci_high,
        relative_delta_pct=rel_delta_pct,
        relative_ci_half_width_pct=rel_ci_half_width_pct,
        candidate_p95=p95,
        candidate_cvar95=cvar95,
        statistically_beats_baseline=bool(ci_high < 0.0),
    )


_COMPLEXITY_RANK: dict[PolicyClass, int] = {
    PolicyClass.PFA: 1,
    PolicyClass.CFA: 2,
    PolicyClass.VFA: 3,
    PolicyClass.DLA: 4,
    PolicyClass.HYBRID: 5,
}


@dataclass(frozen=True, slots=True)
class ComplexityHierarchyVerdict:
    """Decision record evaluating whether a more complex policy justifies added complexity over a tuned baseline."""

    promoted: bool
    simpler_policy_id: str
    richer_policy_id: str
    complexity_rank_simpler: int
    complexity_rank_richer: int
    required_relative_gain: float
    achieved_upper_bound_gain: float
    rationale: str


def verify_complexity_earns_place(
    paired_vs_tuned_simpler: PairedComparisonResult,
    simpler_class: PolicyClass,
    richer_class: PolicyClass,
    *,
    min_relative_gain: float = 0.005,
    simpler_num_params: int = 1,
    richer_num_params: int = 1,
) -> ComplexityHierarchyVerdict:
    """
    Requires a richer policy class (or higher-parameter policy in the same class)
    to beat a *tuned* simpler baseline with upper-CI relative savings >= `min_relative_gain`.
    """
    rank_s = _COMPLEXITY_RANK[simpler_class]
    rank_r = _COMPLEXITY_RANK[richer_class]
    denom = max(abs(paired_vs_tuned_simpler.baseline_mean), 1e-12)
    achieved_lb_savings = -paired_vs_tuned_simpler.ci_high / denom

    if (rank_r, richer_num_params) <= (rank_s, simpler_num_params):
        promoted = bool(paired_vs_tuned_simpler.statistically_beats_baseline)
        rationale = (
            f"Candidate '{paired_vs_tuned_simpler.candidate_id}' is not more complex than "
            f"'{paired_vs_tuned_simpler.baseline_id}'; promote iff CI upper bound < 0."
        )
    elif achieved_lb_savings >= min_relative_gain:
        promoted = True
        rationale = (
            f"Promoted: conservative CI savings {100.0 * achieved_lb_savings:.2f}% "
            f">= required {100.0 * min_relative_gain:.2f}% over tuned {simpler_class.name}."
        )
    else:
        promoted = False
        rationale = (
            f"Rejected: conservative CI savings {100.0 * achieved_lb_savings:.2f}% "
            f"< required {100.0 * min_relative_gain:.2f}% over tuned {simpler_class.name}; "
            f"keep simpler policy."
        )

    return ComplexityHierarchyVerdict(
        promoted=promoted,
        simpler_policy_id=paired_vs_tuned_simpler.baseline_id,
        richer_policy_id=paired_vs_tuned_simpler.candidate_id,
        complexity_rank_simpler=rank_s,
        complexity_rank_richer=rank_r,
        required_relative_gain=min_relative_gain,
        achieved_upper_bound_gain=achieved_lb_savings,
        rationale=rationale,
    )


@dataclass(frozen=True, slots=True)
class HindsightGapReport:
    """Perfect-information EVPI ruler comparing policy cost against a hindsight lower bound."""

    baseline_cost: float
    candidate_cost: float
    hindsight_cost: float
    evpi_remaining: float
    reachable_gap: float
    share_of_reachable_gap_closed: float


def compute_hindsight_gap_closed(
    baseline_cost: float,
    candidate_cost: float,
    hindsight_cost: float,
) -> HindsightGapReport:
    """Computes EVPI remaining and the share of the reachable baseline-to-hindsight gap closed."""
    evpi_remaining = float(candidate_cost - hindsight_cost)
    reachable_gap = float(baseline_cost - hindsight_cost)
    share = (
        float((baseline_cost - candidate_cost) / reachable_gap) if reachable_gap > 1e-12 else 0.0
    )
    return HindsightGapReport(
        baseline_cost=float(baseline_cost),
        candidate_cost=float(candidate_cost),
        hindsight_cost=float(hindsight_cost),
        evpi_remaining=evpi_remaining,
        reachable_gap=reachable_gap,
        share_of_reachable_gap_closed=share,
    )


@dataclass(frozen=True, slots=True)
class StressWorldRegretReport:
    """Out-of-model robustness regret matrix across perturbed world assumptions."""

    worlds: tuple[str, ...]
    policies: tuple[str, ...]
    relative_regret_pct: dict[str, dict[str, float]]
    winner_by_world: dict[str, str]
    has_ranking_flip: bool
    minimax_regret_policy: str
    max_regret_by_policy_pct: dict[str, float]


def evaluate_out_of_model_stress_matrix(
    world_policy_costs: Mapping[str, Mapping[str, float]],
    *,
    world_oracle_costs: Mapping[str, float] | None = None,
) -> StressWorldRegretReport:
    """Computes relative regret above each world's best benchmark and detects ranking flips."""
    if not world_policy_costs:
        raise ValueError("world_policy_costs must be non-empty.")

    worlds = tuple(world_policy_costs.keys())
    first_world_policies = tuple(world_policy_costs[worlds[0]].keys())
    if not first_world_policies:
        raise ValueError("Each world must contain at least one policy cost.")
    policy_set = set(first_world_policies)
    for w in worlds:
        if set(world_policy_costs[w].keys()) != policy_set:
            raise ValueError(f"World '{w}' has mismatched policy keys.")

    rel_regret: dict[str, dict[str, float]] = {}
    winner_by_world: dict[str, str] = {}
    for w in worlds:
        costs = world_policy_costs[w]
        winner = min(first_world_policies, key=lambda p: costs[p])
        winner_by_world[w] = winner
        oracle = (
            float(world_oracle_costs[w])
            if world_oracle_costs and w in world_oracle_costs
            else float(costs[winner])
        )
        denom = max(abs(oracle), 1e-12)
        rel_regret[w] = {
            p: 100.0 * (float(costs[p]) - oracle) / denom for p in first_world_policies
        }

    max_regret_by_policy = {p: max(rel_regret[w][p] for w in worlds) for p in first_world_policies}
    minimax_policy = min(first_world_policies, key=lambda p: max_regret_by_policy[p])
    has_flip = len(set(winner_by_world.values())) > 1

    return StressWorldRegretReport(
        worlds=worlds,
        policies=first_world_policies,
        relative_regret_pct=rel_regret,
        winner_by_world=winner_by_world,
        has_ranking_flip=has_flip,
        minimax_regret_policy=minimax_policy,
        max_regret_by_policy_pct=max_regret_by_policy,
    )


# ---------------------------------------------------------------------------
# 4. Single-Shot Held-Out Referee & Lineage Audit Vault
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExperimentLineageRecord:
    """Immutable audit entry tracking data digest, code/param digest, proposer, and split."""

    run_index: int
    candidate_id: str
    policy_class: str
    proposer_type: Literal["human", "ai_agent"]
    code_or_param_digest: str
    scenario_set_digest: str
    split: Literal["train", "held_out"]
    mean_cost: float
    mean_paired_delta: float
    ci_low: float
    ci_high: float
    sealed_from_search: bool


class HeldOutVaultReferee:
    """
    Enforces single-shot held-out discipline: unlimited training evaluations,
    at most one sealed held-out evaluation per candidate, and an immutable lineage log.
    """

    def __init__(
        self,
        train_scenario_digest: str,
        held_out_scenario_digest: str,
        *,
        parity_diagnosis: TwoStageParityDiagnosis | None = None,
        require_parity_passed: bool = False,
    ) -> None:
        if train_scenario_digest == held_out_scenario_digest:
            raise ValueError("train_scenario_digest and held_out_scenario_digest must be distinct.")
        if require_parity_passed and (
            parity_diagnosis is None
            or parity_diagnosis.verdict is not ParityVerdict.PARITY_PASSED_FIT_TO_RANK
        ):
            raise ValueError(
                "Parity-first gate failed: TwoStageSimulatorParityAuditor must pass before "
                "scoring candidates on the held-out vault."
            )
        self.train_scenario_digest = train_scenario_digest
        self.held_out_scenario_digest = held_out_scenario_digest
        self.parity_diagnosis = parity_diagnosis
        self._evaluated_held_out_candidates: set[str] = set()
        self._lineage_log: list[ExperimentLineageRecord] = []

    @staticmethod
    def digest_payload(payload: str) -> str:
        """Computes a deterministic SHA-256 hex digest for policy source/parameters."""
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @property
    def lineage_log(self) -> tuple[ExperimentLineageRecord, ...]:
        """Returns an immutable snapshot of all logged evaluations."""
        return tuple(self._lineage_log)

    def record_train_evaluation(
        self,
        *,
        candidate_id: str,
        policy_class: PolicyClass,
        proposer_type: Literal["human", "ai_agent"],
        code_or_param_digest: str,
        paired_result: PairedComparisonResult,
    ) -> ExperimentLineageRecord:
        """Records a training-split evaluation (repeatable during search/tuning)."""
        rec = ExperimentLineageRecord(
            run_index=len(self._lineage_log) + 1,
            candidate_id=candidate_id,
            policy_class=policy_class.name,
            proposer_type=proposer_type,
            code_or_param_digest=code_or_param_digest,
            scenario_set_digest=self.train_scenario_digest,
            split="train",
            mean_cost=paired_result.candidate_mean,
            mean_paired_delta=paired_result.mean_paired_delta,
            ci_low=paired_result.ci_low,
            ci_high=paired_result.ci_high,
            sealed_from_search=False,
        )
        self._lineage_log.append(rec)
        return rec

    def score_held_out_once(
        self,
        *,
        candidate_id: str,
        policy_class: PolicyClass,
        proposer_type: Literal["human", "ai_agent"],
        code_or_param_digest: str,
        candidate_path_costs: Sequence[float],
        baseline_path_costs: Sequence[float],
        baseline_id: str = "baseline",
        alpha: float = 0.05,
    ) -> tuple[PairedComparisonResult, ExperimentLineageRecord]:
        """Scores a frozen candidate EXACTLY ONCE on the sealed held-out bank."""
        if candidate_id in self._evaluated_held_out_candidates:
            raise HeldOutLeakageError(
                f"Candidate '{candidate_id}' was already scored on the sealed held-out vault. "
                "Held-out feedback cannot be re-queried during search."
            )
        paired = evaluate_paired_crn(
            candidate_path_costs,
            baseline_path_costs,
            candidate_id=candidate_id,
            baseline_id=baseline_id,
            alpha=alpha,
        )
        rec = ExperimentLineageRecord(
            run_index=len(self._lineage_log) + 1,
            candidate_id=candidate_id,
            policy_class=policy_class.name,
            proposer_type=proposer_type,
            code_or_param_digest=code_or_param_digest,
            scenario_set_digest=self.held_out_scenario_digest,
            split="held_out",
            mean_cost=paired.candidate_mean,
            mean_paired_delta=paired.mean_paired_delta,
            ci_low=paired.ci_low,
            ci_high=paired.ci_high,
            sealed_from_search=True,
        )
        self._evaluated_held_out_candidates.add(candidate_id)
        self._lineage_log.append(rec)
        return paired, rec


__all__ = [
    "ComplexityHierarchyVerdict",
    "DeterministicReplayParityReport",
    "ExperimentLineageRecord",
    "FrameAuditReport",
    "FramingFailureCode",
    "FramingVariableBox",
    "HeldOutLeakageError",
    "HeldOutVaultReferee",
    "HindsightGapReport",
    "MethodNeutralFrameValidator",
    "PairedComparisonResult",
    "ParityVerdict",
    "StochasticPolicyParityReport",
    "StressWorldRegretReport",
    "TwoStageParityDiagnosis",
    "TwoStageSimulatorParityAuditor",
    "VariableBoxEntry",
    "compute_hindsight_gap_closed",
    "evaluate_out_of_model_stress_matrix",
    "evaluate_paired_crn",
    "verify_complexity_earns_place",
]
