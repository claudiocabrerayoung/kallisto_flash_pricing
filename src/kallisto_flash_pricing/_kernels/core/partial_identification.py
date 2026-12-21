"""
Partial Identification Bounds and Statistical Decision Theory Under Ambiguity.

Pure core mathematical module (no infrastructure, domain, or I/O dependencies).

Grounded in:
- Manski, C. F. (2003). *Partial Identification of Probability Distributions*. Springer. Ch. 1, 2, 4, 7, 8, 9.
- Molinari, F. (2020). Microeconometrics with partial identification. *Handbook of Econometrics*, Vol. 7A.
- Manski, C. F. (2023). Identification and statistical decision theory (August 2023 draft).
- Manski, C. F. (2026). Coping with inductive risk when theories are underdetermined (Revised April 2026).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class IdentificationInterval:
    """Identified interval [lower, upper] for a scalar parameter."""

    lower: float
    upper: float
    is_empty: bool = False

    @property
    def width(self) -> float:
        """Interval width; zero if point-identified or empty."""
        return 0.0 if self.is_empty else max(0.0, self.upper - self.lower)


@dataclass(frozen=True)
class AmbiguityDecisionResult:
    """Result from binary Maximin or Minimax Regret decision solver under ambiguity."""

    criterion: str
    choice_prob_b: float
    max_regret: float
    min_welfare: float


class ManskiIdentificationBounds:
    """
    Sharp identification intervals for missing data, instrumental variables (MI/MIV),
    monotone treatment response (MTR), monotone treatment selection (MTS), and joint
    MTS-MTR assumptions (Manski, 2003, Ch. 1-2, 4, 7-9; Molinari, 2020, Sec. 2).
    """

    @staticmethod
    def worst_case_expectation(
        observed_conditional_mean: float,
        p_observed: float,
        y_min: float,
        y_max: float,
    ) -> IdentificationInterval:
        """
        No-assumption worst-case bounds H{E[g(y)]} (Manski, 2003, Prop. 1.1 Eq. 1.9):
            [E(y|z=1)P(z=1) + y_min * P(z=0),  E(y|z=1)P(z=1) + y_max * P(z=0)]
        """
        if not 0.0 <= p_observed <= 1.0:
            raise ValueError("p_observed must lie in [0, 1].")
        if y_min > y_max:
            raise ValueError("y_min cannot exceed y_max.")
        p_missing = 1.0 - p_observed
        base = observed_conditional_mean * p_observed
        return IdentificationInterval(
            lower=base + y_min * p_missing,
            upper=base + y_max * p_missing,
        )

    @classmethod
    def ate_worst_case_bounds(
        cls,
        e_y_given_t1: float,
        p_z_t1: float,
        e_y_given_t0: float,
        p_z_t0: float,
        y_min: float,
        y_max: float,
    ) -> IdentificationInterval:
        """
        Sharp worst-case bounds on Average Treatment Effect E[y(t1)] - E[y(t0)]
        under selection without assumptions (Manski, 2003, Sec. 7.1, Eq. 7.10; Molinari Eq. 2.11).
        """
        b1 = cls.worst_case_expectation(e_y_given_t1, p_z_t1, y_min, y_max)
        b0 = cls.worst_case_expectation(e_y_given_t0, p_z_t0, y_min, y_max)
        return IdentificationInterval(lower=b1.lower - b0.upper, upper=b1.upper - b0.lower)

    @staticmethod
    def mi_intersection_bounds(
        subpopulation_intervals: Sequence[IdentificationInterval],
    ) -> IdentificationInterval:
        """
        Mean-Independence (MI) instrumental variable intersection bounds
        (Manski, 2003, Prop. 2.4 Eq. 2.19; Prop. 7.5 Eq. 7.22):
            [max_v L_v, min_v U_v].
        Returns empty interval if lower > upper (MI hypothesis falsified).
        """
        if not subpopulation_intervals:
            raise ValueError("At least one subpopulation interval required.")
        lb = max(iv.lower for iv in subpopulation_intervals)
        ub = min(iv.upper for iv in subpopulation_intervals)
        if lb > ub + 1e-12:
            return IdentificationInterval(lower=lb, upper=ub, is_empty=True)
        return IdentificationInterval(lower=lb, upper=max(lb, ub), is_empty=False)

    @staticmethod
    def miv_monotone_bounds(
        ordered_p_v: ArrayLike,
        ordered_lower_v: ArrayLike,
        ordered_upper_v: ArrayLike,
    ) -> IdentificationInterval:
        """
        Monotone Instrumental Variable (MIV) bounds (Manski, 2003, Prop. 2.6 Eq. 2.24; Prop. 9.1 Eq. 9.6):
            [sum_v P(v) * max_{v' <= v} L(v'), sum_v P(v) * min_{v' >= v} U(v')].
        Inputs must be ordered from smallest to largest instrument value v.
        """
        p = np.asarray(ordered_p_v, dtype=np.float64)
        lows = np.asarray(ordered_lower_v, dtype=np.float64)
        highs = np.asarray(ordered_upper_v, dtype=np.float64)
        if p.shape != lows.shape or p.shape != highs.shape or len(p) == 0:
            raise ValueError("MIV arrays must have matching non-empty shape.")
        if np.any(p < 0.0) or not math.isclose(float(np.sum(p)), 1.0, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError("ordered_p_v must be a valid probability distribution summing to 1.")
        mono_low = np.maximum.accumulate(lows)
        mono_high = np.minimum.accumulate(highs[::-1])[::-1]
        return IdentificationInterval(
            lower=float(np.sum(p * mono_low)),
            upper=float(np.sum(p * mono_high)),
        )

    @staticmethod
    def mtr_treatment_bounds(
        t_eval: float,
        z_observed: ArrayLike,
        y_observed: ArrayLike,
        y_min: float,
        y_max: float,
    ) -> IdentificationInterval:
        """
        Monotone Treatment Response (MTR) bounds on E[y(t)] for weakly increasing y_j(.)
        (Manski, 2003, Prop. 8.1 & Cor. 8.1.1 Eq. 8.7):
            y_0 P(t < z) + E[y|t >= z] P(t >= z) <= E[y(t)] <= y_1 P(t > z) + E[y|t <= z] P(t <= z).
        """
        z = np.asarray(z_observed, dtype=np.float64)
        y = np.asarray(y_observed, dtype=np.float64)
        if z.shape != y.shape or len(z) == 0:
            raise ValueError("z_observed and y_observed must match and be non-empty.")
        low_vec = np.where(t_eval >= z, y, y_min)
        high_vec = np.where(t_eval <= z, y, y_max)
        return IdentificationInterval(lower=float(np.mean(low_vec)), upper=float(np.mean(high_vec)))

    @staticmethod
    def mts_mtr_joint_bounds(
        ordered_treatments: ArrayLike,
        ordered_probs: ArrayLike,
        ordered_conditional_means: ArrayLike,
        target_index: int,
    ) -> IdentificationInterval:
        """
        Joint Monotone Treatment Selection & Monotone Treatment Response (MTS-MTR) sharp bounds
        on E[y(t)] — informative even without outcome bounds (Manski, 2003, Cor. 9.2.1 Eq. 9.17).
        """
        t_vals = np.asarray(ordered_treatments, dtype=np.float64)
        p = np.asarray(ordered_probs, dtype=np.float64)
        means = np.asarray(ordered_conditional_means, dtype=np.float64)
        if not (0 <= target_index < len(t_vals)):
            raise ValueError("target_index out of bounds.")
        if np.any(p < 0.0) or not math.isclose(float(np.sum(p)), 1.0, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError("ordered_probs must sum to 1.")
        p_ge_t = float(np.sum(p[target_index:]))
        p_le_t = float(np.sum(p[: target_index + 1]))
        lb = float(np.sum(means[:target_index] * p[:target_index]) + means[target_index] * p_ge_t)
        ub = float(
            np.sum(means[target_index + 1 :] * p[target_index + 1 :]) + means[target_index] * p_le_t
        )
        is_empty = lb > ub + 1e-12
        return IdentificationInterval(lower=lb, upper=ub, is_empty=is_empty)


class MolinariSetInference:
    """
    Set estimation & uniform confidence intervals for partially identified parameters
    (Molinari, 2020, Sec. 4.2-4.3, Eqs. 4.5, 4.10-4.14; Stoye, 2009; Imbens & Manski, 2004).
    """

    @staticmethod
    def level_set_estimate(
        grid_thetas: ArrayLike,
        criterion_q_n: ArrayLike,
        tau_n: float = 0.0,
    ) -> tuple[float, float]:
        """
        Manski-Tamer / Chernozhukov-Hong-Tamer criterion level-set estimator (Molinari, 2020, Eq. 4.5):
            H_hat = {theta : q_n(theta) <= inf q_n + tau_n}.
        """
        thetas = np.asarray(grid_thetas, dtype=np.float64)
        q = np.asarray(criterion_q_n, dtype=np.float64)
        if thetas.shape != q.shape or len(thetas) == 0:
            raise ValueError("grid_thetas and criterion_q_n must have matching non-empty shape.")
        cutoff = float(np.min(q)) + tau_n
        in_set = thetas[q <= cutoff]
        return float(np.min(in_set)), float(np.max(in_set))

    @staticmethod
    def imbens_manski_critical_value(
        interval_width: float,
        sigma_lower: float,
        sigma_upper: float,
        n_obs: int,
        alpha: float = 0.05,
        pretest_kappa_n: float | None = None,
    ) -> float:
        """
        Solve the Imbens-Manski (2004) / Stoye (2009) critical value c_alpha satisfying:
            Phi(c_alpha + sqrt(n) * Delta_hat / max(sigma_L, sigma_U)) - Phi(-c_alpha) = 1 - alpha
        for pointwise-in-theta uniform coverage (Molinari, 2020, Eqs. 4.12 & 4.14).
        Optional Stoye pretest switches conservatively when bound width is indistinguishable from 0.
        """
        if sigma_lower <= 0.0 or sigma_upper <= 0.0 or n_obs <= 0:
            raise ValueError("Standard errors and sample size must be strictly positive.")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1).")
        max_sigma = max(sigma_lower, sigma_upper)
        delta_scaled = math.sqrt(float(n_obs)) * max(0.0, interval_width) / max_sigma
        if pretest_kappa_n is not None and delta_scaled <= pretest_kappa_n:
            delta_scaled = 0.0

        def _norm_cdf(x: float) -> float:
            return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

        target = 1.0 - alpha
        lo, hi = 0.0, 6.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            cov = _norm_cdf(mid + delta_scaled) - _norm_cdf(-mid)
            if cov < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


class AmbiguityDecisionSolver:
    """
    Maximin and Minimax Regret (MMR) fractional diversification rules under partial
    identification and inductive risk (Manski, 2023, Sec. 5 Eqs. 23-27; Manski, 2026, Sec. 5.2.2).
    """

    @staticmethod
    def solve_binary_maximin(
        interval_a: IdentificationInterval,
        interval_b: IdentificationInterval,
    ) -> AmbiguityDecisionResult:
        """
        Singleton Maximin rule under rectangular ambiguity [L_A, U_A] x [L_B, U_B]:
        choose B with prob 1 if L_B > L_A, 0 if L_A > L_B, else 0.5 (Manski, 2023, Eq. 23).
        """
        if interval_b.lower > interval_a.lower:
            delta = 1.0
        elif interval_a.lower > interval_b.lower:
            delta = 0.0
        else:
            delta = 0.5
        min_w = (1.0 - delta) * interval_a.lower + delta * interval_b.lower
        m_a = max(0.0, interval_a.upper - interval_b.lower)
        m_b = max(0.0, interval_b.upper - interval_a.lower)
        reg = max(delta * m_a, (1.0 - delta) * m_b)
        return AmbiguityDecisionResult(
            criterion="maximin",
            choice_prob_b=delta,
            max_regret=reg,
            min_welfare=min_w,
        )

    @staticmethod
    def solve_binary_minimax_regret(
        interval_a: IdentificationInterval,
        interval_b: IdentificationInterval,
        allow_fractional: bool = True,
    ) -> AmbiguityDecisionResult:
        """
        Binary Minimax Regret (MMR) solver (Manski, 2023, Eqs. 24-26; Manski, 2026, p. 38):
            M_a = max(0, U_A - L_B),  M_b = max(0, U_B - L_A).
        If both actions can be optimal (M_a > 0 and M_b > 0):
            fractional diversification delta*_MR = M_b / (M_a + M_b),
            minimum max regret = M_a * M_b / (M_a + M_b).
        """
        m_a = max(0.0, interval_a.upper - interval_b.lower)
        m_b = max(0.0, interval_b.upper - interval_a.lower)
        if m_a == 0.0 and m_b == 0.0:
            delta = 0.5
            max_reg = 0.0
        elif m_a == 0.0:
            delta = 1.0
            max_reg = 0.0
        elif m_b == 0.0:
            delta = 0.0
            max_reg = 0.0
        elif allow_fractional:
            delta = m_b / (m_a + m_b)
            max_reg = (m_a * m_b) / (m_a + m_b)
        else:
            delta = 1.0 if m_a < m_b else 0.0
            max_reg = min(m_a, m_b)
        min_w = (1.0 - delta) * interval_a.lower + delta * interval_b.lower
        return AmbiguityDecisionResult(
            criterion="minimax_regret_fractional"
            if allow_fractional
            else "minimax_regret_singleton",
            choice_prob_b=delta,
            max_regret=max_reg,
            min_welfare=min_w,
        )
