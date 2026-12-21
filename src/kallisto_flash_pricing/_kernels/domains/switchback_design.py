"""Minimax optimal switchback experimental design and randomization inference.

Reference:
- Bojinov, I., Simchi-Levi, D., & Zhao, J. (2023). Design and analysis of switchback
  experiments. Management Science, 69(7), 3759-3777. DOI: 10.1287/mnsc.2022.4583
  (rev. arXiv:2009.00148v4, 2025).
  Implements Theorem 1 (fair-coin q_k = 1/2), Theorem 2 (minimax optimal randomization
  points), Eq. (4) Horvitz-Thompson estimator, Corollary 1 conservative variance bound,
  and Algorithm 1 Fisher sharp-null randomization test.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SwitchbackDesignSpec:
    """Regular switchback experimental design (T*, q = 1/2) and worst-case risk factor."""

    horizon_T: int
    carryover_m: int
    randomization_points: tuple[int, ...]  # 1-based period indices t_0=1 < t_1 < ... < t_K <= T
    fair_coin_prob: float
    worst_case_risk_normalized: float  # Risk factor divided by B^2 (Bojinov Eqs. 7 & 14)


@dataclass(frozen=True)
class SwitchbackInferenceResult:
    """Design-based causal estimate, conservative variance bound, CI, and optional Fisher p-value."""

    tau_hat: float
    lag_p: int
    conservative_var_upper_bound: float
    conservative_se: float
    ci_95: tuple[float, float]
    fisher_exact_p_value: float | None = None


class MinimaxSwitchbackDesigner:
    """Minimax optimal switchback design and randomization inference (Bojinov et al., 2023)."""

    @staticmethod
    def normalized_design_risk(T: int, m: int, points: Sequence[int]) -> float:
        """Evaluates Eq. (7) / Eq. (14) normalized worst-case risk R / B^2 for sorted t_0=1 < t_1 < ... < t_K."""
        if m >= T:
            raise ValueError("Horizon T must strictly exceed carryover order m.")
        pts = list(points)
        if (
            not pts
            or pts[0] != 1
            or any(pts[k] >= pts[k + 1] for k in range(len(pts) - 1))
            or pts[-1] > T
        ):
            raise ValueError("points must be strictly increasing in 1..T with t_0 == 1.")
        K = len(pts) - 1
        aug = [*pts, T + 1]
        sum_sq = sum(float(aug[k + 1] - aug[k]) ** 2 for k in range(K + 1))
        overlap_penalty = sum(max(0.0, float(m - (pts[k + 1] - pts[k]))) ** 2 for k in range(K))
        num = (
            4.0 * sum_sq
            + 8.0 * m * float(pts[-1] - pts[0])
            + 4.0 * (m**2) * K
            - 4.0 * (m**2)
            + 4.0 * overlap_penalty
        )
        return num / float((T - m) ** 2)

    @classmethod
    def optimal_design(cls, horizon_T: int, carryover_m: int) -> SwitchbackDesignSpec:
        """Computes Theorem 2 minimax optimal randomization points (closed form for m=0 or T=nm, n>=4; DP otherwise)."""
        if carryover_m < 0 or horizon_T <= carryover_m:
            raise ValueError("Require carryover_m >= 0 and horizon_T > carryover_m.")
        if carryover_m == 0:
            pts = tuple(range(1, horizon_T + 1))
        elif horizon_T % carryover_m == 0 and (horizon_T // carryover_m) >= 4:
            n = horizon_T // carryover_m
            pts = (1, *(k * carryover_m + 1 for k in range(2, n - 1)))
        else:
            pts = cls._solve_general_subset_dp(horizon_T, carryover_m)
        return SwitchbackDesignSpec(
            horizon_T=horizon_T,
            carryover_m=carryover_m,
            randomization_points=pts,
            fair_coin_prob=0.5,
            worst_case_risk_normalized=cls.normalized_design_risk(horizon_T, carryover_m, pts),
        )

    @staticmethod
    def _solve_general_subset_dp(T: int, m: int) -> tuple[int, ...]:
        """Exact DP for irregular T not divisible by m using Eq. (7) additive transition over (last_t, K)."""
        best_score = float("inf")
        best_path: tuple[int, ...] = (1,)
        dp: dict[int, tuple[float, tuple[int, ...]]] = {1: (0.0, (1,))}
        for _ in range(1, T):
            next_dp = dict(dp)
            for t_prev, (cost_prev, path_prev) in dp.items():
                for t_curr in range(t_prev + 1, T + 1):
                    gap = t_curr - t_prev
                    inc = 4.0 * float(gap**2) + 8.0 * m * float(gap) + 4.0 * (m**2)
                    if m > gap:
                        inc += 4.0 * float((m - gap) ** 2)
                    cand_cost = cost_prev + inc
                    if t_curr not in next_dp or cand_cost < next_dp[t_curr][0]:
                        next_dp[t_curr] = (cand_cost, (*path_prev, t_curr))
            dp = next_dp

        for t_last, (partial_num, path) in dp.items():
            total_num = partial_num + 4.0 * float((T + 1 - t_last) ** 2) - 4.0 * (m**2)
            if total_num < best_score:
                best_score = total_num
                best_path = path
        return best_path

    @staticmethod
    def sample_assignment_path(
        design: SwitchbackDesignSpec, rng: np.random.Generator | None = None
    ) -> tuple[int, ...]:
        """Samples a fair-coin (q_k = 0.5) assignment path W_{1:T} under Eq. (3)."""
        gen = rng if rng is not None else np.random.default_rng()
        pts = design.randomization_points
        T = design.horizon_T
        w = [0] * T
        for k, start_t in enumerate(pts):
            end_t = (pts[k + 1] - 1) if (k + 1 < len(pts)) else T
            val = int(gen.integers(0, 2))
            for t in range(start_t - 1, end_t):
                w[t] = val
        return tuple(w)

    @classmethod
    def window_exposure_prob(cls, design: SwitchbackDesignSpec, t_1based: int, lag_p: int) -> float:
        """Exact Pr(W_{t-p:t} = 1_{p+1}) = Pr(W_{t-p:t} = 0_{p+1}) = 2^{-c_t} where c_t = # epochs covering [t-p, t]."""
        lo = t_1based - lag_p
        hi = t_1based
        pts = design.randomization_points
        T = design.horizon_T
        c_t = 0
        for k, start_t in enumerate(pts):
            end_t = (pts[k + 1] - 1) if (k + 1 < len(pts)) else T
            if end_t >= lo and start_t <= hi:
                c_t += 1
        return 0.5**c_t

    @classmethod
    def horvitz_thompson_estimate(
        cls,
        design: SwitchbackDesignSpec,
        assignments: Sequence[int],
        outcomes: Sequence[float],
        lag_p: int | None = None,
    ) -> float:
        """Bojinov et al. Eq. (4) unbiased Horvitz-Thompson estimator \\hat{\\tau}_p."""
        p = design.carryover_m if lag_p is None else lag_p
        T = design.horizon_T
        if len(assignments) != T or len(outcomes) != T:
            raise ValueError("assignments and outcomes must have length horizon_T.")
        total = 0.0
        for t in range(p + 1, T + 1):
            window = assignments[t - p - 1 : t]
            prob = cls.window_exposure_prob(design, t, p)
            if all(v == 1 for v in window):
                total += float(outcomes[t - 1]) / prob
            elif all(v == 0 for v in window):
                total -= float(outcomes[t - 1]) / prob
        return total / float(T - p)

    @classmethod
    def infer(
        cls,
        design: SwitchbackDesignSpec,
        assignments: Sequence[int],
        outcomes: Sequence[float],
        lag_p: int | None = None,
        fisher_samples: int = 0,
        seed: int = 42,
    ) -> SwitchbackInferenceResult:
        """Computes HT point estimate, Corollary 1 conservative variance upper bound, 95% CI, and optional Fisher p."""
        p = design.carryover_m if lag_p is None else lag_p
        m = design.carryover_m
        T = design.horizon_T
        tau_hat = cls.horvitz_thompson_estimate(design, assignments, outcomes, lag_p=p)

        # Corollary 1 applies when m > 0, T = n*m, n >= 4; fallback uses block-variance bound
        if m > 0 and p == m and T % m == 0 and (T // m) >= 4:
            n = T // m
            y_bar_obs = [sum(outcomes[(k + 1) * m : (k + 2) * m]) for k in range(n - 1)]
            var_sum = 8.0 * (y_bar_obs[0] ** 2) + 8.0 * (y_bar_obs[n - 2] ** 2)
            for k in range(1, n - 2):
                if assignments[k * m] == assignments[(k + 1) * m]:
                    var_sum += 32.0 * (y_bar_obs[k] ** 2)
            sigma_u2 = var_sum / float((T - m) ** 2)
        else:
            sigma_u2 = 0.0
            for t in range(p + 1, T + 1):
                prob = cls.window_exposure_prob(design, t, p)
                sigma_u2 += (float(outcomes[t - 1]) ** 2) / (prob * float((T - p) ** 2))

        se = math.sqrt(max(0.0, sigma_u2))
        z = 1.959963984540054
        fisher_p: float | None = None
        if fisher_samples > 0:
            rng = np.random.default_rng(seed)
            exceed = 0
            abs_obs = abs(tau_hat)
            for _ in range(fisher_samples):
                w_sim = cls.sample_assignment_path(design, rng=rng)
                tau_sim = cls.horvitz_thompson_estimate(design, w_sim, outcomes, lag_p=p)
                if abs(tau_sim) > abs_obs - 1e-12:
                    exceed += 1
            fisher_p = exceed / float(fisher_samples)

        return SwitchbackInferenceResult(
            tau_hat=tau_hat,
            lag_p=p,
            conservative_var_upper_bound=sigma_u2,
            conservative_se=se,
            ci_95=(tau_hat - z * se, tau_hat + z * se),
            fisher_exact_p_value=fisher_p,
        )
