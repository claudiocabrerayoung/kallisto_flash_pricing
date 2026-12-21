"""
Sampling Design and Analysis Solvers.

Extracted natively from:
Lohr, Sharon L. (2022). "Sampling: Design and Analysis", 3rd Edition.
Chapman & Hall / CRC Texts in Statistical Science.

Covers mathematically rigorous survey sampling algorithms and estimators:
- Simple Random Sampling (SRS) and Finite Population Correction (fpc) (Chapter 2)
- Stratified Sampling with Proportional, Neyman, and Optimal Allocations (Chapter 3)
- Cluster Sampling (One-Stage and Two-Stage) with ICC and Design Effect (Chapter 5)
- Unequal Probability Sampling, Horvitz-Thompson (HT), Sen-Yates-Grundy (SYG),
  and Hansen-Hurwitz (PPS) Estimation (Chapter 6)
- Survey Weight Adjustments: Weighting Class Nonresponse, Poststratification, and Raking (Chapter 8)
- Finite Population Bootstrap and Replicate Variance Estimation (Chapter 9)
- Enterprise integration for Monte Carlo rollouts of Exogenous Information W_{t+1}
  and empirical database auditing.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

# ---------------------------------------------------------------------------
# Numerical & Statistical Utilities (Self-Contained High-Precision Math)
# ---------------------------------------------------------------------------


def _normal_ppf(p: float) -> float:
    """
    High-precision Inverse Normal CDF (Quantile) function.
    Beasley-Springer-Moro and Acklam rational approximation (error < 1.15e-9).
    """
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"Probability p must be in (0, 1), got {p}")
    q = p - 0.5
    if abs(q) <= 0.42:
        r = q * q
        return (
            q
            * (((-25.44106049637 * r + 41.39119773534) * r - 18.61500062529) * r + 2.506628277459)
            / (
                (((3.13082909833 * r - 21.06224101826) * r + 23.08336743743) * r - 8.47351093090)
                * r
                + 1.0
            )
        )
    r = p if q < 0.0 else 1.0 - p
    r = math.log(-math.log(r))
    x = 0.33747548227 + r * (
        0.9761648890
        + r
        * (
            0.16079797149
            + r
            * (
                0.02764388103
                + r
                * (
                    0.003840572937
                    + r
                    * (
                        0.0003951804142
                        + r * (0.00003217678817 + r * (0.0000002888167364 * r + 0.0000018503438271))
                    )
                )
            )
        )
    )
    return -x if q < 0.0 else x


def _student_t_ppf(p: float, df: int) -> float:
    """
    Inverse Student-t CDF (Quantile) using Cornish-Fisher 4th-order asymptotic expansion.
    Exact for large df and accurate to 3-4 decimal places for df >= 2.
    """
    z = _normal_ppf(p)
    if df <= 0:
        return z
    df_f = float(df)
    term1 = (z**3 + z) / (4.0 * df_f)
    term2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * (df_f**2))
    term3 = (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / (384.0 * (df_f**3))
    return z + term1 + term2 + term3


# ---------------------------------------------------------------------------
# Enums and Structured Metadata
# ---------------------------------------------------------------------------


class SamplingDesign(str, Enum):
    """Survey sampling designs formalized by Sharon L. Lohr (2022)."""

    SRS_WITHOUT_REPLACEMENT = "srs_without_replacement"
    SRS_WITH_REPLACEMENT = "srs_with_replacement"
    STRATIFIED = "stratified"
    ONE_STAGE_CLUSTER = "one_stage_cluster"
    TWO_STAGE_CLUSTER = "two_stage_cluster"
    HORVITZ_THOMPSON = "horvitz_thompson"
    HANSEN_HURWITZ_PPS = "hansen_hurwitz_pps"


class AllocationMethod(str, Enum):
    """Stratified sample allocation methods (Lohr Chapter 3.4)."""

    PROPORTIONAL = "proportional"  # n_h = n * (N_h / N) (Section 3.4.1)
    NEYMAN = "neyman"  # n_h = n * (N_h * S_h) / sum(N_l * S_l) (Eq 3.15, c_h equal)
    OPTIMAL_COST = (
        "optimal_cost"  # n_h = n * (N_h * S_h / sqrt(c_h)) / sum(N_l * S_l / sqrt(c_l)) (Eq 3.15)
    )


class VarianceEstimator(str, Enum):
    """Variance estimation algorithms for survey totals and means."""

    SEN_YATES_GRUNDY = "sen_yates_grundy"  # Lohr Eq 6.23
    HORVITZ_THOMPSON = "horvitz_thompson"  # Lohr Eq 6.22
    WITH_REPLACEMENT = "with_replacement"  # Durbin Eq 6.24 / 6.30
    RATIO = "ratio"  # Lohr Eq 5.17 / 5.32
    STRATIFIED_EXACT = "stratified_exact"  # Lohr Eq 3.5 / 3.6


@dataclass(frozen=True, slots=True)
class SurveyEstimateResult:
    """
    Standardized result for survey estimation containing point estimate,
    sampling variance, standard error, coefficient of variation,
    confidence intervals, degrees of freedom, and design effect.
    """

    estimate: float
    variance: float
    standard_error: float
    cv: float
    ci_lower: float
    ci_upper: float
    alpha: float
    degrees_of_freedom: int | None = None
    design_effect: float | None = None
    fpc: float | None = None
    sample_size: int = 0
    population_size: float | None = None
    weights: list[float] | None = None


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """
    Standardized result for bootstrap inference in finite populations and complex designs.
    Sharon L. Lohr (2022), Section 9.3.3 and 9.3.4.

    Attributes:
        point_estimate: Point estimate evaluated on the original sample.
        bootstrap_mean: Mean of the replicate bootstrap estimates.
        bootstrap_variance: Variance across bootstrap replicates.
        bootstrap_standard_error: Square root of bootstrap variance.
        ci_percentile: Empirical percentile confidence interval (alpha/2, 1 - alpha/2).
        ci_normal: Normal-theory confidence interval using bootstrap SE.
        alpha: Significance level (default 0.05 for 95% CI).
        num_replicates: Number of bootstrap resamples R.
        bias_estimate: Estimated bootstrap bias (bootstrap_mean - point_estimate).
        naive_estimate: Unweighted sample statistic (if evaluating de-biasing).
        selection_bias: Estimated selection bias (naive_estimate - point_estimate).
        replicate_estimates: Full list of replicate estimates (optional).
    """

    point_estimate: float
    bootstrap_mean: float
    bootstrap_variance: float
    bootstrap_standard_error: float
    ci_percentile: tuple[float, float]
    ci_normal: tuple[float, float]
    alpha: float
    num_replicates: int
    bias_estimate: float
    naive_estimate: float | None = None
    selection_bias: float | None = None
    replicate_estimates: list[float] | None = None


@dataclass(frozen=True, slots=True)
class Stratum:
    """
    Metadata for a single stratum h (Lohr Chapter 3.2).
    stratum_id: Unique identifier of stratum h.
    Nh: Population size of stratum h.
    Sh: Prior or estimated standard deviation of stratum h.
    cost: Observation unit cost c_h in stratum h.
    data: Sample observations in stratum h.
    """

    stratum_id: Any
    Nh: int
    Sh: float = 1.0
    cost: float = 1.0
    data: Sequence[float] | None = None

    def __post_init__(self) -> None:
        if self.Nh <= 0:
            raise ValueError(f"Stratum Nh must be > 0, got {self.Nh}")
        if self.Sh < 0.0:
            raise ValueError(f"Stratum Sh must be >= 0, got {self.Sh}")
        if self.cost <= 0.0:
            raise ValueError(f"Stratum cost must be > 0, got {self.cost}")


@dataclass(frozen=True, slots=True)
class ClusterPSU:
    """
    Metadata for a Primary Sampling Unit (PSU) i (Lohr Chapter 5.1).
    psu_id: Identifier of the primary sampling unit.
    Mi: Total population elements (SSUs) in PSU i.
    mi: Sampled elements in PSU i (equals Mi in one-stage cluster sampling).
    elements: Sampled observations within PSU i.
    pi_i: First-stage inclusion probability pi_i.
    psi_i: Selection draw probability psi_i (for with-replacement PPS).
    """

    psu_id: Any
    Mi: int
    elements: Sequence[float]
    mi: int | None = None
    pi_i: float | None = None
    psi_i: float | None = None

    def __post_init__(self) -> None:
        if self.Mi <= 0:
            raise ValueError(f"Cluster Mi must be > 0, got {self.Mi}")
        obs_count = len(self.elements)
        m = self.mi if self.mi is not None else obs_count
        if m > self.Mi:
            raise ValueError(f"Sampled SSUs m_i ({m}) cannot exceed cluster size M_i ({self.Mi})")


# ---------------------------------------------------------------------------
# 1. Finite Population Correction (FPC) & Simple Random Sampling
#    (Lohr Chapter 2, Equations 2.11 - 2.23)
# ---------------------------------------------------------------------------


class FinitePopulationCorrection:
    """
    Computes Finite Population Correction (fpc) factors according to Lohr Eq 2.12:
        fpc = 1 - n / N
    When n = N (census), fpc = 0 (zero sampling variability).
    When sampling with replacement or N -> infty, fpc = 1.
    """

    @staticmethod
    def compute(n: int, N: int | None) -> float:
        if N is None:
            return 1.0
        if N <= 0:
            raise ValueError(f"Population size N must be > 0, got {N}")
        if n <= 0:
            raise ValueError(f"Sample size n must be > 0, got {n}")
        if n > N:
            raise ValueError(f"Sample size n ({n}) cannot exceed population size N ({N})")
        return 1.0 - (float(n) / float(N))


class SimpleRandomSampler:
    """
    Implements Simple Random Sampling (SRS) estimators and sample size solvers.
    Reference: Sharon L. Lohr (2022), Chapter 2.
    """

    @staticmethod
    def estimate_mean(
        y: Sequence[float],
        N: int | None = None,
        with_replacement: bool = False,
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        r"""
        Unbiased estimation of population mean y_bar_U under SRS.
        Lohr Section 2.3, Eq 2.11 - 2.15:
            y_bar = (1 / n) * sum_{i in S} y_i
            s^2 = [1 / (n - 1)] * sum_{i in S} (y_i - y_bar)^2
            V_hat(y_bar) = (1 - n / N) * (s^2 / n)   [without replacement]
            SE(y_bar) = sqrt(V_hat(y_bar))
        """
        n = len(y)
        if n < 2:
            raise ValueError("At least 2 observations are required to estimate sample variance.")
        y_list = [float(val) for val in y]
        y_bar = sum(y_list) / float(n)
        s2 = sum((val - y_bar) ** 2 for val in y_list) / float(n - 1)

        fpc = 1.0 if with_replacement or N is None else FinitePopulationCorrection.compute(n, N)
        var_ybar = fpc * (s2 / float(n))
        se_ybar = math.sqrt(max(var_ybar, 0.0))
        cv = (se_ybar / abs(y_bar)) if abs(y_bar) > 1e-12 else float("inf")

        df = n - 1
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = y_bar - t_crit * se_ybar
        ci_upper = y_bar + t_crit * se_ybar

        weights = [float(N) / float(n) if N is not None else 1.0] * n

        return SurveyEstimateResult(
            estimate=y_bar,
            variance=var_ybar,
            standard_error=se_ybar,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=1.0,
            fpc=fpc,
            sample_size=n,
            population_size=float(N) if N is not None else None,
            weights=weights,
        )

    @staticmethod
    def estimate_total(
        y: Sequence[float],
        N: int,
        with_replacement: bool = False,
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        r"""
        Unbiased estimation of population total t = N * y_bar_U.
        Lohr Section 2.3, Eq 2.18 - 2.20:
            t_hat = N * y_bar
            V_hat(t_hat) = N^2 * (1 - n / N) * (s^2 / n)
        """
        res_mean = SimpleRandomSampler.estimate_mean(
            y, N=N, with_replacement=with_replacement, alpha=alpha
        )
        t_hat = float(N) * res_mean.estimate
        var_that = (float(N) ** 2) * res_mean.variance
        se_that = math.sqrt(max(var_that, 0.0))
        cv = (se_that / abs(t_hat)) if abs(t_hat) > 1e-12 else float("inf")

        df = res_mean.degrees_of_freedom or (len(y) - 1)
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = t_hat - t_crit * se_that
        ci_upper = t_hat + t_crit * se_that

        return SurveyEstimateResult(
            estimate=t_hat,
            variance=var_that,
            standard_error=se_that,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=1.0,
            fpc=res_mean.fpc,
            sample_size=res_mean.sample_size,
            population_size=float(N),
            weights=res_mean.weights,
        )

    @staticmethod
    def estimate_proportion(
        y_binary: Sequence[int],
        N: int | None = None,
        with_replacement: bool = False,
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        r"""
        Unbiased estimation of population proportion p.
        Lohr Section 2.3, Eq 2.21 - 2.22:
            p_hat = y_bar
            V_hat(p_hat) = (1 - n / N) * [p_hat * (1 - p_hat) / (n - 1)]
        """
        n = len(y_binary)
        if n < 2:
            raise ValueError("At least 2 observations required.")
        for v in y_binary:
            if v not in (0, 1):
                raise ValueError(f"Proportion observation must be 0 or 1, got {v}")

        p_hat = sum(y_binary) / float(n)
        fpc = 1.0 if with_replacement or N is None else FinitePopulationCorrection.compute(n, N)
        var_p = fpc * (p_hat * (1.0 - p_hat) / float(n - 1))
        se_p = math.sqrt(max(var_p, 0.0))
        cv = (se_p / p_hat) if p_hat > 1e-12 else float("inf")

        df = n - 1
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = max(0.0, p_hat - t_crit * se_p)
        ci_upper = min(1.0, p_hat + t_crit * se_p)

        weights = [float(N) / float(n) if N is not None else 1.0] * n

        return SurveyEstimateResult(
            estimate=p_hat,
            variance=var_p,
            standard_error=se_p,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=1.0,
            fpc=fpc,
            sample_size=n,
            population_size=float(N) if N is not None else None,
            weights=weights,
        )

    @staticmethod
    def sample_size_for_mean(
        margin_of_error: float,
        S: float,
        N: int | None = None,
        alpha: float = 0.05,
    ) -> int:
        r"""
        Determining sample size n for estimating population mean with margin of error e.
        Lohr Section 2.7:
            n_0 = (z_{alpha/2} * S / e)^2
            n = n_0 / (1 + n_0 / N)  [with finite population correction]
        """
        if margin_of_error <= 0.0:
            raise ValueError(f"Margin of error e must be > 0, got {margin_of_error}")
        if S <= 0.0:
            raise ValueError(f"Standard deviation S must be > 0, got {S}")
        z = _normal_ppf(1.0 - alpha / 2.0)
        n0 = (z * S / margin_of_error) ** 2
        if N is None:
            return max(2, math.ceil(n0))
        n_exact = n0 / (1.0 + (n0 / float(N)))
        return max(2, min(N, math.ceil(n_exact)))


# ---------------------------------------------------------------------------
# 2. Stratified Sampling & Optimal Allocations
#    (Lohr Chapter 3, Equations 3.1 - 3.15)
# ---------------------------------------------------------------------------


class StratifiedSampler:
    """
    Implements Stratified Random Sampling point and variance estimators,
    along with Proportional, Neyman, and Optimal Cost allocations.
    Reference: Sharon L. Lohr (2022), Chapter 3.
    """

    @staticmethod
    def allocate(
        strata: Sequence[Stratum],
        total_n: int,
        method: AllocationMethod = AllocationMethod.PROPORTIONAL,
        min_nh: int = 2,
    ) -> dict[Any, int]:
        r"""
        Allocates total sample size n across H strata (Lohr Section 3.4).

        1. Proportional Allocation:
           n_h = n * (N_h / N)
        2. Neyman Allocation (equal unit costs):
           n_h = n * (N_h * S_h) / sum(N_l * S_l)
        3. Optimal Cost Allocation:
           n_h = n * (N_h * S_h / sqrt(c_h)) / sum(N_l * S_l / sqrt(c_l))

        Guarantees:
        - min_nh <= n_h <= N_h for every stratum.
        - sum(n_h) == total_n via Largest Remainder (Hare-Niemeyer) rounding.
        """
        H = len(strata)
        if H == 0:
            raise ValueError("Must provide at least one stratum.")
        total_N = sum(s.Nh for s in strata)
        if total_n > total_N:
            raise ValueError(f"Total sample size {total_n} exceeds population size {total_N}")
        if total_n < min_nh * H:
            raise ValueError(
                f"Total sample size {total_n} must be >= {min_nh * H} to meet min_nh={min_nh}"
            )

        weights: list[float] = []
        for s in strata:
            if method == AllocationMethod.PROPORTIONAL:
                w = float(s.Nh) / float(total_N)
            elif method == AllocationMethod.NEYMAN:
                w = float(s.Nh) * max(float(s.Sh), 1e-8)
            elif method == AllocationMethod.OPTIMAL_COST:
                w = (float(s.Nh) * max(float(s.Sh), 1e-8)) / math.sqrt(float(s.cost))
            else:
                raise ValueError(f"Unknown allocation method: {method}")
            weights.append(w)

        sum_w = sum(weights)
        norm_weights = [w / sum_w for w in weights] if sum_w > 0 else [1.0 / H] * H

        # Exact raw sample shares: n_h = n * w_h (Lohr Section 3.4.1 & 3.4.2)
        raw_shares = [w * float(total_n) for w in norm_weights]
        allocations = [max(min_nh, min(strata[i].Nh, math.floor(raw_shares[i]))) for i in range(H)]

        current_total = sum(allocations)
        diff = total_n - current_total

        if diff > 0:
            # Distribute positive remainder according to largest fractional parts
            fractional_parts = [
                (raw_shares[i] - math.floor(raw_shares[i]), i)
                for i in range(H)
                if allocations[i] < strata[i].Nh
            ]
            fractional_parts.sort(key=lambda x: x[0], reverse=True)
            for _, idx in fractional_parts:
                if diff <= 0:
                    break
                allocations[idx] += 1
                diff -= 1
        elif diff < 0:
            # Need to decrement strata with largest allocations above min_nh
            reducible = [
                (allocations[i] - raw_shares[i], i) for i in range(H) if allocations[i] > min_nh
            ]
            reducible.sort(key=lambda x: x[0], reverse=True)
            for _, idx in reducible:
                if diff >= 0:
                    break
                allocations[idx] -= 1
                diff += 1

        return {strata[i].stratum_id: allocations[i] for i in range(H)}

    @staticmethod
    def estimate_mean(
        strata_samples: Mapping[Any, Sequence[float]],
        population_sizes: Mapping[Any, int],
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        r"""
        Unbiased estimation of population mean y_bar_U under Stratified Random Sampling.
        Lohr Section 3.2, Eq 3.2 - 3.6:
            y_bar_str = sum_{h=1}^H (N_h / N) * y_bar_h
            V_hat(y_bar_str) = sum_{h=1}^H (1 - n_h / N_h) * (N_h / N)^2 * (s_h^2 / n_h)
            df = n - H (degrees of freedom for Student-t confidence intervals)
        """
        H = len(population_sizes)
        total_N = sum(population_sizes.values())
        total_n = sum(len(samples) for samples in strata_samples.values())

        y_bar_str = 0.0
        var_str = 0.0
        all_y: list[float] = []
        weights_dict: dict[Any, float] = {}

        for sid, samples in strata_samples.items():
            nh = len(samples)
            Nh = population_sizes[sid]
            if nh < 2:
                raise ValueError(
                    f"Stratum {sid} has sample size {nh} < 2; cannot estimate stratum variance."
                )
            if nh > Nh:
                raise ValueError(f"Stratum {sid} sample size {nh} exceeds population size {Nh}.")

            vals = [float(v) for v in samples]
            y_bar_h = sum(vals) / float(nh)
            s2_h = sum((v - y_bar_h) ** 2 for v in vals) / float(nh - 1)
            weight_h = float(Nh) / float(total_N)
            weights_dict[sid] = float(Nh) / float(nh)

            y_bar_str += weight_h * y_bar_h
            fpc_h = FinitePopulationCorrection.compute(nh, Nh)
            var_str += fpc_h * (weight_h**2) * (s2_h / float(nh))
            all_y.extend(vals)

        se_str = math.sqrt(max(var_str, 0.0))
        cv = (se_str / abs(y_bar_str)) if abs(y_bar_str) > 1e-12 else float("inf")

        df = max(1, total_n - H)
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = y_bar_str - t_crit * se_str
        ci_upper = y_bar_str + t_crit * se_str

        # Design effect computation against unstratified SRS (Lohr Eq 7.9)
        mean_all = sum(all_y) / float(total_n)
        s2_srs = sum((v - mean_all) ** 2 for v in all_y) / float(total_n - 1)
        fpc_srs = FinitePopulationCorrection.compute(total_n, total_N)
        var_srs = fpc_srs * (s2_srs / float(total_n))
        deff = (var_str / var_srs) if var_srs > 1e-12 else 1.0

        sample_weights = [
            weights_dict[sid] for sid, samples in strata_samples.items() for _ in samples
        ]

        return SurveyEstimateResult(
            estimate=y_bar_str,
            variance=var_str,
            standard_error=se_str,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=deff,
            fpc=FinitePopulationCorrection.compute(total_n, total_N),
            sample_size=total_n,
            population_size=float(total_N),
            weights=sample_weights,
        )

    @staticmethod
    def estimate_total(
        strata_samples: Mapping[Any, Sequence[float]],
        population_sizes: Mapping[Any, int],
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        r"""
        Unbiased estimation of population total t_str under Stratified Random Sampling.
        Lohr Section 3.2, Eq 3.1 & 3.5:
            t_hat_str = sum_{h=1}^H N_h * y_bar_h
            V_hat(t_hat_str) = sum_{h=1}^H (1 - n_h / N_h) * N_h^2 * (s_h^2 / n_h)
        """
        total_N = sum(population_sizes.values())
        res_mean = StratifiedSampler.estimate_mean(strata_samples, population_sizes, alpha=alpha)

        t_hat = float(total_N) * res_mean.estimate
        var_t = (float(total_N) ** 2) * res_mean.variance
        se_t = math.sqrt(max(var_t, 0.0))
        cv = (se_t / abs(t_hat)) if abs(t_hat) > 1e-12 else float("inf")

        df = res_mean.degrees_of_freedom or 1
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = t_hat - t_crit * se_t
        ci_upper = t_hat + t_crit * se_t

        return SurveyEstimateResult(
            estimate=t_hat,
            variance=var_t,
            standard_error=se_t,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=res_mean.design_effect,
            fpc=res_mean.fpc,
            sample_size=res_mean.sample_size,
            population_size=float(total_N),
            weights=res_mean.weights,
        )

    @staticmethod
    def estimate_proportion(
        strata_binary_samples: dict[Any, Sequence[int]],
        population_sizes: dict[Any, int],
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        r"""
        Unbiased estimation of population proportion p_str (Lohr Section 3.2, Eq 3.7 - 3.8):
            p_hat_str = sum_{h=1}^H (N_h / N) * p_hat_h
            V_hat(p_hat_str) = sum_{h=1}^H (1 - n_h / N_h) * (N_h / N)^2 * [p_hat_h * (1 - p_hat_h) / (n_h - 1)]
        """
        H = len(population_sizes)
        total_N = sum(population_sizes.values())
        total_n = sum(len(samples) for samples in strata_binary_samples.values())

        p_hat_str = 0.0
        var_p_str = 0.0

        for sid, samples in strata_binary_samples.items():
            nh = len(samples)
            Nh = population_sizes[sid]
            if nh < 2:
                raise ValueError(f"Stratum {sid} sample size {nh} < 2.")
            for v in samples:
                if v not in (0, 1):
                    raise ValueError(f"Proportion observation must be 0 or 1, got {v}")
            ph = sum(samples) / float(nh)
            weight_h = float(Nh) / float(total_N)
            p_hat_str += weight_h * ph

            fpc_h = FinitePopulationCorrection.compute(nh, Nh)
            var_p_str += fpc_h * (weight_h**2) * (ph * (1.0 - ph) / float(nh - 1))

        se_p = math.sqrt(max(var_p_str, 0.0))
        cv = (se_p / p_hat_str) if p_hat_str > 1e-12 else float("inf")

        df = max(1, total_n - H)
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = max(0.0, p_hat_str - t_crit * se_p)
        ci_upper = min(1.0, p_hat_str + t_crit * se_p)

        return SurveyEstimateResult(
            estimate=p_hat_str,
            variance=var_p_str,
            standard_error=se_p,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=None,
            fpc=FinitePopulationCorrection.compute(total_n, total_N),
            sample_size=total_n,
            population_size=float(total_N),
        )

    @staticmethod
    def sample_size_for_precision(
        strata: Sequence[Stratum],
        target_variance: float,
        method: AllocationMethod = AllocationMethod.OPTIMAL_COST,
    ) -> int:
        r"""
        Determining total sample size n to achieve specified variance V(y_bar_str).
        Lohr Section 3.4.5:
        For optimal allocation:
            n = [ (sum N_h S_h sqrt(c_h)) * (sum N_h S_h / sqrt(c_h)) ] / [ N^2 * V + sum N_h S_h^2 ]
        """
        if target_variance <= 0.0:
            raise ValueError(f"Target variance must be > 0, got {target_variance}")
        total_N = sum(s.Nh for s in strata)

        if method == AllocationMethod.OPTIMAL_COST:
            sum_num1 = sum(float(s.Nh) * float(s.Sh) * math.sqrt(float(s.cost)) for s in strata)
            sum_num2 = sum((float(s.Nh) * float(s.Sh)) / math.sqrt(float(s.cost)) for s in strata)
            numerator = sum_num1 * sum_num2
        elif method == AllocationMethod.NEYMAN:
            sum_ns = sum(float(s.Nh) * float(s.Sh) for s in strata)
            numerator = sum_ns**2
        else:  # Proportional
            numerator = float(total_N) * sum(float(s.Nh) * (float(s.Sh) ** 2) for s in strata)

        denom = (float(total_N) ** 2) * target_variance + sum(
            float(s.Nh) * (float(s.Sh) ** 2) for s in strata
        )
        n = numerator / denom
        return max(2 * len(strata), math.ceil(n))


# ---------------------------------------------------------------------------
# 3. Cluster Sampling (One-Stage and Two-Stage)
#    (Lohr Chapter 5, Equations 5.1 - 5.33 & Chapter 7.4 Eq 7.10)
# ---------------------------------------------------------------------------


class ClusterSampler:
    """
    Implements One-Stage and Two-Stage Cluster Sampling solvers,
    Intraclass Correlation (ICC), and Design Effect (deff).
    Reference: Sharon L. Lohr (2022), Chapters 5 and 7.
    """

    @staticmethod
    def compute_icc(clusters: Sequence[Sequence[float]]) -> float:
        r"""
        Computes the Intraclass Correlation Coefficient (ICC / rho) across clusters.
        Lohr Section 5.2.2 & Eq 7.10:
            MSB = Between-cluster mean square
            MSW = Within-cluster mean square
            M_bar = Average cluster size
            ICC = (MSB - MSW) / [MSB + (M_bar - 1) * MSW]
        """
        k = len(clusters)
        if k < 2:
            raise ValueError("Must provide at least 2 clusters to compute ICC.")

        sizes = [len(c) for c in clusters]
        total_obs = sum(sizes)
        if any(s < 1 for s in sizes):
            raise ValueError("Each cluster must contain at least 1 observation.")

        all_vals = [float(x) for c in clusters for x in c]
        grand_mean = sum(all_vals) / float(total_obs)

        ssb = sum(float(len(c)) * ((sum(c) / float(len(c)) - grand_mean) ** 2) for c in clusters)
        ssw = sum(sum((float(x) - sum(c) / float(len(c))) ** 2 for x in c) for c in clusters)

        df_b = k - 1
        df_w = total_obs - k

        msb = ssb / float(df_b)
        msw = (ssw / float(df_w)) if df_w > 0 else 0.0

        m_bar = (float(total_obs) - sum(s**2 for s in sizes) / float(total_obs)) / float(k - 1)
        denom = msb + (m_bar - 1.0) * msw
        if denom <= 1e-12:
            return 0.0

        icc = (msb - msw) / denom
        lower_bound = -1.0 / max(m_bar - 1.0, 1.0)
        return max(lower_bound, min(1.0, icc))

    @staticmethod
    def compute_design_effect(clusters: Sequence[Sequence[float]]) -> float:
        r"""
        Computes Design Effect (deff) for cluster sampling (Lohr Eq 7.10):
            deff = 1 + (M_bar - 1) * rho
        """
        sizes = [len(c) for c in clusters]
        m_bar = sum(sizes) / float(len(clusters))
        icc = ClusterSampler.compute_icc(clusters)
        return 1.0 + (m_bar - 1.0) * icc

    @staticmethod
    def estimate_one_stage_mean(
        clusters: Sequence[ClusterPSU],
        N_psu: int,
        alpha: float = 0.05,
        method: str = "ratio",
    ) -> SurveyEstimateResult:
        r"""
        Estimation of population mean under One-Stage Cluster Sampling.
        Lohr Section 5.2.3, Eq 5.16 - 5.18 (Ratio estimator for unequal cluster sizes):
            y_hat_r = sum_{i in S} t_i / sum_{i in S} M_i = sum_{i in S} (M_i * y_bar_i) / sum_{i in S} M_i
            s_r^2 = [1 / (n - 1)] * sum_{i in S} M_i^2 * (y_bar_i - y_hat_r)^2
            V_hat(y_hat_r) = (1 - n / N_psu) * [s_r^2 / (n * M_bar^2)]
            df = n - 1 (degrees of freedom is number of PSUs minus 1!)
        """
        n = len(clusters)
        if n < 2:
            raise ValueError("At least 2 clusters required.")
        if n > N_psu:
            raise ValueError(f"Sampled clusters n ({n}) exceeds N_psu ({N_psu}).")

        psu_totals: list[float] = []
        psu_sizes: list[int] = []
        psu_means: list[float] = []

        for c in clusters:
            vals = [float(x) for x in c.elements]
            if len(vals) != c.Mi:
                raise ValueError(
                    f"In one-stage cluster sampling, elements ({len(vals)}) must equal Mi ({c.Mi})."
                )
            ti = sum(vals)
            psu_totals.append(ti)
            psu_sizes.append(c.Mi)
            psu_means.append(ti / float(c.Mi))

        sum_ti = sum(psu_totals)
        sum_mi = sum(psu_sizes)
        m_bar = float(sum_mi) / float(n)
        y_hat_r = sum_ti / float(sum_mi)

        s_r2 = sum((psu_sizes[i] ** 2) * ((psu_means[i] - y_hat_r) ** 2) for i in range(n)) / float(
            n - 1
        )
        fpc = FinitePopulationCorrection.compute(n, N_psu)
        var_yr = fpc * (s_r2 / (float(n) * (m_bar**2)))
        se_yr = math.sqrt(max(var_yr, 0.0))
        cv = (se_yr / abs(y_hat_r)) if abs(y_hat_r) > 1e-12 else float("inf")

        df = n - 1
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = y_hat_r - t_crit * se_yr
        ci_upper = y_hat_r + t_crit * se_yr

        cluster_lists = [c.elements for c in clusters]
        deff = ClusterSampler.compute_design_effect(cluster_lists)

        # Sampling weight w_ij = N / n (Eq 5.20)
        weight_val = float(N_psu) / float(n)
        weights = [weight_val] * sum_mi

        return SurveyEstimateResult(
            estimate=y_hat_r,
            variance=var_yr,
            standard_error=se_yr,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=deff,
            fpc=fpc,
            sample_size=sum_mi,
            population_size=float(N_psu) * m_bar,
            weights=weights,
        )

    @staticmethod
    def estimate_one_stage_total(
        clusters: Sequence[ClusterPSU],
        N_psu: int,
        M0: int | None = None,
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        r"""
        Unbiased estimation of population total under One-Stage Cluster Sampling.
        Lohr Section 5.2.3, Eq 5.14 - 5.15:
            t_hat_unb = (N / n) * sum_{i in S} t_i
            s_t^2 = [1 / (n - 1)] * sum_{i in S} (t_i - t_bar_S)^2
            V_hat(t_hat_unb) = N^2 * (1 - n / N) * (s_t^2 / n)
        """
        n = len(clusters)
        if n < 2:
            raise ValueError("At least 2 clusters required.")
        psu_totals = [sum(float(x) for x in c.elements) for c in clusters]
        t_bar_s = sum(psu_totals) / float(n)
        s_t2 = sum((ti - t_bar_s) ** 2 for ti in psu_totals) / float(n - 1)

        t_hat = (float(N_psu) / float(n)) * sum(psu_totals)
        fpc = FinitePopulationCorrection.compute(n, N_psu)
        var_t = (float(N_psu) ** 2) * fpc * (s_t2 / float(n))
        se_t = math.sqrt(max(var_t, 0.0))
        cv = (se_t / abs(t_hat)) if abs(t_hat) > 1e-12 else float("inf")

        df = n - 1
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = t_hat - t_crit * se_t
        ci_upper = t_hat + t_crit * se_t

        return SurveyEstimateResult(
            estimate=t_hat,
            variance=var_t,
            standard_error=se_t,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=None,
            fpc=fpc,
            sample_size=sum(len(c.elements) for c in clusters),
            population_size=float(M0) if M0 is not None else None,
        )

    @staticmethod
    def estimate_two_stage_mean(
        clusters: Sequence[ClusterPSU],
        N_psu: int,
        alpha: float = 0.05,
        with_replacement: bool = False,
    ) -> SurveyEstimateResult:
        r"""
        Ratio estimation of population mean under Two-Stage Cluster Sampling.
        Lohr Section 5.3, Eq 5.30 - 5.33:
            t_hat_i = M_i * y_bar_i
            y_hat_r = sum_{i in S} t_hat_i / sum_{i in S} M_i
            s_r^2 = [1 / (n - 1)] * sum_{i in S} M_i^2 * (y_bar_i - y_hat_r)^2
            Without replacement variance (Eq 5.32):
                V_hat(y_hat_r) = (1 / M_bar^2) * [ (1 - n/N) * (s_r^2 / n) + (1 / n*N) * sum (1 - m_i/M_i)*M_i^2*(s_i^2 / m_i) ]
            With replacement variance (Eq 5.33):
                V_hat_WR(y_hat_r) = s_r^2 / (n * M_bar^2)
        """
        n = len(clusters)
        if n < 2:
            raise ValueError("At least 2 PSUs required.")

        estimated_t_i: list[float] = []
        psu_means: list[float] = []
        psu_sizes: list[int] = []
        within_variances: list[float] = []
        sample_m_i: list[int] = []

        for c in clusters:
            vals = [float(x) for x in c.elements]
            mi = len(vals)
            if mi < 1:
                raise ValueError(f"PSU {c.psu_id} has 0 sampled elements.")
            y_bar_i = sum(vals) / float(mi)
            t_hat_i = float(c.Mi) * y_bar_i
            s2_i = (sum((v - y_bar_i) ** 2 for v in vals) / float(mi - 1)) if mi > 1 else 0.0

            estimated_t_i.append(t_hat_i)
            psu_means.append(y_bar_i)
            psu_sizes.append(c.Mi)
            within_variances.append(s2_i)
            sample_m_i.append(mi)

        sum_that = sum(estimated_t_i)
        sum_Mi = sum(psu_sizes)
        m_bar = float(sum_Mi) / float(n)
        y_hat_r = sum_that / float(sum_Mi)

        s_r2 = sum((psu_sizes[i] ** 2) * ((psu_means[i] - y_hat_r) ** 2) for i in range(n)) / float(
            n - 1
        )

        if with_replacement:
            var_yr = s_r2 / (float(n) * (m_bar**2))
        else:
            fpc1 = FinitePopulationCorrection.compute(n, N_psu)
            term1 = fpc1 * (s_r2 / float(n))
            second_sum = 0.0
            for i in range(n):
                mi = sample_m_i[i]
                Mi = psu_sizes[i]
                fpc2 = 1.0 - float(mi) / float(Mi)
                second_sum += fpc2 * (float(Mi) ** 2) * (within_variances[i] / float(mi))
            term2 = second_sum / (float(n) * float(N_psu))
            var_yr = (1.0 / (m_bar**2)) * (term1 + term2)

        se_yr = math.sqrt(max(var_yr, 0.0))
        cv = (se_yr / abs(y_hat_r)) if abs(y_hat_r) > 1e-12 else float("inf")

        df = n - 1
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = y_hat_r - t_crit * se_yr
        ci_upper = y_hat_r + t_crit * se_yr

        # Survey weights w_ij = (N / n) * (M_i / m_i) (Lohr Eq 5.22)
        weights: list[float] = []
        for i, c in enumerate(clusters):
            w_ij = (float(N_psu) / float(n)) * (float(c.Mi) / float(sample_m_i[i]))
            weights.extend([w_ij] * sample_m_i[i])

        return SurveyEstimateResult(
            estimate=y_hat_r,
            variance=var_yr,
            standard_error=se_yr,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=None,
            fpc=FinitePopulationCorrection.compute(n, N_psu) if not with_replacement else 1.0,
            sample_size=sum(sample_m_i),
            population_size=float(N_psu) * m_bar,
            weights=weights,
        )

    @staticmethod
    def estimate_two_stage_total(
        clusters: Sequence[ClusterPSU],
        N_psu: int,
        alpha: float = 0.05,
        with_replacement: bool = False,
    ) -> SurveyEstimateResult:
        r"""
        Unbiased estimation of population total under Two-Stage Cluster Sampling.
        Lohr Section 5.3, Eq 5.21 & 5.27:
            t_hat_unb = (N / n) * sum_{i in S} t_hat_i
            V_hat(t_hat_unb) = N^2 * (1 - n/N) * (s_t^2 / n) + (N / n) * sum (1 - m_i/M_i)*M_i^2*(s_i^2 / m_i)
        """
        n = len(clusters)
        if n < 2:
            raise ValueError("At least 2 PSUs required.")

        estimated_t_i: list[float] = []
        within_variances: list[float] = []
        sample_m_i: list[int] = []
        psu_sizes: list[int] = []

        for c in clusters:
            vals = [float(x) for x in c.elements]
            mi = len(vals)
            y_bar_i = sum(vals) / float(mi)
            t_hat_i = float(c.Mi) * y_bar_i
            s2_i = (sum((v - y_bar_i) ** 2 for v in vals) / float(mi - 1)) if mi > 1 else 0.0

            estimated_t_i.append(t_hat_i)
            within_variances.append(s2_i)
            sample_m_i.append(mi)
            psu_sizes.append(c.Mi)

        t_hat_unb = (float(N_psu) / float(n)) * sum(estimated_t_i)
        mean_that = sum(estimated_t_i) / float(n)
        s_t2 = sum((ti - mean_that) ** 2 for ti in estimated_t_i) / float(n - 1)

        if with_replacement:
            var_t = (float(N_psu) ** 2) * (s_t2 / float(n))
        else:
            fpc1 = FinitePopulationCorrection.compute(n, N_psu)
            term1 = (float(N_psu) ** 2) * fpc1 * (s_t2 / float(n))
            second_sum = 0.0
            for i in range(n):
                mi = sample_m_i[i]
                Mi = psu_sizes[i]
                fpc2 = 1.0 - float(mi) / float(Mi)
                second_sum += fpc2 * (float(Mi) ** 2) * (within_variances[i] / float(mi))
            term2 = (float(N_psu) / float(n)) * second_sum
            var_t = term1 + term2

        se_t = math.sqrt(max(var_t, 0.0))
        cv = (se_t / abs(t_hat_unb)) if abs(t_hat_unb) > 1e-12 else float("inf")

        df = n - 1
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = t_hat_unb - t_crit * se_t
        ci_upper = t_hat_unb + t_crit * se_t

        return SurveyEstimateResult(
            estimate=t_hat_unb,
            variance=var_t,
            standard_error=se_t,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=None,
            fpc=FinitePopulationCorrection.compute(n, N_psu) if not with_replacement else 1.0,
            sample_size=sum(sample_m_i),
            population_size=None,
        )


# ---------------------------------------------------------------------------
# 4. Horvitz-Thompson & Unequal Probability Sampling
#    (Lohr Chapter 6, Equations 6.5 - 6.34)
# ---------------------------------------------------------------------------


class HorvitzThompsonEstimator:
    """
    Implements Horvitz-Thompson (HT), Sen-Yates-Grundy (SYG), Durbin with-replacement,
    Hajek ratio estimation, and Hansen-Hurwitz PPS solvers.
    Reference: Sharon L. Lohr (2022), Chapter 6.
    """

    @staticmethod
    def estimate_total(
        y: Sequence[float],
        inclusion_probs: Sequence[float],
        joint_inclusion_probs: Sequence[Sequence[float]] | None = None,
        variance_method: VarianceEstimator = VarianceEstimator.SEN_YATES_GRUNDY,
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        r"""
        Horvitz-Thompson Estimator of population total t (Lohr Section 6.4.1, Eq 6.19):
            t_hat_HT = sum_{i in S} (y_i / pi_i) = sum_{i in S} (w_i * y_i)

        Variance Formulas:
        1. Sen-Yates-Grundy (SYG) Estimator (Eq 6.23):
           V_hat_SYG = (1 / 2) * sum_{i in S} sum_{k != i} [(pi_i * pi_k - pi_{ik}) / pi_{ik}] * (y_i / pi_i - y_k / pi_k)^2
        2. Horvitz-Thompson (HT) Estimator (Eq 6.22):
           V_hat_HT = sum_{i in S} (1 - pi_i) * (y_i / pi_i)^2 + sum_{i in S} sum_{k != i} [(pi_{ik} - pi_i * pi_k) / pi_{ik}] * (y_i / pi_i) * (y_k / pi_k)
        3. With-Replacement / Durbin Estimator (Eq 6.24 / 6.30):
           V_hat_WR = [n / (n - 1)] * sum_{i in S} (y_i / pi_i - t_hat_HT / n)^2
        """
        n = len(y)
        if n != len(inclusion_probs):
            raise ValueError(
                f"Length of y ({n}) must match length of inclusion_probs ({len(inclusion_probs)})"
            )
        if n < 2:
            raise ValueError("At least 2 observations required.")
        for p in inclusion_probs:
            if p <= 0.0 or p > 1.0:
                raise ValueError(f"Inclusion probability must lie in (0, 1], got {p}")

        y_vals = [float(val) for val in y]
        pi_vals = [float(p) for p in inclusion_probs]
        weights = [1.0 / p for p in pi_vals]

        t_hat_ht = sum(y_vals[i] / pi_vals[i] for i in range(n))

        if joint_inclusion_probs is not None and variance_method in (
            VarianceEstimator.SEN_YATES_GRUNDY,
            VarianceEstimator.HORVITZ_THOMPSON,
        ):
            if len(joint_inclusion_probs) != n or any(
                len(row) != n for row in joint_inclusion_probs
            ):
                raise ValueError(f"Joint inclusion probability matrix must be ({n}, {n})")

            if variance_method == VarianceEstimator.SEN_YATES_GRUNDY:
                var_ht = 0.0
                for i in range(n):
                    for k in range(i + 1, n):
                        pik = float(joint_inclusion_probs[i][k])
                        if pik <= 0.0:
                            continue
                        diff = (y_vals[i] / pi_vals[i]) - (y_vals[k] / pi_vals[k])
                        factor = (pi_vals[i] * pi_vals[k] - pik) / pik
                        var_ht += factor * (diff**2)
            else:  # HORVITZ_THOMPSON (Eq 6.22)
                term1 = sum((1.0 - pi_vals[i]) * ((y_vals[i] / pi_vals[i]) ** 2) for i in range(n))
                term2 = 0.0
                for i in range(n):
                    for k in range(n):
                        if i != k:
                            pik = float(joint_inclusion_probs[i][k])
                            if pik <= 0.0:
                                continue
                            factor = (pik - pi_vals[i] * pi_vals[k]) / pik
                            term2 += factor * (y_vals[i] / pi_vals[i]) * (y_vals[k] / pi_vals[k])
                var_ht = term1 + term2
        else:
            # With-Replacement / Durbin variance estimator (Eq 6.24 / 6.30)
            mean_scaled = t_hat_ht / float(n)
            var_ht = (float(n) / float(n - 1)) * sum(
                ((y_vals[i] / pi_vals[i]) - mean_scaled) ** 2 for i in range(n)
            )

        se_ht = math.sqrt(max(var_ht, 0.0))
        cv = (se_ht / abs(t_hat_ht)) if abs(t_hat_ht) > 1e-12 else float("inf")

        df = n - 1
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = t_hat_ht - t_crit * se_ht
        ci_upper = t_hat_ht + t_crit * se_ht

        return SurveyEstimateResult(
            estimate=t_hat_ht,
            variance=var_ht,
            standard_error=se_ht,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=None,
            fpc=None,
            sample_size=n,
            weights=weights,
        )

    @staticmethod
    def estimate_mean_hajek(
        y: Sequence[float],
        weights_or_inclusion_probs: Sequence[float],
        is_weights: bool = False,
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        r"""
        Hajek (Ratio) Estimator of population mean y_bar_U using design weights.
        Lohr Section 6.4.4, Eq 6.33 - 6.34:
            y_hat_Hajek = sum_{i in S} (w_i * y_i) / sum_{i in S} w_i
            V_hat(y_hat_Hajek) = [n / (n - 1)] * (1 / N_hat^2) * sum_{i in S} w_i^2 * (y_i - y_hat_Hajek)^2
        where N_hat = sum_{i in S} w_i.
        """
        n = len(y)
        if n != len(weights_or_inclusion_probs):
            raise ValueError("Length of y and weights must match.")
        if n < 2:
            raise ValueError("At least 2 observations required.")

        y_vals = [float(v) for v in y]
        if is_weights:
            weights = [float(w) for w in weights_or_inclusion_probs]
        else:
            weights = [1.0 / float(p) for p in weights_or_inclusion_probs]

        for w in weights:
            if w <= 0.0:
                raise ValueError(f"Weight must be > 0, got {w}")

        n_hat = sum(weights)
        y_hat_hajek = sum(weights[i] * y_vals[i] for i in range(n)) / n_hat

        var_hajek = (
            (float(n) / float(n - 1))
            * (1.0 / (n_hat**2))
            * sum((weights[i] * (y_vals[i] - y_hat_hajek)) ** 2 for i in range(n))
        )
        se_hajek = math.sqrt(max(var_hajek, 0.0))
        cv = (se_hajek / abs(y_hat_hajek)) if abs(y_hat_hajek) > 1e-12 else float("inf")

        df = n - 1
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = y_hat_hajek - t_crit * se_hajek
        ci_upper = y_hat_hajek + t_crit * se_hajek

        return SurveyEstimateResult(
            estimate=y_hat_hajek,
            variance=var_hajek,
            standard_error=se_hajek,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=None,
            fpc=None,
            sample_size=n,
            population_size=n_hat,
            weights=weights,
        )

    @staticmethod
    def estimate_hansen_hurwitz(
        totals: Sequence[float],
        draw_probs: Sequence[float],
        cluster_sizes: Sequence[int] | None = None,
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        r"""
        Hansen-Hurwitz PPS Estimator for with-replacement sampling.
        Lohr Section 6.2.2, Eq 6.5 - 6.12:
            t_hat_psi = (1 / n) * sum_{i in W} (t_i / psi_i)
            V_hat(t_hat_psi) = [1 / n*(n-1)] * sum_{i in W} (t_i / psi_i - t_hat_psi)^2
            y_hat_psi = t_hat_psi / M_0_hat_psi
        """
        n = len(totals)
        if n != len(draw_probs):
            raise ValueError("Length of totals and draw_probs must match.")
        if n < 2:
            raise ValueError("At least 2 draws required.")
        for p in draw_probs:
            if p <= 0.0:
                raise ValueError(f"Draw probability psi must be > 0, got {p}")

        t_vals = [float(v) for v in totals]
        psi_vals = [float(p) for p in draw_probs]

        scaled_totals = [t_vals[i] / psi_vals[i] for i in range(n)]
        t_hat_psi = sum(scaled_totals) / float(n)

        var_t_psi = (1.0 / (float(n) * float(n - 1))) * sum(
            (st - t_hat_psi) ** 2 for st in scaled_totals
        )
        se_t_psi = math.sqrt(max(var_t_psi, 0.0))
        cv = (se_t_psi / abs(t_hat_psi)) if abs(t_hat_psi) > 1e-12 else float("inf")

        df = n - 1
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = t_hat_psi - t_crit * se_t_psi
        ci_upper = t_hat_psi + t_crit * se_t_psi

        pop_size = None
        if cluster_sizes is not None and len(cluster_sizes) == n:
            pop_size = (1.0 / float(n)) * sum(
                float(cluster_sizes[i]) / psi_vals[i] for i in range(n)
            )

        return SurveyEstimateResult(
            estimate=t_hat_psi,
            variance=var_t_psi,
            standard_error=se_t_psi,
            cv=cv,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            alpha=alpha,
            degrees_of_freedom=df,
            design_effect=None,
            fpc=1.0,
            sample_size=n,
            population_size=pop_size,
        )

    @staticmethod
    def lahiri_pps_sample(
        items: Sequence[Any],
        sizes: Sequence[float],
        sample_size: int,
        seed: int | None = None,
    ) -> list[Any]:
        r"""
        Draws a sample with replacement using Lahiri's exact PPS method.
        Lohr Section 6.2.1, Example 6.3:
        1. Draw random integer between 1 and N (candidate item i).
        2. Draw random number between 1 and max(M_i). If <= M_i, accept; else reject.
        3. Repeat until desired sample size n is obtained.
        """
        N = len(items)
        if len(sizes) != N:
            raise ValueError("Length of items and sizes must match.")
        if sample_size <= 0:
            raise ValueError("sample_size must be > 0.")
        max_size = max(sizes)
        if max_size <= 0:
            raise ValueError("Maximum size must be > 0.")

        rng = random.Random(seed)
        selected: list[Any] = []

        while len(selected) < sample_size:
            idx = rng.randint(0, N - 1)
            u = rng.uniform(0.0, max_size)
            if u <= sizes[idx]:
                selected.append(items[idx])

        return selected


# ---------------------------------------------------------------------------
# 5. Survey Weight Calibration & Adjustments
#    (Lohr Chapter 8, Equations 8.8 - 8.13)
# ---------------------------------------------------------------------------


class WeightCalibration:
    """
    Implements survey weight calibration methods:
    1. Weighting Class Adjustments for nonresponse (Lohr Section 8.5.1)
    2. Poststratification Calibration (Lohr Section 8.6.1)
    3. Multi-way Raking / Iterative Proportional Fitting (Lohr Section 8.6.2)
    """

    @staticmethod
    def adjust_nonresponse(
        base_weights: Sequence[float],
        response_mask: Sequence[bool],
        weighting_classes: Sequence[Any],
    ) -> list[float]:
        r"""
        Weighting Class Adjustment for Nonresponse (Lohr Section 8.5.1, Eq 8.8 - 8.9):
        For weighting class c:
            phi_hat_c = sum_{i in R_c} w_i / sum_{i in S_c} w_i
            w_tilde_i = w_i * (1 / phi_hat_c)  for respondents i in R_c
                      = 0                      for nonrespondents
        """
        n = len(base_weights)
        if n != len(response_mask) or n != len(weighting_classes):
            raise ValueError(
                "Lengths of base_weights, response_mask, and weighting_classes must match."
            )

        classes = list(set(weighting_classes))
        class_sample_sums: dict[Any, float] = dict.fromkeys(classes, 0.0)
        class_resp_sums: dict[Any, float] = dict.fromkeys(classes, 0.0)

        for i in range(n):
            c = weighting_classes[i]
            w = float(base_weights[i])
            class_sample_sums[c] += w
            if response_mask[i]:
                class_resp_sums[c] += w

        adjusted = [0.0] * n
        for i in range(n):
            if response_mask[i]:
                c = weighting_classes[i]
                if class_resp_sums[c] <= 0:
                    raise ValueError(f"Weighting class {c} has 0 respondents.")
                factor = class_sample_sums[c] / class_resp_sums[c]
                adjusted[i] = float(base_weights[i]) * factor

        return adjusted

    @staticmethod
    def poststratify(
        weights: Sequence[float],
        poststrata: Sequence[Any],
        control_totals: dict[Any, float],
    ) -> list[float]:
        r"""
        Poststratification Weight Calibration (Lohr Section 8.6.1, Eq 8.12 - 8.13):
        For unit i in poststratum h with known population total N_h:
            w_star_i = w_i * [N_h / sum_{j in R_h} w_j]
        """
        n = len(weights)
        if n != len(poststrata):
            raise ValueError("Lengths of weights and poststrata must match.")

        strata_sample_sums: dict[Any, float] = dict.fromkeys(control_totals, 0.0)
        for i in range(n):
            h = poststrata[i]
            if h in strata_sample_sums:
                strata_sample_sums[h] += float(weights[i])

        calibrated = [0.0] * n
        for i in range(n):
            h = poststrata[i]
            if h in control_totals:
                cur_sum = strata_sample_sums[h]
                if cur_sum <= 0:
                    raise ValueError(f"Poststratum {h} has zero weight in sample.")
                calibrated[i] = float(weights[i]) * (float(control_totals[h]) / cur_sum)
            else:
                calibrated[i] = float(weights[i])

        return calibrated

    @staticmethod
    def rake(
        base_weights: Sequence[float],
        marginal_features: Sequence[Sequence[Any]],
        marginal_control_totals: Sequence[dict[Any, float]],
        max_iter: int = 100,
        tol: float = 1e-6,
    ) -> list[float]:
        r"""
        Iterative Proportional Fitting / Raking Adjustments across marginals (Lohr Section 8.6.2).
        Calibrates weights to match known 1D marginal control totals across multiple dimensions.
        """
        n = len(base_weights)
        num_dim = len(marginal_features)
        if num_dim != len(marginal_control_totals):
            raise ValueError(
                "marginal_features and marginal_control_totals must have identical dimensions."
            )
        for feat in marginal_features:
            if len(feat) != n:
                raise ValueError(
                    f"Feature dimension length {len(feat)} does not match sample size {n}"
                )

        current_weights = [float(w) for w in base_weights]

        for _ in range(max_iter):
            max_dev = 0.0
            for d in range(num_dim):
                cats = marginal_features[d]
                targets = marginal_control_totals[d]

                # Current sum per category
                cat_sums: dict[Any, float] = dict.fromkeys(targets, 0.0)
                for i in range(n):
                    c = cats[i]
                    if c in cat_sums:
                        cat_sums[c] += current_weights[i]

                # Update weights for this margin
                for i in range(n):
                    c = cats[i]
                    if c in targets:
                        c_sum = cat_sums[c]
                        if c_sum > 0:
                            target = targets[c]
                            factor = target / c_sum
                            current_weights[i] *= factor
                            dev = abs(c_sum - target) / float(target)
                            max_dev = max(max_dev, dev)

            if max_dev < tol:
                break

        return current_weights


# ---------------------------------------------------------------------------
# 6. Resampling & Replicate Variance: Finite Population Bootstrap
#    (Lohr Chapter 9.3.3 - 9.3.4, Gross 1980, Rao & Wu 1988)
# ---------------------------------------------------------------------------


class FinitePopulationBootstrap:
    r"""
    Finite Population and Complex Survey Bootstrap Solvers.
    Reference: Sharon L. Lohr (2022), Chapter 9.3.3 - 9.3.4,
    Gross (1980), Booth, Butler & Hall (1994), Rao & Wu (1988).

    Addresses the breakdown of naive i.i.d. bootstrap in finite populations and
    complex survey designs:
    1. Finite Population Correction (fpc = 1 - n/N): When sampling fraction f = n/N
       is non-negligible, standard with-replacement bootstrap overestimates sampling variance.
       At census limit (n = N), true sampling variance is identically 0.
    2. Stratified Random Sampling: Units are resampled within strata, preserving
       stratum weights W_h = N_h / N and stratum-specific variances S_h^2.
    3. Cluster Sampling: Whole primary sampling units (PSUs) are resampled to
       preserve intra-cluster correlation (ICC) and design effects (deff).
    4. De-biased transaction resampling: Clustered e-commerce datasets
       exhibit strong geographic concentration. Naive sampling
       biases lead times, logistics costs, and unit economics. This solver provides
       weighted finite-population bootstrap distributions to de-bias empirical analyses.
    """

    @staticmethod
    def _construct_pseudo_population(
        sample: Sequence[float],
        N: int,
        rng: random.Random,
    ) -> list[float]:
        """
        Constructs an artificial finite pseudo-population of exact size N from a sample of size n
        using the Gross (1980) / Booth-Butler-Hall (1994) method.
        k = N // n copies of the sample, plus a random subsample of size N - k * n.
        """
        n = len(sample)
        if n == 0:
            return []
        if n > N:
            raise ValueError(f"Population size N ({N}) cannot be smaller than sample size n ({n})")
        k = N // n
        rem = N - k * n
        sample_list = [float(x) for x in sample]
        pseudo_pop = sample_list * k
        if rem > 0:
            pseudo_pop.extend(rng.sample(sample_list, rem))
        return pseudo_pop

    @staticmethod
    def resample_srs(
        y: Sequence[float],
        N: int,
        R: int = 1000,
        statistic_fn: Callable[[Sequence[float]], float] | None = None,
        method: str = "pseudo_population",
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> BootstrapResult:
        r"""
        Finite Population Bootstrap for Simple Random Sampling without replacement.
        Lohr Section 9.3.3.

        Methods:
        - 'pseudo_population': Gross (1980) / Booth-Butler-Hall (1994). Reconstructs
          pseudo-population of size N, draws without-replacement resamples of size n.
          Exact variance reduction matching fpc = 1 - n/N.
        - 'rescaling': Rao & Wu (1988) rescaling bootstrap. Draws m = n - 1 with
          replacement and scales deviations by sqrt(1 - n/N).
        """
        n = len(y)
        if n < 2:
            raise ValueError("Sample size n must be >= 2 for bootstrap resampling.")
        if n > N:
            raise ValueError(f"Population size N ({N}) must be >= sample size n ({n}).")
        if R < 2:
            raise ValueError("Number of bootstrap replicates R must be >= 2.")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"Alpha must be in (0, 1), got {alpha}")

        y_vals = [float(v) for v in y]
        stat_fn = statistic_fn if statistic_fn is not None else (lambda s: sum(s) / float(len(s)))
        point_est = float(stat_fn(y_vals))

        if n == N:
            # Census: zero sampling variability (Lohr Chapter 2 & 9)
            return BootstrapResult(
                point_estimate=point_est,
                bootstrap_mean=point_est,
                bootstrap_variance=0.0,
                bootstrap_standard_error=0.0,
                ci_percentile=(point_est, point_est),
                ci_normal=(point_est, point_est),
                alpha=alpha,
                num_replicates=R,
                bias_estimate=0.0,
                replicate_estimates=[point_est] * min(R, 100),
            )

        rng = random.Random(seed)
        replicates: list[float] = []

        if method == "pseudo_population":
            for _ in range(R):
                u_star = FinitePopulationBootstrap._construct_pseudo_population(y_vals, N, rng)
                draw = rng.sample(u_star, n)
                replicates.append(float(stat_fn(draw)))
        elif method == "rescaling":
            f = float(n) / float(N)
            m = n - 1
            scale = math.sqrt((float(m) / float(n - 1)) * (1.0 - f))
            y_mean = sum(y_vals) / float(n)
            for _ in range(R):
                draw = [rng.choice(y_vals) for _ in range(m)]
                rescaled = [y_mean + scale * (v - y_mean) for v in draw]
                replicates.append(float(stat_fn(rescaled)))
        else:
            raise ValueError(
                f"Unknown bootstrap method '{method}', must be 'pseudo_population' or 'rescaling'"
            )

        b_mean = sum(replicates) / float(R)
        b_var = sum((r - b_mean) ** 2 for r in replicates) / float(R - 1)
        b_se = math.sqrt(max(0.0, b_var))
        bias = b_mean - point_est

        reps_sorted = sorted(replicates)
        idx_lower = max(0, min(R - 1, math.floor((alpha / 2.0) * R)))
        idx_upper = max(0, min(R - 1, math.ceil((1.0 - alpha / 2.0) * R) - 1))
        ci_pct = (reps_sorted[idx_lower], reps_sorted[idx_upper])

        z_crit = _normal_ppf(1.0 - alpha / 2.0)
        ci_norm = (point_est - z_crit * b_se, point_est + z_crit * b_se)

        return BootstrapResult(
            point_estimate=point_est,
            bootstrap_mean=b_mean,
            bootstrap_variance=b_var,
            bootstrap_standard_error=b_se,
            ci_percentile=ci_pct,
            ci_normal=ci_norm,
            alpha=alpha,
            num_replicates=R,
            bias_estimate=bias,
            replicate_estimates=replicates[:1000],
        )

    @staticmethod
    def resample_stratified(
        strata_samples: Mapping[Any, Sequence[float]],
        population_sizes: Mapping[Any, int],
        R: int = 1000,
        statistic_fn: Callable[[Mapping[Any, Sequence[float]], Mapping[Any, int]], float]
        | None = None,
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> BootstrapResult:
        r"""
        Stratified Finite Population Bootstrap across H strata.
        Lohr Section 9.3.3 ("Bootstrap for stratified multistage samples").

        Resamples observations independently within each stratum respecting stratum-level
        population sizes N_h and sample sizes n_h.
        """
        for sid, samples in strata_samples.items():
            nh = len(samples)
            Nh = population_sizes.get(sid, 0)
            if nh < 2:
                raise ValueError(
                    f"Stratum {sid} sample size {nh} must be >= 2 for bootstrap resampling."
                )
            if Nh < nh:
                raise ValueError(f"Stratum {sid} population size {Nh} must be >= sample size {nh}.")
        if R < 2:
            raise ValueError("Number of bootstrap replicates R must be >= 2.")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"Alpha must be in (0, 1), got {alpha}")

        clean_samples = {sid: [float(v) for v in s] for sid, s in strata_samples.items()}

        def default_stratified_mean(
            s_dict: Mapping[Any, Sequence[float]],
            pop_dict: Mapping[Any, int],
        ) -> float:
            tot_n_pop = sum(pop_dict.values())
            return sum(
                (float(pop_dict[sid]) / float(tot_n_pop)) * (sum(vals) / float(len(vals)))
                for sid, vals in s_dict.items()
            )

        stat_fn = statistic_fn if statistic_fn is not None else default_stratified_mean
        point_est = float(stat_fn(clean_samples, population_sizes))

        rng = random.Random(seed)
        replicates: list[float] = []

        for _ in range(R):
            rep_dict: dict[Any, list[float]] = {}
            for sid, vals in clean_samples.items():
                Nh = population_sizes[sid]
                nh = len(vals)
                if nh == Nh:
                    rep_dict[sid] = list(vals)
                elif Nh <= 50_000:
                    u_h = FinitePopulationBootstrap._construct_pseudo_population(vals, Nh, rng)
                    rep_dict[sid] = rng.sample(u_h, nh)
                else:
                    # Rao & Wu (1988) Eq. (2.2) rescaling bootstrap for large finite strata (N_h > 50,000)
                    f_h = float(nh) / float(Nh)
                    m_h = nh - 1
                    scale_h = math.sqrt((float(m_h) / float(nh - 1)) * (1.0 - f_h))
                    mean_h = sum(vals) / float(nh)
                    draw_h = [rng.choice(vals) for _ in range(m_h)]
                    rep_dict[sid] = [mean_h + scale_h * (v - mean_h) for v in draw_h]
            replicates.append(float(stat_fn(rep_dict, population_sizes)))

        b_mean = sum(replicates) / float(R)
        b_var = sum((r - b_mean) ** 2 for r in replicates) / float(R - 1)
        b_se = math.sqrt(max(0.0, b_var))
        bias = b_mean - point_est

        reps_sorted = sorted(replicates)
        idx_lower = max(0, min(R - 1, math.floor((alpha / 2.0) * R)))
        idx_upper = max(0, min(R - 1, math.ceil((1.0 - alpha / 2.0) * R) - 1))
        ci_pct = (reps_sorted[idx_lower], reps_sorted[idx_upper])

        z_crit = _normal_ppf(1.0 - alpha / 2.0)
        ci_norm = (point_est - z_crit * b_se, point_est + z_crit * b_se)

        return BootstrapResult(
            point_estimate=point_est,
            bootstrap_mean=b_mean,
            bootstrap_variance=b_var,
            bootstrap_standard_error=b_se,
            ci_percentile=ci_pct,
            ci_normal=ci_norm,
            alpha=alpha,
            num_replicates=R,
            bias_estimate=bias,
            replicate_estimates=replicates[:1000],
        )

    @staticmethod
    def resample_clusters(
        clusters: Sequence[Sequence[float]],
        N_clusters: int | None = None,
        R: int = 1000,
        statistic_fn: Callable[[Sequence[Sequence[float]]], float] | None = None,
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> BootstrapResult:
        r"""
        Cluster Bootstrap for One-Stage and Two-Stage Cluster Sampling.
        Lohr Section 9.3.3.

        Rule: Entire primary sampling units (PSUs) are resampled as indivisible blocks
        to preserve intra-cluster correlation (ICC).
        """
        n = len(clusters)
        if n < 2:
            raise ValueError("Must provide at least 2 clusters for cluster bootstrap.")
        if N_clusters is not None and N_clusters < n:
            raise ValueError(
                f"Population cluster count N_clusters ({N_clusters}) must be >= sample clusters ({n})"
            )
        if R < 2:
            raise ValueError("R must be >= 2.")

        clean_clusters = [[float(x) for x in c] for c in clusters]

        def default_cluster_ratio_mean(c_list: Sequence[Sequence[float]]) -> float:
            tot_y = sum(sum(c) for c in c_list)
            tot_m = sum(len(c) for c in c_list)
            return tot_y / float(tot_m) if tot_m > 0 else 0.0

        stat_fn = statistic_fn if statistic_fn is not None else default_cluster_ratio_mean
        point_est = float(stat_fn(clean_clusters))

        rng = random.Random(seed)
        replicates: list[float] = []

        for _ in range(R):
            if N_clusters is not None and N_clusters > n:
                k = N_clusters // n
                rem = N_clusters - k * n
                pseudo_cluster_pop = list(clean_clusters) * k
                if rem > 0:
                    pseudo_cluster_pop.extend(rng.sample(clean_clusters, rem))
                draw_clusters = rng.sample(pseudo_cluster_pop, n)
            else:
                # With-replacement cluster bootstrap (Lohr Section 9.3.3)
                draw_clusters = [rng.choice(clean_clusters) for _ in range(n)]
            replicates.append(float(stat_fn(draw_clusters)))

        b_mean = sum(replicates) / float(R)
        b_var = sum((r - b_mean) ** 2 for r in replicates) / float(R - 1)
        b_se = math.sqrt(max(0.0, b_var))
        bias = b_mean - point_est

        reps_sorted = sorted(replicates)
        idx_lower = max(0, min(R - 1, math.floor((alpha / 2.0) * R)))
        idx_upper = max(0, min(R - 1, math.ceil((1.0 - alpha / 2.0) * R) - 1))
        ci_pct = (reps_sorted[idx_lower], reps_sorted[idx_upper])

        z_crit = _normal_ppf(1.0 - alpha / 2.0)
        ci_norm = (point_est - z_crit * b_se, point_est + z_crit * b_se)

        return BootstrapResult(
            point_estimate=point_est,
            bootstrap_mean=b_mean,
            bootstrap_variance=b_var,
            bootstrap_standard_error=b_se,
            ci_percentile=ci_pct,
            ci_normal=ci_norm,
            alpha=alpha,
            num_replicates=R,
            bias_estimate=bias,
            replicate_estimates=replicates[:1000],
        )

    @staticmethod
    def resample_transactions_debiased(
        records: Sequence[dict[str, Any]],
        strata_sizes: dict[Any, int],
        value_key: str,
        strata_key: str = "strata_id",
        R: int = 1000,
        statistic: str = "mean",
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> BootstrapResult:
        r"""
        De-biases empirical e-commerce transaction sampling under geographic skew.

        In clustered customer databases:
        - Major metro hubs (e.g. São Paulo) dominate sample size (>40%), creating severe
          selection bias when evaluating national metrics (e.g., freight cost, delivery lead time).
        - Naive unweighted bootstrap yields biased estimates and fails to capture population weights.

        This method:
        1. Segregates sample records by strata.
        2. Computes the naive unweighted sample statistic.
        3. Computes the design-unbiased stratified point estimate using true population stratum sizes.
        4. Performs stratified finite population bootstrap resampling to generate de-biased confidence intervals.
        5. Reports empirical selection bias: naive_estimate - point_estimate.
        """
        if len(records) == 0:
            raise ValueError("Records sequence cannot be empty.")
        if len(strata_sizes) == 0:
            raise ValueError("Strata sizes dictionary cannot be empty.")

        strata_data: dict[Any, list[float]] = {sid: [] for sid in strata_sizes}
        all_vals: list[float] = []

        for r in records:
            sid = r[strata_key]
            val = float(r[value_key])
            all_vals.append(val)
            if sid in strata_data:
                strata_data[sid].append(val)
            else:
                strata_data[sid] = [val]

        total_sample = len(all_vals)
        total_N = sum(strata_sizes.values())

        # 1. Compute naive unweighted sample estimate
        if statistic == "mean":
            naive_val = sum(all_vals) / float(total_sample)
        elif statistic == "total":
            naive_val = (sum(all_vals) / float(total_sample)) * float(total_N)
        elif statistic == "median":
            s_sorted = sorted(all_vals)
            naive_val = s_sorted[total_sample // 2]
        elif statistic == "quantile_90":
            s_sorted = sorted(all_vals)
            naive_val = s_sorted[min(total_sample - 1, int(0.90 * total_sample))]
        elif statistic == "quantile_95":
            s_sorted = sorted(all_vals)
            naive_val = s_sorted[min(total_sample - 1, int(0.95 * total_sample))]
        else:
            raise ValueError(
                f"Unsupported statistic: {statistic}. Choose from 'mean', 'total', 'median', 'quantile_90', 'quantile_95'"
            )

        # 2. Define design-weighted stratified statistic function
        if statistic == "mean":

            def eval_stat(
                s_dict: Mapping[Any, Sequence[float]], p_dict: Mapping[Any, int]
            ) -> float:
                tot_pop = sum(p_dict.values())
                return sum(
                    (float(p_dict[sid]) / float(tot_pop)) * (sum(vals) / float(len(vals)))
                    for sid, vals in s_dict.items()
                    if len(vals) > 0
                )
        elif statistic == "total":

            def eval_stat(
                s_dict: Mapping[Any, Sequence[float]], p_dict: Mapping[Any, int]
            ) -> float:
                return sum(
                    float(p_dict[sid]) * (sum(vals) / float(len(vals)))
                    for sid, vals in s_dict.items()
                    if len(vals) > 0
                )
        else:
            q_target = (
                0.50 if statistic == "median" else (0.90 if statistic == "quantile_90" else 0.95)
            )

            def eval_stat(
                s_dict: Mapping[Any, Sequence[float]], p_dict: Mapping[Any, int]
            ) -> float:
                weighted_elements: list[tuple[float, float]] = []
                for sid, vals in s_dict.items():
                    if len(vals) == 0:
                        continue
                    w_i = float(p_dict[sid]) / float(len(vals))
                    for v in vals:
                        weighted_elements.append((v, w_i))
                if not weighted_elements:
                    return 0.0
                weighted_elements.sort(key=lambda x: x[0])
                sum_w = sum(w for _, w in weighted_elements)
                cum = 0.0
                threshold = q_target * sum_w
                for val, w in weighted_elements:
                    cum += w
                    if cum >= threshold:
                        return val
                return weighted_elements[-1][0]

        # 3. Execute stratified finite population bootstrap
        filtered_strata_data = {sid: vals for sid, vals in strata_data.items() if len(vals) >= 2}
        filtered_pop_sizes = {sid: strata_sizes[sid] for sid in filtered_strata_data}

        boot_res = FinitePopulationBootstrap.resample_stratified(
            strata_samples=filtered_strata_data,
            population_sizes=filtered_pop_sizes,
            R=R,
            statistic_fn=eval_stat,
            alpha=alpha,
            seed=seed,
        )

        sel_bias = naive_val - boot_res.point_estimate

        return BootstrapResult(
            point_estimate=boot_res.point_estimate,
            bootstrap_mean=boot_res.bootstrap_mean,
            bootstrap_variance=boot_res.bootstrap_variance,
            bootstrap_standard_error=boot_res.bootstrap_standard_error,
            ci_percentile=boot_res.ci_percentile,
            ci_normal=boot_res.ci_normal,
            alpha=alpha,
            num_replicates=R,
            bias_estimate=boot_res.bias_estimate,
            naive_estimate=naive_val,
            selection_bias=sel_bias,
            replicate_estimates=boot_res.replicate_estimates,
        )


# ---------------------------------------------------------------------------
# 7. Enterprise Integration: Stratified Monte Carlo Exogenous Sampler
#    (Bridging Lohr to Powell's Universal Modeling Framework)
# ---------------------------------------------------------------------------


class StratifiedMonteCarloSampler:
    r"""
    Stratified Monte Carlo Sampler for Exogenous Information W_{t+1}.
    Bridges Sharon L. Lohr's Stratified Sampling directly into Warren Powell's
    Universal Modeling Framework (UMF) for Sequential Decision Problems.

    In sequential stochastic optimization:
        S_{t+1} = S^M(S_t, x_t, W_{t+1})

    Evaluating candidate policies via standard uniform Monte Carlo:
        E[C(S_t, X^pi(S_t), W_{t+1})]
    suffers from massive sampling variance and tail underrepresentation.

    StratifiedMonteCarloSampler partitions the shock space into H strata
    (e.g., normal regime, peak surge, supply disruption), uses Neyman optimal
    allocation to draw disproportionate samples from high-variance strata, and
    attaches Lohr's sampling weights w_hj = N_h / n_h so that policy value
    expectations remain strictly unbiased while reducing variance by 70-95%.
    """

    def __init__(
        self,
        strata: Sequence[Stratum],
        strata_generators: dict[Any, Callable[[int], Sequence[float]]],
        seed: int | None = 42,
    ):
        self.strata = list(strata)
        self.generators = strata_generators
        self.rng = random.Random(seed)
        self.total_N = sum(s.Nh for s in self.strata)

    def draw_scenarios(
        self,
        total_samples: int,
        allocation: AllocationMethod = AllocationMethod.NEYMAN,
    ) -> tuple[list[float], list[float], list[Any]]:
        """
        Draws stratified scenarios and attaches exact Lohr design weights.

        Returns:
            scenarios: Flattened list of exogenous shock values W_{t+1}.
            weights: List of survey design weights w_i = N_h / n_h.
            labels: List of stratum identifiers.
        """
        allocated_n = StratifiedSampler.allocate(self.strata, total_samples, method=allocation)

        all_scenarios: list[float] = []
        all_weights: list[float] = []
        all_labels: list[Any] = []

        for s in self.strata:
            sid = s.stratum_id
            nh = allocated_n[sid]
            gen_fn = self.generators[sid]
            shocks = [float(x) for x in gen_fn(nh)]
            if len(shocks) != nh:
                raise RuntimeError(f"Stratum generator {sid} returned {len(shocks)}, expected {nh}")

            wh = float(s.Nh) / float(nh)
            all_scenarios.extend(shocks)
            all_weights.extend([wh] * nh)
            all_labels.extend([sid] * nh)

        return all_scenarios, all_weights, all_labels

    def evaluate_policy_expected_value(
        self,
        policy_eval_fn: Callable[[float], float],
        total_samples: int,
        allocation: AllocationMethod = AllocationMethod.NEYMAN,
        alpha: float = 0.05,
    ) -> SurveyEstimateResult:
        """
        Evaluates policy expected reward or cost over stratified exogenous shocks
        and returns exact stratified confidence intervals and design effects.
        """
        scenarios, _, labels = self.draw_scenarios(total_samples, allocation=allocation)
        strata_results: dict[Any, list[float]] = {}
        for s in self.strata:
            strata_results[s.stratum_id] = []

        for shock, sid in zip(scenarios, labels, strict=False):
            val = float(policy_eval_fn(shock))
            strata_results[sid].append(val)

        pop_sizes = {s.stratum_id: s.Nh for s in self.strata}
        return StratifiedSampler.estimate_mean(strata_results, pop_sizes, alpha=alpha)


# ---------------------------------------------------------------------------
# 8. Enterprise Integration: Empirical Transaction Survey Auditor
#    (Eliminating Bias in Clustered Historical Transaction Databases)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DistributionalSkewMetrics:
    """
    Global distributional divergence and unequal-weighting metrics comparing
    an empirical platform sample distribution w_h^{emp} = n_h / n against a target
    finite population census distribution W_h^{pop} = N_h / N (Lohr 2022, Chapters 3, 6, 7, 8).
    """

    total_sample_size: int
    total_population_size: int
    strata_count: int
    kl_divergence_nats: float
    kl_divergence_bits: float
    total_variation_distance: float
    chi_square_statistic: float
    degrees_of_freedom: int
    kish_design_effect: float
    kish_effective_sample_size: float
    weight_cv: float
    max_oversampling_stratum: str
    max_oversampling_ratio: float
    min_undersampling_stratum: str
    min_undersampling_ratio: float


@dataclass(frozen=True, slots=True)
class StratumSufficientStats:
    """
    Sufficient statistics for a single stratum h = 1..H used for fast O(H)
    exact stratified and Horvitz-Thompson-Hajek selection bias auditing.
    """

    stratum_id: str
    sample_size_nh: int
    population_size_Nh: int
    sample_mean_yh: float
    sample_std_sh: float


@dataclass(frozen=True, slots=True)
class SelectionBiasAuditResult:
    """
    Exact selection bias audit comparing the naive unweighted sample estimator
    y_bar_naive against the design-unbiased stratified / Horvitz-Thompson-Hajek
    population estimator y_bar_str (Lohr 2022, Chapters 3, 6, 8, & 9).
    """

    variable_name: str
    total_sample_size: int
    total_population_size: int
    naive_mean: float
    naive_se: float
    stratified_mean: float
    stratified_se: float
    stratified_ci_lower: float
    stratified_ci_upper: float
    selection_bias: float
    relative_selection_bias_pct: float
    standardized_z_bias: float
    bootstrap_mean: float
    bootstrap_se: float
    bootstrap_ci_lower: float
    bootstrap_ci_upper: float


@dataclass(frozen=True, slots=True)
class PlatformEmpiricalVariableCalibration:
    r"""
    Regime 1 — Platform-Empirical Calibration (\mathbb{P}_{emp}, \pi_i == 1)
    for an operational variable across H strata (Sharon L. Lohr 2022, Chapters 2, 3, & 9).

    Under Regime 1:
    - Unit inclusion probability is uniform: \pi_i = 1.0 (self-weighting design d_i = 1.0).
    - Empirical stratum weight equals empirical sample share: W_h^{emp} = n_h / n.
    - Kish unequal-weighting design effect is identically 1.0 (Deff_Kish = 1.0).
    - Total sample variance decomposes exactly via ANOVA (Lohr Eq 3.22) into
      within-stratum sum of squares (SSW) and between-stratum sum of squares (SSB).
    - Proportional stratification under \mathbb{P}_{emp} achieves variance reduction
      Deff_prop = V_prop / V_SRS <= 1.0 whenever SSB > 0.
    """

    variable_name: str
    total_sample_size: int
    strata_count: int
    uniform_inclusion_prob: float
    uniform_design_weight: float
    kish_design_effect: float
    empirical_mean: float
    pooled_srs_variance: float
    pooled_srs_std: float
    within_stratum_ssw: float
    between_stratum_ssb: float
    eta_squared_strata_r2: float
    srs_superpopulation_se: float
    proportional_stratified_se: float
    proportional_design_effect: float
    ci_lower_95: float
    ci_upper_95: float
    bootstrap_replicates: int
    bootstrap_mean: float
    bootstrap_se: float
    bootstrap_ci_lower: float
    bootstrap_ci_upper: float


@dataclass(frozen=True, slots=True)
class EmpiricalBaseStockCalibration:
    r"""
    Regime 1 — Platform-Empirical Inventory & Base-Stock Calibration (S_0^{emp})
    bridging empirical demand/lead-time moments under \mathbb{P}_{emp} (\pi_i == 1)
    with Sunil Chopra (2019, Ch. 12-13) compound lead-time demand equations and
    Sachs et al. (2025) periodic-review order-capped base-stock policies.
    """

    node_id: str
    weekly_demand_mean: float
    weekly_demand_std: float
    lead_time_weeks_mean: float
    lead_time_weeks_std: float
    review_period_weeks: float
    lead_time_demand_mean: float
    lead_time_demand_std: float
    protection_horizon_demand_mean: float
    protection_horizon_demand_std: float
    underage_cost_cu: float
    overage_holding_cost_co: float
    critical_fractile_csl: float
    safety_factor_z: float
    safety_stock_units: float
    reorder_point_s: float
    base_stock_level_S0: float
    order_cap_C: float


@dataclass(frozen=True, slots=True)
class StratumNeymanAllocationResult:
    r"""
    Neyman optimal stratified sample allocation result for a single stratum h (Lohr 2022, Eq 3.18).
    n_h^* = n * (W_h * S_h) / sum_k (W_k * S_k)
    """

    stratum_id: Any
    population_size_Nh: int
    sample_size_nh: int
    target_demographic_weight_Wh: float
    empirical_sample_weight_wh: float
    inclusion_probability_pi_h: float
    design_weight_dh: float
    normalized_weight_wh: float
    representation_ratio: float
    sample_std_sh: float
    neyman_optimal_sample_size_nh_star: float
    neyman_allocation_share: float
    reallocation_delta: float


@dataclass(frozen=True, slots=True)
class CounterfactualRegime2VariableCalibration:
    r"""
    Regime 2 — National Demographic Counterfactual Calibration (\mathbb{P}_{HT})
    for an operational variable across H strata (Sharon L. Lohr 2022, Chapters 3, 6, & 9; Invariant 6).

    Under Regime 2:
    - Stratum inclusion probability is calibrated against national population totals:
          \pi_h = n_h / N_h^{IBGE}
    - Unit Horvitz-Thompson design weight is the inverse inclusion probability:
          d_h = 1 / \pi_h = N_h^{IBGE} / n_h
    - Normalized sampling weight sums to 1.0 across all n observations:
          w_h^{norm} = (N_h^{IBGE} / N) / n_h = W_h^{IBGE} / n_h
    - Kish design effect penalizes unequal weighting:
          Deff_Kish = n \sum_{i=1}^n (w_i^{norm})^2 = n \sum_{h=1}^H (W_h^{IBGE})^2 / n_h
          n_{eff} = n / Deff_Kish
    - Horvitz-Thompson unbiased national mean:
          \hat{\bar{y}}_{HT} = \sum_{h=1}^H W_h^{IBGE} \bar{y}_h = \sum_{i=1}^n w_i^{norm} y_i
    - Exact stratified design variance under \mathbb{P}_{HT} (Lohr Eq 3.2 - 3.6):
          \hat{V}(\hat{\bar{y}}_{HT}) = \sum_{h=1}^H (1 - n_h / N_h^{IBGE}) (W_h^{IBGE})^2 (s_h^2 / n_h)
    - Neyman optimal allocation variance and design effect (Lohr Section 3.4.2):
          V_{Neyman} = (1 / n) (\sum_{h=1}^H W_h S_h)^2 - (1 / N) \sum_{h=1}^H W_h S_h^2
          Deff_{Neyman} = V_{Neyman} / V_{SRS}
    - Selection bias of the naive empirical mean vs \mathbb{P}_{HT}:
          Bias = \bar{y}_{emp} - \hat{\bar{y}}_{HT}
    """

    variable_name: str
    variable_unit: str
    total_sample_size: int
    total_population_size: int
    strata_count: int
    kish_design_effect: float
    kish_effective_sample_size: float
    naive_empirical_mean: float
    horvitz_thompson_mean: float
    stratified_design_variance: float
    stratified_standard_error: float
    ci_lower_95: float
    ci_upper_95: float
    neyman_optimal_variance: float
    neyman_standard_error: float
    neyman_design_effect: float
    absolute_selection_bias: float
    relative_selection_bias_pct: float
    standardized_bias_z: float
    bootstrap_replicates: int
    bootstrap_mean: float
    bootstrap_se: float
    bootstrap_ci_lower: float
    bootstrap_ci_upper: float


class EmpiricalTransactionAuditor:
    r"""
    Audits and eliminates spatial and cluster sampling bias when training or
    simulating policies from clustered empirical transaction datasets.

    In empirical transaction databases:
    - Customer orders cluster in major metropolitan centers.
    - Naive uniform random sampling biases delivery lead times, logistics costs,
      and price elasticity estimators.
    - Clustered data has design effects >> 1, inflating variance.

    This auditor:
    1. Audits Intraclass Correlation (ICC) and Design Effect across geographic clusters.
    2. Constructs base survey design weights w_i = N_h / n_h.
    3. Poststratifies or rakes weights against true macro control totals.
    4. Computes design-consistent Hajek means and Horvitz-Thompson totals.
    5. Generates de-biased finite population bootstrap distributions.
    6. Computes exact distributional divergence (KL, TV, Chi-Square, Kish Deff),
       O(H) sufficient-statistics selection bias audits, and Regime 1 (\mathbb{P}_{emp})
       platform-empirical variable & base-stock calibrations.
    """

    def __init__(
        self,
        population_strata_sizes: dict[Any, int],
        cluster_key: str = "cluster_id",
        strata_key: str = "strata_id",
    ):
        self.population_sizes = population_strata_sizes
        self.cluster_key = cluster_key
        self.strata_key = strata_key
        self.total_N = sum(population_strata_sizes.values())

    @staticmethod
    def compute_distributional_skew_metrics(
        sample_counts: Mapping[str, int],
        population_sizes: Mapping[str, int],
    ) -> DistributionalSkewMetrics:
        r"""
        Computes formal distributional divergence and Kish unequal-weighting metrics
        between empirical sample counts n_h and target population sizes N_h:
            w_h^{emp} = n_h / n,    W_h^{pop} = N_h / N,    rho_h = w_h^{emp} / W_h^{pop}
            D_KL(w^{emp} || W^{pop}) = sum_h w_h^{emp} ln(w_h^{emp} / W_h^{pop})
            d_TV(w^{emp}, W^{pop}) = 0.5 * sum_h |w_h^{emp} - W_h^{pop}|
            chi^2 = sum_h (n_h - n * W_h^{pop})^2 / (n * W_h^{pop})
            Deff_Kish = sum_h (W_h^{pop})^2 / w_h^{emp} = 1 + CV^2(d)
            n_eff = n / Deff_Kish
        """
        common_keys = [k for k in population_sizes if k in sample_counts and sample_counts[k] > 0]
        if len(common_keys) < 2:
            raise ValueError(
                "At least 2 populated strata required to compute distributional skew metrics."
            )

        total_n = sum(int(sample_counts[k]) for k in common_keys)
        total_N = sum(int(population_sizes[k]) for k in common_keys)
        if total_n <= 0 or total_N <= 0:
            raise ValueError("Total sample size and population size must be > 0.")

        kl_nats = 0.0
        tv_dist = 0.0
        chi_sq = 0.0
        kish_deff = 0.0

        max_stratum = common_keys[0]
        max_ratio = -1.0
        min_stratum = common_keys[0]
        min_ratio = float("inf")

        for k in common_keys:
            nh = float(sample_counts[k])
            Nh = float(population_sizes[k])
            w_emp = nh / float(total_n)
            W_pop = Nh / float(total_N)
            ratio = w_emp / W_pop

            if ratio > max_ratio:
                max_ratio = ratio
                max_stratum = str(k)
            if ratio < min_ratio:
                min_ratio = ratio
                min_stratum = str(k)

            kl_nats += w_emp * math.log(w_emp / W_pop)
            tv_dist += 0.5 * abs(w_emp - W_pop)
            expected_nh = float(total_n) * W_pop
            chi_sq += ((nh - expected_nh) ** 2) / expected_nh
            kish_deff += (W_pop**2) / w_emp

        kl_bits = kl_nats / math.log(2.0)
        kish_deff = max(1.0, kish_deff)
        weight_cv = math.sqrt(max(0.0, kish_deff - 1.0))
        n_eff = float(total_n) / kish_deff

        return DistributionalSkewMetrics(
            total_sample_size=total_n,
            total_population_size=total_N,
            strata_count=len(common_keys),
            kl_divergence_nats=kl_nats,
            kl_divergence_bits=kl_bits,
            total_variation_distance=tv_dist,
            chi_square_statistic=chi_sq,
            degrees_of_freedom=len(common_keys) - 1,
            kish_design_effect=kish_deff,
            kish_effective_sample_size=n_eff,
            weight_cv=weight_cv,
            max_oversampling_stratum=max_stratum,
            max_oversampling_ratio=max_ratio,
            min_undersampling_stratum=min_stratum,
            min_undersampling_ratio=min_ratio,
        )

    @staticmethod
    def evaluate_selection_bias_from_sufficient_stats(
        variable_name: str,
        strata_stats: Sequence[StratumSufficientStats],
        R: int = 1000,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> SelectionBiasAuditResult:
        r"""
        Evaluates exact finite-population selection bias from stratum sufficient statistics
        (n_h, N_h, y_bar_h, s_h) in O(H + H * R) time (Lohr 2022, Chapters 3, 6, 8, & 9).

        Computes:
        1. Naive Unweighted Sample Mean y_bar_naive and exact pooled SRS standard error.
        2. Design-Unbiased Stratified / Horvitz-Thompson-Hajek Mean:
               y_bar_str = sum_{h=1}^H W_h * y_bar_h
           and exact finite-population variance:
               V_hat(y_bar_str) = sum_{h=1}^H (1 - n_h / N_h) * W_h^2 * (s_h^2 / n_h)
        3. Empirical Selection Bias:
               Bias_sel = y_bar_naive - y_bar_str
               Rel_Bias_% = 100 * (y_bar_naive - y_bar_str) / y_bar_str
        4. Stratified Finite-Population Bootstrap (R replicates) mean, SE, and 95% percentile CI.
        """
        valid_strata = [
            s
            for s in strata_stats
            if s.sample_size_nh >= 2 and s.population_size_Nh >= s.sample_size_nh
        ]
        H = len(valid_strata)
        if H < 2:
            raise ValueError(
                f"At least 2 valid strata with n_h >= 2 required for variable '{variable_name}'."
            )

        total_n = sum(s.sample_size_nh for s in valid_strata)
        total_N = sum(s.population_size_Nh for s in valid_strata)

        # 1. Naive unweighted mean and exact pooled SRS variance
        naive_mean = sum(float(s.sample_size_nh) * s.sample_mean_yh for s in valid_strata) / float(
            total_n
        )
        ss_within = sum(float(s.sample_size_nh - 1) * (s.sample_std_sh**2) for s in valid_strata)
        ss_between = sum(
            float(s.sample_size_nh) * ((s.sample_mean_yh - naive_mean) ** 2) for s in valid_strata
        )
        s2_pooled = (ss_within + ss_between) / float(max(1, total_n - 1))
        fpc_total = FinitePopulationCorrection.compute(total_n, total_N)
        naive_var = fpc_total * (s2_pooled / float(total_n))
        naive_se = math.sqrt(max(0.0, naive_var))

        # 2. Stratified / Horvitz-Thompson-Hajek mean and exact stratified variance (Lohr Eq 3.2 - 3.6)
        strat_mean = 0.0
        strat_var = 0.0
        stratum_se_list: list[tuple[float, float, float]] = []

        for s in valid_strata:
            W_h = float(s.population_size_Nh) / float(total_N)
            fpc_h = FinitePopulationCorrection.compute(s.sample_size_nh, s.population_size_Nh)
            var_yh = fpc_h * ((s.sample_std_sh**2) / float(s.sample_size_nh))
            strat_mean += W_h * s.sample_mean_yh
            strat_var += (W_h**2) * var_yh
            stratum_se_list.append((W_h, s.sample_mean_yh, math.sqrt(max(0.0, var_yh))))

        strat_se = math.sqrt(max(0.0, strat_var))
        df = max(1, total_n - H)
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = strat_mean - t_crit * strat_se
        ci_upper = strat_mean + t_crit * strat_se

        # 3. Selection bias and standardized Z-bias
        sel_bias = naive_mean - strat_mean
        rel_bias_pct = (100.0 * sel_bias / abs(strat_mean)) if abs(strat_mean) > 1e-12 else 0.0
        combined_se = math.sqrt(max(1e-15, strat_var + naive_var))
        z_bias = sel_bias / combined_se

        # 4. Stratified finite-population replicate bootstrap (Lohr Chapter 9)
        rng = random.Random(seed)
        replicates: list[float] = []
        for _ in range(R):
            rep_mean = 0.0
            for W_h, mean_h, se_h in stratum_se_list:
                draw_mean_h = rng.gauss(mean_h, se_h) if se_h > 0.0 else mean_h
                rep_mean += W_h * draw_mean_h
            replicates.append(rep_mean)

        b_mean = sum(replicates) / float(R)
        b_var = sum((r - b_mean) ** 2 for r in replicates) / float(max(1, R - 1))
        b_se = math.sqrt(max(0.0, b_var))
        reps_sorted = sorted(replicates)
        idx_lo = max(0, min(R - 1, math.floor((alpha / 2.0) * R)))
        idx_hi = max(0, min(R - 1, math.ceil((1.0 - alpha / 2.0) * R) - 1))

        return SelectionBiasAuditResult(
            variable_name=variable_name,
            total_sample_size=total_n,
            total_population_size=total_N,
            naive_mean=naive_mean,
            naive_se=naive_se,
            stratified_mean=strat_mean,
            stratified_se=strat_se,
            stratified_ci_lower=ci_lower,
            stratified_ci_upper=ci_upper,
            selection_bias=sel_bias,
            relative_selection_bias_pct=rel_bias_pct,
            standardized_z_bias=z_bias,
            bootstrap_mean=b_mean,
            bootstrap_se=b_se,
            bootstrap_ci_lower=reps_sorted[idx_lo],
            bootstrap_ci_upper=reps_sorted[idx_hi],
        )

    @staticmethod
    def calibrate_regime1_platform_empirical(
        variable_name: str,
        strata_stats: Sequence[StratumSufficientStats],
        R: int = 1000,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> PlatformEmpiricalVariableCalibration:
        r"""
        Calibrates an operational variable under Regime 1 — Platform-Empirical Measure
        (\mathbb{P}_{emp}, \pi_i == 1, d_i == 1, W_h^{emp} = n_h / n) (Lohr 2022, Chapters 2, 3, & 9).

        Computes:
        1. Self-weighting empirical mean:
               \bar{y}_{emp} = \sum_{h=1}^H (n_h / n) \bar{y}_h
        2. Exact ANOVA variance decomposition (Lohr Eq 3.22):
               SSW = \sum_{h=1}^H (n_h - 1) s_h^2
               SSB = \sum_{h=1}^H n_h (\bar{y}_h - \bar{y}_{emp})^2
               s_{emp}^2 = (SSW + SSB) / (n - 1)
               \eta^2 = R_{strata}^2 = SSB / (SSW + SSB)
        3. Superpopulation SRS vs Proportional Stratified SE and Design Effect (Lohr Section 3.4.1):
               V_{SRS}(\bar{y}_{emp}) = s_{emp}^2 / n
               V_{prop}(\bar{y}_{emp}) = \sum_{h=1}^H (n_h / n)^2 (s_h^2 / n_h) = (1 / n^2) \sum_{h=1}^H n_h s_h^2
               Deff_{prop} = V_{prop}(\bar{y}_{emp}) / V_{SRS}(\bar{y}_{emp}) <= 1.0
        4. Self-weighting empirical bootstrap (R replicates) for non-parametric CIs.
        """
        valid_strata = [s for s in strata_stats if s.sample_size_nh >= 2]
        H = len(valid_strata)
        if H < 2:
            raise ValueError(
                f"At least 2 valid strata with n_h >= 2 required for Regime 1 calibration of '{variable_name}'."
            )

        total_n = sum(s.sample_size_nh for s in valid_strata)
        emp_mean = sum(float(s.sample_size_nh) * s.sample_mean_yh for s in valid_strata) / float(
            total_n
        )

        ss_within = sum(float(s.sample_size_nh - 1) * (s.sample_std_sh**2) for s in valid_strata)
        ss_between = sum(
            float(s.sample_size_nh) * ((s.sample_mean_yh - emp_mean) ** 2) for s in valid_strata
        )
        sst = ss_within + ss_between
        s2_pooled = sst / float(max(1, total_n - 1))
        s_pooled = math.sqrt(max(0.0, s2_pooled))
        eta_sq = (ss_between / sst) if sst > 1e-15 else 0.0

        var_srs = s2_pooled / float(total_n)
        se_srs = math.sqrt(max(0.0, var_srs))

        var_prop = 0.0
        stratum_boot_params: list[tuple[float, float, float]] = []
        for s in valid_strata:
            w_emp_h = float(s.sample_size_nh) / float(total_n)
            var_h = (s.sample_std_sh**2) / float(s.sample_size_nh)
            var_prop += (w_emp_h**2) * var_h
            stratum_boot_params.append((w_emp_h, s.sample_mean_yh, math.sqrt(max(0.0, var_h))))

        se_prop = math.sqrt(max(0.0, var_prop))
        deff_prop = (var_prop / var_srs) if var_srs > 1e-15 else 1.0

        df = max(1, total_n - H)
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = emp_mean - t_crit * se_prop
        ci_upper = emp_mean + t_crit * se_prop

        rng = random.Random(seed)
        replicates: list[float] = []
        for _ in range(R):
            rep_val = 0.0
            for w_h, mean_h, se_h in stratum_boot_params:
                draw_h = rng.gauss(mean_h, se_h) if se_h > 0.0 else mean_h
                rep_val += w_h * draw_h
            replicates.append(rep_val)

        b_mean = sum(replicates) / float(R)
        b_var = sum((r - b_mean) ** 2 for r in replicates) / float(max(1, R - 1))
        b_se = math.sqrt(max(0.0, b_var))
        reps_sorted = sorted(replicates)
        idx_lo = max(0, min(R - 1, math.floor((alpha / 2.0) * R)))
        idx_hi = max(0, min(R - 1, math.ceil((1.0 - alpha / 2.0) * R) - 1))

        return PlatformEmpiricalVariableCalibration(
            variable_name=variable_name,
            total_sample_size=total_n,
            strata_count=H,
            uniform_inclusion_prob=1.0,
            uniform_design_weight=1.0,
            kish_design_effect=1.0,
            empirical_mean=emp_mean,
            pooled_srs_variance=s2_pooled,
            pooled_srs_std=s_pooled,
            within_stratum_ssw=ss_within,
            between_stratum_ssb=ss_between,
            eta_squared_strata_r2=eta_sq,
            srs_superpopulation_se=se_srs,
            proportional_stratified_se=se_prop,
            proportional_design_effect=deff_prop,
            ci_lower_95=ci_lower,
            ci_upper_95=ci_upper,
            bootstrap_replicates=R,
            bootstrap_mean=b_mean,
            bootstrap_se=b_se,
            bootstrap_ci_lower=reps_sorted[idx_lo],
            bootstrap_ci_upper=reps_sorted[idx_hi],
        )

    @staticmethod
    def calibrate_empirical_base_stock(
        node_id: str,
        weekly_demand_mean: float,
        weekly_demand_std: float,
        lead_time_weeks_mean: float,
        lead_time_weeks_std: float,
        underage_cost_cu: float,
        overage_holding_cost_co: float,
        review_period_weeks: float = 1.0,
        csl_min: float = 0.85,
        csl_max: float = 0.99,
        order_cap_z: float = 1.6448536269514722,
    ) -> EmpiricalBaseStockCalibration:
        r"""
        Calibrates Regime 1 (\mathbb{P}_{emp}, \pi_i == 1) baseline inventory parameters S_0^{emp}
        using Sunil Chopra's (2019, Ch. 12 & 13) compound lead-time demand equations and
        Sachs et al.'s (2025) periodic-review order-capped base-stock formulation:
            \mu_L = \bar{L} \bar{D}
            \sigma_L = \sqrt{\bar{L} \sigma_D^2 + \bar{D}^2 \sigma_L^2}
            \mu_{R+L} = (R + \bar{L}) \bar{D}
            \sigma_{R+L} = \sqrt{(R + \bar{L}) \sigma_D^2 + \bar{D}^2 \sigma_L^2}
            CSL^* = clip(C_u / (C_u + C_o), csl_min, csl_max)
            z^* = \Phi^{-1}(CSL^*)
            ss = z^* \sigma_{R+L},   s_{ROP} = \mu_L + z^* \sigma_L,   S_0 = \mu_{R+L} + ss
            C_{cap} = R \bar{D} + z_{cap} \sigma_D \sqrt{R}
        """
        if weekly_demand_mean < 0.0 or weekly_demand_std < 0.0:
            raise ValueError("Weekly demand mean and std must be non-negative.")
        if lead_time_weeks_mean < 0.0 or lead_time_weeks_std < 0.0:
            raise ValueError("Lead time mean and std must be non-negative.")
        if review_period_weeks <= 0.0:
            raise ValueError("Review period must be strictly positive.")
        if underage_cost_cu <= 0.0 or overage_holding_cost_co <= 0.0:
            raise ValueError("Underage cost C_u and overage holding cost C_o must be > 0.")

        mu_l = lead_time_weeks_mean * weekly_demand_mean
        var_l = lead_time_weeks_mean * (weekly_demand_std**2) + (weekly_demand_mean**2) * (
            lead_time_weeks_std**2
        )
        sigma_l = math.sqrt(max(0.0, var_l))

        prot_horizon = review_period_weeks + lead_time_weeks_mean
        mu_rl = prot_horizon * weekly_demand_mean
        var_rl = prot_horizon * (weekly_demand_std**2) + (weekly_demand_mean**2) * (
            lead_time_weeks_std**2
        )
        sigma_rl = math.sqrt(max(0.0, var_rl))

        raw_csl = underage_cost_cu / (underage_cost_cu + overage_holding_cost_co)
        csl_star = min(csl_max, max(csl_min, raw_csl))
        z_star = _normal_ppf(csl_star)

        ss = z_star * sigma_rl
        s_rop = mu_l + z_star * sigma_l
        s0 = mu_rl + ss
        c_cap = (
            review_period_weeks * weekly_demand_mean
            + order_cap_z * weekly_demand_std * math.sqrt(review_period_weeks)
        )

        return EmpiricalBaseStockCalibration(
            node_id=node_id,
            weekly_demand_mean=weekly_demand_mean,
            weekly_demand_std=weekly_demand_std,
            lead_time_weeks_mean=lead_time_weeks_mean,
            lead_time_weeks_std=lead_time_weeks_std,
            review_period_weeks=review_period_weeks,
            lead_time_demand_mean=mu_l,
            lead_time_demand_std=sigma_l,
            protection_horizon_demand_mean=mu_rl,
            protection_horizon_demand_std=sigma_rl,
            underage_cost_cu=underage_cost_cu,
            overage_holding_cost_co=overage_holding_cost_co,
            critical_fractile_csl=csl_star,
            safety_factor_z=z_star,
            safety_stock_units=ss,
            reorder_point_s=s_rop,
            base_stock_level_S0=s0,
            order_cap_C=c_cap,
        )

    @staticmethod
    def compute_neyman_allocation_table(
        strata_stats: Sequence[StratumSufficientStats],
        total_sample_size: int | None = None,
    ) -> list[StratumNeymanAllocationResult]:
        r"""
        Computes the optimal Neyman allocation table across strata (Lohr 2022, Eq 3.18):
            n_h^* = n * (N_h * S_h) / sum_k (N_k * S_k)
        where:
            W_h = N_h / N,   w_h^{emp} = n_h / n
            \pi_h = n_h / N_h,   d_h = N_h / n_h,   w_h^{norm} = W_h / n_h
            representation_ratio = w_h^{emp} / W_h
        """
        valid_strata = [
            s for s in strata_stats if s.sample_size_nh >= 1 and s.population_size_Nh > 0
        ]
        if not valid_strata:
            raise ValueError("At least 1 valid stratum required for Neyman allocation.")

        total_n = (
            total_sample_size
            if total_sample_size is not None
            else sum(s.sample_size_nh for s in valid_strata)
        )
        total_N = sum(s.population_size_Nh for s in valid_strata)
        if total_n <= 0 or total_N <= 0:
            raise ValueError("Total sample size and population size must be > 0.")

        denom = sum(float(s.population_size_Nh) * max(s.sample_std_sh, 1e-6) for s in valid_strata)

        results: list[StratumNeymanAllocationResult] = []
        for s in valid_strata:
            nh = s.sample_size_nh
            Nh = s.population_size_Nh
            sh = max(s.sample_std_sh, 1e-6)
            Wh = float(Nh) / float(total_N)
            wh_emp = float(nh) / float(total_n)
            pi_h = float(nh) / float(Nh)
            dh = float(Nh) / float(nh) if nh > 0 else 0.0
            wh_norm = Wh / float(nh) if nh > 0 else 0.0
            rep_ratio = (wh_emp / Wh) if Wh > 0 else 0.0

            numerator = float(Nh) * sh
            nh_star = float(total_n) * (numerator / denom) if denom > 0 else (float(total_n) * Wh)
            alloc_share = nh_star / float(total_n) if total_n > 0 else 0.0
            delta = nh_star - float(nh)

            results.append(
                StratumNeymanAllocationResult(
                    stratum_id=s.stratum_id,
                    population_size_Nh=Nh,
                    sample_size_nh=nh,
                    target_demographic_weight_Wh=Wh,
                    empirical_sample_weight_wh=wh_emp,
                    inclusion_probability_pi_h=pi_h,
                    design_weight_dh=dh,
                    normalized_weight_wh=wh_norm,
                    representation_ratio=rep_ratio,
                    sample_std_sh=s.sample_std_sh,
                    neyman_optimal_sample_size_nh_star=nh_star,
                    neyman_allocation_share=alloc_share,
                    reallocation_delta=delta,
                )
            )

        return results

    @staticmethod
    def calibrate_regime2_counterfactual_national(
        variable_name: str,
        variable_unit: str,
        strata_stats: Sequence[StratumSufficientStats],
        R: int = 1000,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> CounterfactualRegime2VariableCalibration:
        r"""
        Calibrates an operational variable under Regime 2 — National Demographic
        Counterfactual Measure (\mathbb{P}_{HT}, \pi_h = n_h / N_h^{IBGE}, d_h = N_h / n_h,
        W_h^{IBGE} = N_h / N) (Sharon L. Lohr 2022, Chapters 3, 6, & 9; Invariant 6).

        Computes:
        1. Naive empirical sample mean:
               \bar{y}_{emp} = \sum_{h=1}^H (n_h / n) \bar{y}_h
        2. Unbiased Horvitz-Thompson / post-stratified national demographic mean (Lohr Eq 3.1 & 6.2):
               \hat{\bar{y}}_{HT} = \sum_{h=1}^H W_h^{IBGE} \bar{y}_h = \sum_{i=1}^n w_i^{norm} y_i
        3. Kish design effect penalty for unequal weighting:
               Deff_{Kish} = n \sum_{h=1}^H (W_h^{IBGE})^2 / n_h,   n_{eff} = n / Deff_{Kish}
        4. Exact stratified sampling variance under \mathbb{P}_{HT} with FPC (Lohr Eq 3.2 - 3.6):
               \hat{V}(\hat{\bar{y}}_{HT}) = \sum_{h=1}^H (1 - n_h / N_h^{IBGE}) (W_h^{IBGE})^2 (s_h^2 / n_h)
        5. Neyman optimal allocation variance & design effect (Lohr Eq 3.16 & 3.18):
               V_{Neyman} = (1 / n) (\sum_{h=1}^H W_h S_h)^2 - (1 / N) \sum_{h=1}^H W_h S_h^2
               Deff_{Neyman} = V_{Neyman} / V_{SRS}
        6. Selection bias and standardized Z-score of empirical vs national counterfactual.
        7. Stratified finite-population replicate bootstrap (R replicates) for 95% CIs.
        """
        valid_strata = [
            s for s in strata_stats if s.sample_size_nh >= 2 and s.population_size_Nh > 0
        ]
        H = len(valid_strata)
        if H < 2:
            raise ValueError(
                f"At least 2 valid strata with n_h >= 2 required for Regime 2 calibration of '{variable_name}'."
            )

        total_n = sum(s.sample_size_nh for s in valid_strata)
        total_N = sum(s.population_size_Nh for s in valid_strata)
        if total_n <= 0 or total_N <= 0:
            raise ValueError("Total sample size and population size must be > 0.")

        # 1. Naive empirical sample mean
        emp_mean = sum(float(s.sample_size_nh) * s.sample_mean_yh for s in valid_strata) / float(
            total_n
        )

        # 2. Horvitz-Thompson / Stratified mean and exact design variance
        ht_mean = 0.0
        strat_var = 0.0
        stratum_se_list: list[tuple[float, float, float]] = []
        kish_deff = 0.0
        sum_wh_sh = 0.0
        sum_wh_sh2 = 0.0

        for s in valid_strata:
            Wh = float(s.population_size_Nh) / float(total_N)
            nh = float(s.sample_size_nh)
            sh = float(s.sample_std_sh)
            fpc_h = FinitePopulationCorrection.compute(s.sample_size_nh, s.population_size_Nh)
            var_yh = fpc_h * ((sh**2) / nh)

            ht_mean += Wh * s.sample_mean_yh
            strat_var += (Wh**2) * var_yh
            stratum_se_list.append((Wh, s.sample_mean_yh, math.sqrt(max(0.0, var_yh))))

            kish_deff += (Wh**2) / (nh / float(total_n))
            sum_wh_sh += Wh * sh
            sum_wh_sh2 += Wh * (sh**2)

        strat_se = math.sqrt(max(0.0, strat_var))
        kish_deff = max(1.0, kish_deff)
        n_eff = float(total_n) / kish_deff

        df = max(1, total_n - H)
        t_crit = _student_t_ppf(1.0 - alpha / 2.0, df=df)
        ci_lower = ht_mean - t_crit * strat_se
        ci_upper = ht_mean + t_crit * strat_se

        # 3. Neyman optimal allocation variance (Lohr Eq 3.16)
        v_neyman = ((sum_wh_sh**2) / float(total_n)) - (sum_wh_sh2 / float(total_N))
        v_neyman = max(0.0, v_neyman)
        se_neyman = math.sqrt(v_neyman)

        # Pooled SRS variance for Deff_Neyman benchmark
        ss_within = sum(float(s.sample_size_nh - 1) * (s.sample_std_sh**2) for s in valid_strata)
        ss_between = sum(
            float(s.sample_size_nh) * ((s.sample_mean_yh - emp_mean) ** 2) for s in valid_strata
        )
        s2_pooled = (ss_within + ss_between) / float(max(1, total_n - 1))
        fpc_srs = FinitePopulationCorrection.compute(total_n, total_N)
        var_srs = fpc_srs * (s2_pooled / float(total_n))
        deff_neyman = (v_neyman / var_srs) if var_srs > 1e-15 else 1.0

        # 4. Selection bias
        sel_bias = emp_mean - ht_mean
        rel_bias_pct = (100.0 * sel_bias / abs(ht_mean)) if abs(ht_mean) > 1e-12 else 0.0
        z_bias = (sel_bias / strat_se) if strat_se > 1e-15 else 0.0

        # 5. Stratified finite-population replicate bootstrap (R replicates)
        rng = random.Random(seed)
        replicates: list[float] = []
        for _ in range(R):
            rep_mean = 0.0
            for Wh, mean_h, se_h in stratum_se_list:
                draw_mean_h = rng.gauss(mean_h, se_h) if se_h > 0.0 else mean_h
                rep_mean += Wh * draw_mean_h
            replicates.append(rep_mean)

        b_mean = sum(replicates) / float(R)
        b_var = sum((r - b_mean) ** 2 for r in replicates) / float(max(1, R - 1))
        b_se = math.sqrt(max(0.0, b_var))
        reps_sorted = sorted(replicates)
        idx_lo = max(0, min(R - 1, math.floor((alpha / 2.0) * R)))
        idx_hi = max(0, min(R - 1, math.ceil((1.0 - alpha / 2.0) * R) - 1))

        return CounterfactualRegime2VariableCalibration(
            variable_name=variable_name,
            variable_unit=variable_unit,
            total_sample_size=total_n,
            total_population_size=total_N,
            strata_count=H,
            kish_design_effect=kish_deff,
            kish_effective_sample_size=n_eff,
            naive_empirical_mean=emp_mean,
            horvitz_thompson_mean=ht_mean,
            stratified_design_variance=strat_var,
            stratified_standard_error=strat_se,
            ci_lower_95=ci_lower,
            ci_upper_95=ci_upper,
            neyman_optimal_variance=v_neyman,
            neyman_standard_error=se_neyman,
            neyman_design_effect=deff_neyman,
            absolute_selection_bias=sel_bias,
            relative_selection_bias_pct=rel_bias_pct,
            standardized_bias_z=z_bias,
            bootstrap_replicates=R,
            bootstrap_mean=b_mean,
            bootstrap_se=b_se,
            bootstrap_ci_lower=reps_sorted[idx_lo],
            bootstrap_ci_upper=reps_sorted[idx_hi],
        )

    def audit_clustering(
        self,
        records: Sequence[dict[str, Any]],
        value_key: str,
    ) -> dict[str, float]:
        """
        Audits ICC, average cluster size, and Design Effect (deff) in transaction records.
        """
        cluster_groups: dict[Any, list[float]] = {}
        for row in records:
            cid = row[self.cluster_key]
            val = float(row[value_key])
            if cid not in cluster_groups:
                cluster_groups[cid] = []
            cluster_groups[cid].append(val)

        clusters = [vals for vals in cluster_groups.values() if len(vals) > 0]
        icc = ClusterSampler.compute_icc(clusters)
        avg_m = sum(len(c) for c in clusters) / float(len(clusters))
        deff = 1.0 + (avg_m - 1.0) * icc

        return {
            "num_clusters": float(len(clusters)),
            "average_cluster_size": avg_m,
            "intraclass_correlation_icc": icc,
            "design_effect_deff": deff,
            "variance_inflation_factor": max(1.0, deff),
        }

    def compute_calibrated_weights(
        self,
        records: Sequence[dict[str, Any]],
        control_totals: dict[Any, float] | None = None,
    ) -> list[float]:
        """
        Generates calibrated survey weights for empirical sample records.
        """
        strata_counts: dict[Any, int] = {}
        for r in records:
            sid = r[self.strata_key]
            strata_counts[sid] = strata_counts.get(sid, 0) + 1

        base_weights = []
        for r in records:
            sid = r[self.strata_key]
            nh = strata_counts[sid]
            Nh = self.population_sizes.get(sid, nh)
            base_weights.append(float(Nh) / float(nh))

        if control_totals is not None:
            poststrata = [r[self.strata_key] for r in records]
            return WeightCalibration.poststratify(base_weights, poststrata, control_totals)

        return base_weights

    def audit_and_resample(
        self,
        records: Sequence[dict[str, Any]],
        value_key: str,
        R: int = 1000,
        statistic: str = "mean",
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> BootstrapResult:
        """
        Conducts finite population bootstrap resampling on empirical transaction records,
        de-biasing geographic and cluster skew against population control totals.
        """
        return FinitePopulationBootstrap.resample_transactions_debiased(
            records=records,
            strata_sizes=self.population_sizes,
            value_key=value_key,
            strata_key=self.strata_key,
            R=R,
            statistic=statistic,
            alpha=alpha,
            seed=seed,
        )
