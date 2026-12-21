"""
Composite Indicator Construction, Robustness Sensitivity, and Economic Value Estimation (EVE).

Grounded in:
- OECD & JRC European Commission (2008). *Handbook on Constructing Composite Indicators:
  Methodology and User Guide*. OECD Publishing.
- Greco, S., Ishizaka, A., Tasiou, M., & Torrisi, G. (2018). On the methodological framework
  of composite indices. *Social Indicators Research* (doi:10.1007/s11205-017-1832-9).
- Becker, W., Caperna, G., Del Sorbo, M., Norlen, H., Papadimitriou, E., & Saisana, M. (2022).
  COINr: An R package for developing composite indicators. *JOSS*, 7(78), 4567.
- Nagle, T. T., Muller, G., & Gruyaert, E. (2024). *The Strategy and Tactics of Pricing*
  (7th ed.). Routledge. Chapters 2, 3, 4, 5, 7.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class AHPWeightsResult:
    """Analytic Hierarchy Process (AHP) eigenvector weights and Saaty Consistency Ratio."""

    weights: FloatArray
    lambda_max: float
    consistency_index: float
    consistency_ratio: float
    is_consistent: bool  # CR < 0.1


@dataclass(frozen=True)
class CompositeAggregationResult:
    """Output of OECD/COINr composite index construction."""

    scores: FloatArray
    ranks: FloatArray
    normalized_matrix: FloatArray
    effective_correlation_ratios: FloatArray


@dataclass(frozen=True)
class EconomicValueEstimationResult:
    """Nagle, Muller, & Gruyaert (2024, Ch. 2 & 7) EVE and break-even pricing result."""

    reference_value: float
    monetary_diff_value: float
    psychological_diff_value: float
    total_economic_value: float
    recommended_price: float
    value_captured_share: float


class CompositeIndicatorBuilder:
    """
    Ten-step OECD (2008) & Greco et al. (2018) / COINr (2022) pipeline:
    Winsorisation, Min-Max / Z-score / Distance-to-Ref normalisation, PCA / BOD-DEA / AHP
    weighting, Linear vs. Geometric vs. Outranking aggregation, and effective weight audit.
    """

    # Saaty Random Index (RI) for matrix dimensions n = 1..10
    _SAATY_RI: tuple[float, ...] = (0.0, 0.0, 0.0, 0.58, 0.90, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49)

    @staticmethod
    def winsorize_columns(
        data: ArrayLike,
        lower_quantile: float = 0.025,
        upper_quantile: float = 0.975,
    ) -> FloatArray:
        """OECD Step 5.1 / COINr outlier Winsorisation along column indicators."""
        x = np.asarray(data, dtype=np.float64).copy()
        if x.ndim != 2:
            raise ValueError("data must be 2D (n_units x n_indicators).")
        lo = np.quantile(x, lower_quantile, axis=0)
        hi = np.quantile(x, upper_quantile, axis=0)
        return np.asarray(np.clip(x, lo, hi), dtype=np.float64)

    @staticmethod
    def normalize(
        data: ArrayLike,
        method: str = "minmax",
        polarity: ArrayLike | None = None,
        lower_bound: float = 0.0,
        upper_bound: float = 1.0,
    ) -> FloatArray:
        """
        Normalise raw indicator matrix (n_units x n_indicators) using OECD Table 3:
        'minmax', 'zscore', 'distance_ref', or 'rank'. Polarity +1 (benefit) or -1 (cost).
        """
        x = np.asarray(data, dtype=np.float64).copy()
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("data must be 2D with at least 2 units.")
        n_ind = x.shape[1]
        pol = (
            np.ones(n_ind, dtype=np.float64)
            if polarity is None
            else np.asarray(polarity, dtype=np.float64)
        )
        if pol.shape != (n_ind,):
            raise ValueError("polarity length must match number of indicators.")
        x = x * pol[np.newaxis, :]

        if method == "minmax":
            c_min = np.min(x, axis=0)
            c_max = np.max(x, axis=0)
            span = np.where((c_max - c_min) > 1e-12, c_max - c_min, 1.0)
            normed = lower_bound + (upper_bound - lower_bound) * (x - c_min) / span
        elif method == "zscore":
            mu = np.mean(x, axis=0)
            sd = np.std(x, axis=0, ddof=0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            normed = (x - mu) / sd
        elif method == "distance_ref":
            ref = np.max(x, axis=0)
            ref = np.where(np.abs(ref) > 1e-12, ref, 1.0)
            normed = x / ref
        elif method == "rank":
            normed = np.argsort(np.argsort(x, axis=0), axis=0).astype(np.float64) + 1.0
        else:
            raise ValueError("method must be 'minmax', 'zscore', 'distance_ref', or 'rank'.")
        return np.asarray(normed, dtype=np.float64)

    @classmethod
    def ahp_weights(cls, pairwise_matrix: ArrayLike) -> AHPWeightsResult:
        """
        Compute Analytic Hierarchy Process (AHP) eigenvector weights and Saaty Consistency Ratio
        (OECD, 2008, Sec. 6.7, pp. 96-98; target CR < 0.1).
        """
        a = np.asarray(pairwise_matrix, dtype=np.float64)
        n = a.shape[0]
        if a.ndim != 2 or a.shape[0] != a.shape[1] or n > 10:
            raise ValueError("pairwise_matrix must be square with 1 <= n <= 10.")
        eigvals, eigvecs = np.linalg.eig(a)
        max_idx = int(np.argmax(np.real(eigvals)))
        lambda_max = float(np.real(eigvals[max_idx]))
        principal_vec = np.abs(np.real(eigvecs[:, max_idx]))
        weights = principal_vec / float(np.sum(principal_vec))
        ci = (lambda_max - float(n)) / float(n - 1) if n > 1 else 0.0
        ri = cls._SAATY_RI[n]
        cr = (ci / ri) if ri > 0.0 else 0.0
        return AHPWeightsResult(
            weights=np.asarray(weights, dtype=np.float64),
            lambda_max=lambda_max,
            consistency_index=ci,
            consistency_ratio=cr,
            is_consistent=cr < 0.1,
        )

    @staticmethod
    def benefit_of_the_doubt_dea(normalized_indicators: ArrayLike) -> FloatArray:
        """
        Compute OECD (2008, Sec. 6.2-6.3 Eq. 22) DEA / Benefit-of-the-Doubt (BOD) scores in [0, 1]
        for each unit by solving its optimistic weighting LP via scipy.optimize.linprog.
        """
        y = np.asarray(normalized_indicators, dtype=np.float64)
        if np.any(y < 0.0):
            raise ValueError("BOD requires non-negative indicators.")
        n_units, _ = y.shape
        scores = np.zeros(n_units, dtype=np.float64)
        for c in range(n_units):
            res = linprog(
                c=-y[c],
                A_ub=y,
                b_ub=np.ones(n_units, dtype=np.float64),
                bounds=(0.0, None),
                method="highs",
            )
            if not res.success or res.fun is None:
                raise RuntimeError(f"BOD LP failed for unit {c}: {res.message}")
            scores[c] = float(np.clip(-float(res.fun), 0.0, 1.0))
        return scores

    @classmethod
    def aggregate(
        cls,
        normalized_indicators: ArrayLike,
        weights: ArrayLike,
        method: str = "linear",
    ) -> CompositeAggregationResult:
        """
        Aggregate normalized indicators into composite score using 'linear' (compensatory,
        OECD Eq. 31), 'geometric' (partially compensatory, p. 104), or 'outranking' (Condorcet-
        Munda net outranking score, Sec. 6.12). Also returns Paruolo et al. (2013) squared
        Pearson correlations r(X_q, Y)^2 measuring effective weight contributions.
        """
        x = np.asarray(normalized_indicators, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        if x.shape[1] != len(w) or np.any(w < 0.0):
            raise ValueError("weights must match indicator count and be non-negative.")
        w = w / float(np.sum(w))
        if method == "linear":
            scores = np.asarray(x @ w, dtype=np.float64)
        elif method == "geometric":
            if np.any(x <= 0.0):
                raise ValueError(
                    "Geometric aggregation requires strictly positive indicator values."
                )
            scores = np.asarray(np.exp(np.log(x) @ w), dtype=np.float64)
        elif method == "outranking":
            n_units = x.shape[0]
            out_mat = np.zeros((n_units, n_units), dtype=np.float64)
            for j in range(n_units):
                for k in range(n_units):
                    if j == k:
                        continue
                    pref = (x[j] > x[k]).astype(np.float64)
                    indiff = (np.isclose(x[j], x[k], atol=1e-12)).astype(np.float64) * 0.5
                    out_mat[j, k] = float(np.sum(w * (pref + indiff)))
            scores = np.asarray(np.sum(out_mat - out_mat.T, axis=1), dtype=np.float64)
        else:
            raise ValueError("method must be 'linear', 'geometric', or 'outranking'.")

        ranks = np.asarray(np.argsort(np.argsort(-scores)) + 1, dtype=np.float64)
        # Squared Pearson correlation r^2(x_q, scores) effective contribution diagnostic
        eff_r2 = np.zeros(x.shape[1], dtype=np.float64)
        s_sd = float(np.std(scores))
        if s_sd > 1e-12:
            for q in range(x.shape[1]):
                q_sd = float(np.std(x[:, q]))
                if q_sd > 1e-12:
                    corr = float(np.corrcoef(x[:, q], scores)[0, 1])
                    eff_r2[q] = corr * corr
        return CompositeAggregationResult(
            scores=scores,
            ranks=ranks,
            normalized_matrix=x,
            effective_correlation_ratios=eff_r2,
        )


class EconomicValuePricingAnalyzer:
    """
    Economic Value Estimation (EVE), price elasticity break-even analysis, and
    promotional reference-price / churn check (Nagle, Muller, & Gruyaert, 2024, Ch. 2, 5, 7).
    """

    @staticmethod
    def compute_eve_price(
        reference_price: float,
        positive_monetary_drivers: float,
        negative_monetary_drivers: float,
        psychological_diff_value: float = 0.0,
        capture_fraction: float = 0.5,
    ) -> EconomicValueEstimationResult:
        """
        Compute Nagle et al. (2024, Ch. 2 Exhibit 2-1, p. 100) Economic Value Estimation:
            Total Economic Value = Reference Value + Differentiation Value.
        Recommended price captures `capture_fraction` of net positive differentiation value.
        """
        if not 0.0 <= capture_fraction <= 1.0:
            raise ValueError("capture_fraction must lie in [0, 1].")
        mon_diff = positive_monetary_drivers - abs(negative_monetary_drivers)
        total_diff = mon_diff + psychological_diff_value
        total_eve = reference_price + total_diff
        rec_price = reference_price + capture_fraction * total_diff
        return EconomicValueEstimationResult(
            reference_value=reference_price,
            monetary_diff_value=mon_diff,
            psychological_diff_value=psychological_diff_value,
            total_economic_value=total_eve,
            recommended_price=rec_price,
            value_captured_share=capture_fraction,
        )

    @staticmethod
    def breakeven_sales_change(
        unit_price: float,
        unit_variable_cost: float,
        price_change: float,
    ) -> float:
        """
        Constant-profit break-even percentage sales change (Nagle et al., 2024, Ch. 7):
            % Delta BE Sales = - Delta P / (Contribution Margin + Delta P).
        """
        cm = unit_price - unit_variable_cost
        denom = cm + price_change
        if cm <= 0.0 or denom <= 0.0:
            raise ValueError(
                "Contribution margin and post-change margin must be strictly positive."
            )
        return -price_change / denom

    @staticmethod
    def subscription_renewal_churn_risk(
        promo_price: float,
        regular_price: float,
        loss_aversion_threshold_ratio: float = 0.25,
    ) -> tuple[float, bool]:
        """
        Evaluate Nagle et al. (2024, Ch. 5, p. 314) subscription step-up loss-aversion
        churn flag triggered by deep introductory price discounting.
        """
        if promo_price <= 0.0 or regular_price <= 0.0:
            raise ValueError("Prices must be strictly positive.")
        step_up_ratio = (regular_price - promo_price) / promo_price
        return step_up_ratio, step_up_ratio >= loss_aversion_threshold_ratio
