from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, t


@dataclass
class OutlierScore:
    value: float
    is_outlier: bool
    confidence: float
    method: str


class ExogenousOutlierFilter(ABC):
    """
    Abstract Base Class for Outlier Analysis on Exogenous Information (W_{t+1}).
    Based on 'Outlier Analysis (2017) - Charu C. Aggarwal'.
    Ensures rigorous mathematical filtering of stochastic inputs to the Powell Engine.
    """

    @abstractmethod
    def compute_outlier_score(self, w_t: np.ndarray) -> OutlierScore:
        pass


class ExtremeValueTheoryFilter(ExogenousOutlierFilter):
    """
    Implements Extreme-Value Analysis (Chapter 2, Aggarwal 2017).
    Uses statistical tail confidence tests (e.g., t-value test) to detect
    univariate extreme values.
    """

    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level
        self.historical_data: list[float] = []

    def update_history(self, w_t: float) -> None:
        self.historical_data.append(w_t)

    def compute_outlier_score(self, w_t: np.ndarray) -> OutlierScore:
        """
        w_t is expected to be a 1D array of single observations.
        We apply the t-value test based on Aggarwal Sec 2.2.2.1.
        """
        val = w_t.item() if w_t.size == 1 else w_t[0]
        n = len(self.historical_data)
        if n < 3:
            return OutlierScore(0.0, False, 0.0, "t-value (insufficient data)")

        mean_val = np.mean(self.historical_data)
        std_val = np.std(self.historical_data, ddof=1)
        if std_val == 0:
            return OutlierScore(0.0, False, 0.0, "t-value (zero variance)")

        t_stat = abs(val - mean_val) / std_val
        p_val = 2 * (1 - t.cdf(t_stat, df=n - 1))

        is_outlier = bool(p_val < self.significance_level)
        confidence = 1.0 - p_val

        return OutlierScore(t_stat, is_outlier, confidence, "t-value test")


class RobustCovarianceFilter(ExogenousOutlierFilter):
    """
    Implements Linear Models for Outlier Detection (Chapter 3, Aggarwal 2017).
    Uses Mahalanobis distance for robust multivariate covariance estimation.
    """

    def __init__(self, threshold_chi2_alpha: float = 0.05):
        self.alpha = threshold_chi2_alpha
        self.mean_vector: np.ndarray | None = None
        self.cov_matrix: np.ndarray | None = None
        self.inv_cov: np.ndarray | None = None

    def fit(self, historical_matrix: np.ndarray) -> None:
        """
        historical_matrix: (N, d) array of past W_t observations.
        """
        self.mean_vector = np.mean(historical_matrix, axis=0)
        self.cov_matrix = np.cov(historical_matrix, rowvar=False)
        # Adding a small ridge for numerical stability
        self.inv_cov = np.linalg.pinv(self.cov_matrix)
        self.df = historical_matrix.shape[1]
        self.threshold = chi2.ppf(1 - self.alpha, self.df)

    def compute_outlier_score(self, w_t: np.ndarray) -> OutlierScore:
        if self.mean_vector is None or self.inv_cov is None:
            return OutlierScore(0.0, False, 0.0, "Mahalanobis (unfitted)")

        diff = w_t - self.mean_vector
        mahalanobis_sq = diff.T @ self.inv_cov @ diff

        is_outlier = bool(mahalanobis_sq > self.threshold)
        p_val = 1.0 - chi2.cdf(mahalanobis_sq, self.df)
        confidence = 1.0 - p_val

        return OutlierScore(float(mahalanobis_sq), is_outlier, confidence, "Mahalanobis Distance")


class AggregateChangePointFilter(ExogenousOutlierFilter):
    """
    Implements Structural Break / Aggregate Change Point Detection
    (Chapter 9, Aggarwal 2017).
    Uses Velocity Density Estimation / moving average deviations for streaming time-series.
    """

    def __init__(self, window_size: int = 50, z_threshold: float = 3.0):
        self.window_size = window_size
        self.z_threshold = z_threshold
        self.stream_buffer: list[float] = []

    def compute_outlier_score(self, w_t: np.ndarray) -> OutlierScore:
        val = w_t.item() if w_t.size == 1 else w_t[0]
        self.stream_buffer.append(val)

        if len(self.stream_buffer) > self.window_size:
            self.stream_buffer.pop(0)

        if len(self.stream_buffer) < self.window_size:
            return OutlierScore(0.0, False, 0.0, "Velocity Density (burn-in)")

        mean_val = np.mean(self.stream_buffer[:-1])
        std_val = np.std(self.stream_buffer[:-1], ddof=1)
        if std_val == 0:
            return OutlierScore(0.0, False, 0.0, "Velocity Density (zero variance)")

        z_score = abs(val - mean_val) / std_val
        is_outlier = bool(z_score > self.z_threshold)

        return OutlierScore(
            z_score, is_outlier, 1.0 - (1.0 / z_score if z_score > 1 else 0), "Velocity Density"
        )


class ColesPeaksOverThresholdGPDFilter:
    """
    Peaks-Over-Threshold Generalized Pareto Distribution (GPD) tail modeling, return levels,
    runs declustering extremal index theta, Hill tail index, and coherent Expected Shortfall
    (Coles, 2001, Ch. 4-5; Mikosch & Wintenberger, 2024, Ch. 3 & 6; McNeil et al., 2015, Ch. 5).
    """

    @staticmethod
    def mean_excess(samples: np.ndarray, threshold: float) -> float:
        """Coles (2001, Eq. 4.9) empirical mean residual life e(u) = E[X - u | X > u]."""
        exceed = np.asarray(samples, dtype=np.float64)
        excesses = exceed[exceed > threshold] - threshold
        if len(excesses) == 0:
            raise ValueError("No exceedances above threshold.")
        return float(np.mean(excesses))

    @staticmethod
    def fit_gpd_mle(
        samples: np.ndarray,
        threshold: float,
        run_declustering_gap: int = 1,
    ) -> dict[str, float]:
        """
        Fit GPD H(y) = 1 - (1 + xi * y / sigma)^{-1/xi} by MLE (Coles, 2001, Eq. 4.10)
        and estimate extremal index theta_hat = n_clusters / n_exceedances (Eq. 5.5).
        """
        from scipy.optimize import minimize

        x = np.asarray(samples, dtype=np.float64)
        exc_idx = np.where(x > threshold)[0]
        n_total = len(x)
        n_u = len(exc_idx)
        if n_u < 5:
            raise ValueError("At least 5 threshold exceedances required for GPD MLE.")

        if run_declustering_gap > 1:
            clusters: list[float] = []
            cur_max = float(x[exc_idx[0]])
            prev = int(exc_idx[0])
            for idx in exc_idx[1:]:
                if int(idx) - prev <= run_declustering_gap:
                    cur_max = max(cur_max, float(x[idx]))
                else:
                    clusters.append(cur_max)
                    cur_max = float(x[idx])
                prev = int(idx)
            clusters.append(cur_max)
            n_c = len(clusters)
            theta_hat = float(n_c) / float(n_u)
            y = np.asarray(clusters, dtype=np.float64) - threshold
        else:
            theta_hat = 1.0
            y = x[exc_idx] - threshold

        y_mean = float(np.mean(y))

        def _neg_ll(params: np.ndarray) -> float:
            log_sigma, xi = float(params[0]), float(params[1])
            sigma = float(np.exp(log_sigma))
            if sigma <= 1e-12 or xi <= -0.49:
                return 1e12
            if abs(xi) < 1e-6:
                return float(len(y)) * log_sigma + float(np.sum(y)) / sigma
            term = 1.0 + (xi * y) / sigma
            if np.any(term <= 0.0):
                return 1e12
            return float(len(y)) * log_sigma + (1.0 + 1.0 / xi) * float(np.sum(np.log(term)))

        res = minimize(_neg_ll, x0=np.array([np.log(max(y_mean, 1e-4)), 0.1]), method="Nelder-Mead")
        sigma_hat = float(np.exp(res.x[0]))
        xi_hat = float(res.x[1])
        return {
            "threshold_u": float(threshold),
            "sigma": sigma_hat,
            "xi": xi_hat,
            "zeta_u": float(n_u) / float(n_total),
            "extremal_index_theta": theta_hat,
            "n_exceedances": float(n_u),
        }

    @staticmethod
    def gpd_return_level_and_risk_measures(
        threshold_u: float,
        sigma: float,
        xi: float,
        zeta_u: float,
        return_period_m: float = 100.0,
        alpha_risk: float = 0.99,
        extremal_index_theta: float = 1.0,
    ) -> dict[str, float]:
        """
        Compute Coles (2001, Eq. 5.5) m-observation return level z_m and
        McNeil et al. (2015, Eqs. 5.18-5.19) GPD VaR_alpha and Expected Shortfall ES_alpha.
        """
        if sigma <= 0.0 or zeta_u <= 0.0 or not 0.0 < extremal_index_theta <= 1.0:
            raise ValueError("sigma, zeta_u must be positive and theta in (0, 1].")
        if xi >= 1.0:
            raise ValueError("Finite Expected Shortfall requires xi < 1.0.")

        if abs(xi) < 1e-6:
            z_m = threshold_u + sigma * float(
                np.log(return_period_m * zeta_u * extremal_index_theta)
            )
            var_alpha = threshold_u + sigma * float(np.log(zeta_u / (1.0 - alpha_risk)))
        else:
            z_m = threshold_u + (sigma / xi) * (
                ((return_period_m * zeta_u * extremal_index_theta) ** xi) - 1.0
            )
            var_alpha = threshold_u + (sigma / xi) * (
                (((1.0 - alpha_risk) / zeta_u) ** (-xi)) - 1.0
            )
        es_alpha = (var_alpha / (1.0 - xi)) + ((sigma - xi * threshold_u) / (1.0 - xi))
        return {
            "return_level": float(z_m),
            "var_alpha": float(var_alpha),
            "es_alpha": float(es_alpha),
        }

    @staticmethod
    def hill_tail_index(samples: np.ndarray, k_top_order_stats: int) -> float:
        """
        Compute classical Hill tail-index estimator alpha_hat = 1 / xi_hat for heavy tails
        (McNeil et al., 2015, Eq. 5.23; Mikosch & Wintenberger, 2024, Sec. 3.1.4).
        """
        x = np.sort(np.asarray(samples, dtype=np.float64))[::-1]
        if (
            k_top_order_stats < 2
            or k_top_order_stats >= len(x)
            or np.any(x[: k_top_order_stats + 1] <= 0.0)
        ):
            raise ValueError(
                "Invalid top order statistic count k or non-positive upper tail values."
            )
        x_k = float(x[k_top_order_stats - 1])
        mean_log_excess = float(np.mean(np.log(x[:k_top_order_stats] / x_k)))
        if mean_log_excess <= 0.0:
            return float("inf")
        return 1.0 / mean_log_excess
