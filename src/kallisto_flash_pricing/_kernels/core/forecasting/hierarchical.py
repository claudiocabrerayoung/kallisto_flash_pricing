"""
Hierarchical and Grouped Time Series Reconciliation.
Extracted from:
1. Athanasopoulos & Hyndman (2018), "Forecasting: Principles and Practice" (2nd ed.), Chapter 10/11.
2. Wickramasuriya, Athanasopoulos, & Hyndman (2019), "Optimal Forecast Reconciliation for
   Hierarchical and Grouped Time Series Through Trace Minimization", JASA, 114(526), 804-819.

Implements:
- BottomUpReconciler: Bottom-Up aggregation (S * b_hat_t).
- TopDownReconciler: Top-Down disaggregation via historical proportions (S * p * y_hat_total_t).
- MinTShrinkReconciler: Minimum Trace optimal reconciliation with analytical Schäfer-Strimmer /
  Ledoit-Wolf shrinkage covariance regularization:
      W_shrink = lambda_LW * diag(W_hat_1) + (1 - lambda_LW) * W_hat_1
  and Non-Negative Quadratic Programming (NNQP) reconciled projection:
      b_tilde_t = argmin_{b >= 0} (y_hat_t - S b)^T W_shrink^{-1} (y_hat_t - S b),  y_tilde_t = S b_tilde_t
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy.optimize import minimize


class BaseReconciler(Protocol):
    """
    Protocol for reconciling forecasts across an aggregation hierarchy
    (e.g., Total National Demand -> Regional Hub Demand -> Hub x Category Demand).
    """

    def reconcile(
        self,
        base_forecasts: dict[str, np.ndarray],
        summing_matrix: np.ndarray,
    ) -> dict[str, np.ndarray]: ...


@dataclass(frozen=True)
class LedoitWolfShrinkageResult:
    """
    Diagnostic telemetry for Ledoit-Wolf / Schäfer-Strimmer shrinkage regularization
    of the 1-step-ahead hierarchical forecast error covariance matrix W_hat_1.
    """

    raw_covariance: np.ndarray
    shrunk_covariance: np.ndarray
    shrinkage_intensity: float
    raw_rank: int
    shrunk_rank: int
    raw_min_eigenvalue: float
    shrunk_min_eigenvalue: float
    shrunk_max_eigenvalue: float
    condition_number: float


@dataclass(slots=True)
class BottomUpReconciler(BaseReconciler):
    """
    Bottom-Up (BU) Hierarchical Reconciler:
        G_BU = [0_{n_b x n_a} | I_{n_b}],   y_tilde_t = S * G_BU * y_hat_t = S * b_hat_t
    """

    def reconcile_matrix(
        self,
        base_forecasts_matrix: np.ndarray,
        summing_matrix: np.ndarray,
        enforce_non_negative: bool = True,
    ) -> np.ndarray:
        """
        Reconciles a base forecast matrix Y_hat of shape (T, m) or vector (m,)
        using summing matrix S of shape (m, n_b).
        """
        s_mat = np.asarray(summing_matrix, dtype=np.float64)
        y_hat = np.asarray(base_forecasts_matrix, dtype=np.float64)
        m, n_b = s_mat.shape
        n_a = m - n_b

        if y_hat.ndim == 1:
            if y_hat.shape[0] != m:
                raise ValueError(f"Expected forecast length {m}, got {y_hat.shape[0]}")
            b_hat = y_hat[n_a:]
            if enforce_non_negative:
                b_hat = np.maximum(b_hat, 0.0)
            res_1d: np.ndarray = s_mat @ b_hat
            return res_1d

        if y_hat.shape[1] != m:
            raise ValueError(f"Expected forecast columns {m}, got {y_hat.shape[1]}")
        b_hat_mat = y_hat[:, n_a:]
        if enforce_non_negative:
            b_hat_mat = np.maximum(b_hat_mat, 0.0)
        res_2d: np.ndarray = b_hat_mat @ s_mat.T
        return res_2d

    def reconcile(
        self,
        base_forecasts: dict[str, np.ndarray],
        summing_matrix: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Dictionary-based interface preserving backward compatibility."""
        keys = list(base_forecasts.keys())
        s_mat = np.asarray(summing_matrix, dtype=np.float64)
        m, _ = s_mat.shape
        if len(keys) != m:
            return base_forecasts
        stacked = np.column_stack([np.asarray(base_forecasts[k], dtype=np.float64) for k in keys])
        reconciled = self.reconcile_matrix(stacked, s_mat)
        return {k: reconciled[:, idx] for idx, k in enumerate(keys)}


@dataclass(slots=True)
class TopDownReconciler(BaseReconciler):
    """
    Top-Down (TD) Hierarchical Reconciler using historical proportions p in R^{n_b}:
        G_TD = [p | 0_{n_b x (m - 1)}],   y_tilde_t = S * p * y_hat_{Total, t}
    """

    historical_proportions: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_bottom_history(
        cls,
        bottom_history: np.ndarray,
        bottom_keys: list[str] | tuple[str, ...] | None = None,
    ) -> TopDownReconciler:
        """
        Calibrates Top-Down historical proportions from bottom-level historical series
        B_hist of shape (T, n_b) using proportions of historical averages (PHA):
            p_j = mean(b_{:, j}) / sum_k mean(b_{:, k})
        """
        b_mat = np.asarray(bottom_history, dtype=np.float64)
        col_means = np.maximum(np.mean(b_mat, axis=0), 0.0)
        total_mean = float(np.sum(col_means))
        n_b = b_mat.shape[1]
        if total_mean <= 1e-12:
            props = np.ones(n_b, dtype=np.float64) / float(n_b)
        else:
            props = col_means / total_mean

        keys = [f"b_{j}" for j in range(n_b)] if bottom_keys is None else list(bottom_keys)
        return cls(historical_proportions={k: float(props[j]) for j, k in enumerate(keys)})

    def reconcile_matrix(
        self,
        base_forecasts_matrix: np.ndarray,
        summing_matrix: np.ndarray,
        enforce_non_negative: bool = True,
    ) -> np.ndarray:
        """
        Disaggregates the top-level forecast (index 0) down to bottom series via
        historical proportions p, then lifts to all hierarchy levels via S.
        """
        s_mat = np.asarray(summing_matrix, dtype=np.float64)
        y_hat = np.asarray(base_forecasts_matrix, dtype=np.float64)
        m, n_b = s_mat.shape

        if len(self.historical_proportions) == n_b:
            p_vec = np.array(list(self.historical_proportions.values()), dtype=np.float64)
        else:
            p_vec = np.ones(n_b, dtype=np.float64) / float(n_b)
        p_sum = float(np.sum(p_vec))
        if p_sum > 1e-12:
            p_vec = p_vec / p_sum

        if y_hat.ndim == 1:
            if y_hat.shape[0] != m:
                raise ValueError(f"Expected forecast length {m}, got {y_hat.shape[0]}")
            top_val = max(float(y_hat[0]), 0.0) if enforce_non_negative else float(y_hat[0])
            b_td = top_val * p_vec
            res_1d: np.ndarray = s_mat @ b_td
            return res_1d

        if y_hat.shape[1] != m:
            raise ValueError(f"Expected forecast columns {m}, got {y_hat.shape[1]}")
        top_series = np.maximum(y_hat[:, 0], 0.0) if enforce_non_negative else y_hat[:, 0]
        b_td_mat = np.outer(top_series, p_vec)  # shape (T, n_b)
        res_2d: np.ndarray = b_td_mat @ s_mat.T
        return res_2d

    def reconcile(
        self,
        base_forecasts: dict[str, np.ndarray],
        summing_matrix: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Dictionary-based interface preserving backward compatibility."""
        keys = list(base_forecasts.keys())
        s_mat = np.asarray(summing_matrix, dtype=np.float64)
        m, _ = s_mat.shape
        if len(keys) != m:
            return base_forecasts
        stacked = np.column_stack([np.asarray(base_forecasts[k], dtype=np.float64) for k in keys])
        reconciled = self.reconcile_matrix(stacked, s_mat)
        return {k: reconciled[:, idx] for idx, k in enumerate(keys)}


class MinTShrinkReconciler:
    """
    Minimum Trace with Analytical Ledoit-Wolf / Schäfer-Strimmer Shrinkage (MinT-Shrink)
    and Non-Negative Quadratic Programming (NNQP) Reconciler
    (Wickramasuriya, Athanasopoulos, & Hyndman 2019).

    Resolves two simultaneous pathologies in hierarchical e-commerce demand forecasting:
    1. Structural Rank Deficiency: Because the top n_a aggregated series are exact linear
       sums of the n_b bottom series (y_t = S b_t), any coherent residual covariance W_hat_1
       has rank <= min(n_b, T - 1) < m.
    2. High-Dimensional Marchenko-Pastur Eigenvalue Dispersion when m / T is O(1)
       (e.g., m = 56, T = 87 -> m / T = 0.644).

    Regularizes W_hat_1 toward the strictly positive diagonal target D = diag(W_hat_1):
        W_shrink = (1 - lambda_LW) * W_hat_1 + lambda_LW * D,   lambda_LW in (0, 1]
    and computes:
        G_MinT = (S^T W_shrink^{-1} S)^{-1} S^T W_shrink^{-1}
    When enforce_non_negative=True, solves the strictly convex box-constrained QP:
        b_tilde_t = argmin_{b >= 0} (y_hat_t - S b)^T W_shrink^{-1} (y_hat_t - S b)
        y_tilde_t = S b_tilde_t
    """

    def __init__(
        self,
        summing_matrix: np.ndarray,
        min_shrinkage: float = 1e-4,
        diag_floor: float = 1e-6,
    ) -> None:
        self.s_matrix = np.asarray(summing_matrix, dtype=np.float64)
        if self.s_matrix.ndim != 2:
            raise ValueError("Summing matrix S must be 2-dimensional.")
        self.m, self.n_b = self.s_matrix.shape
        self.n_a = self.m - self.n_b
        if self.n_a <= 0:
            raise ValueError(f"Total series m={self.m} must exceed bottom series n_b={self.n_b}.")

        rank_s = int(np.linalg.matrix_rank(self.s_matrix))
        if rank_s != self.n_b:
            raise ValueError(f"Summing matrix S is rank-deficient: rank={rank_s} != n_b={self.n_b}")

        self.min_shrinkage = float(min_shrinkage)
        self.diag_floor = float(diag_floor)

        self._shrinkage_result: LedoitWolfShrinkageResult | None = None
        self._w_shrink_inv: np.ndarray | None = None
        self._q_qp: np.ndarray | None = None  # S^T W_shrink^{-1} S in R^{n_b x n_b}
        self._s_t_w_inv: np.ndarray | None = None  # S^T W_shrink^{-1} in R^{n_b x m}
        self._g_mint: np.ndarray | None = None  # (S^T W^{-1} S)^{-1} S^T W^{-1} in R^{n_b x m}
        self._p_mint: np.ndarray | None = None  # S G_MinT in R^{m x m}

    @staticmethod
    def estimate_ledoit_wolf_diagonal_shrinkage(
        residuals: np.ndarray,
        min_shrinkage: float = 1e-4,
        diag_floor: float = 1e-6,
    ) -> LedoitWolfShrinkageResult:
        """
        Computes the analytical Schäfer-Strimmer / Ledoit-Wolf shrinkage covariance estimator
        shrinking the 1-step-ahead innovation covariance W_hat_1 toward its diagonal D = diag(W_hat_1)
        (Wickramasuriya et al. 2019, Section 2.4.4).

        Args:
            residuals: Matrix E of causal 1-step-ahead forecast errors of shape (T_eff, m).
            min_shrinkage: Lower bound on shrinkage intensity lambda_LW to guarantee strict PD.
            diag_floor: Minimum floor for diagonal error variances.

        Returns:
            LedoitWolfShrinkageResult containing W_hat_1, W_shrink, lambda_LW, and spectral metrics.
        """
        e_mat = np.asarray(residuals, dtype=np.float64)
        if e_mat.ndim != 2:
            raise ValueError("Residuals matrix must be 2-dimensional of shape (T_eff, m).")
        t_eff, _m = e_mat.shape
        if t_eff < 3:
            raise ValueError(f"At least 3 residual observations required, got {t_eff}.")

        # Mean-center residuals to compute unbiased sample covariance
        e_centered = e_mat - np.mean(e_mat, axis=0, keepdims=True)
        w_raw = (e_centered.T @ e_centered) / float(t_eff - 1)
        w_raw = 0.5 * (w_raw + w_raw.T)

        # Diagonal variance target D = diag(max(W_hat_{1, ii}, diag_floor))
        diag_vars = np.maximum(np.diag(w_raw), diag_floor)
        d_target = np.diag(diag_vars)

        # Standardize innovations x_{t, i} = e_{t, i} / sqrt(W_hat_{1, ii})
        std_devs = np.sqrt(diag_vars)
        x_std = e_centered / std_devs[np.newaxis, :]  # shape (T_eff, m)

        # Sample correlation matrix R = (1 / (T_eff - 1)) X^T X
        r_corr = (x_std.T @ x_std) / float(t_eff - 1)
        np.fill_diagonal(r_corr, 1.0)

        # Analytical Schäfer-Strimmer (2005) / Wickramasuriya et al. (2019) variance of correlations:
        # Let w_{t, ij} = x_{t, i} x_{t, j}, w_bar_{ij} = (1 / T_eff) sum_t w_{t, ij}
        # Var_hat(r_{ij}) = [T_eff / (T_eff - 1)^3] sum_t (w_{t, ij} - w_bar_{ij})^2
        # Using vectorized matrix algebra:
        # sum_t (x_{t,i} x_{t,j} - w_bar_{ij})^2 = sum_t x_{t,i}^2 x_{t,j}^2 - T_eff * w_bar_{ij}^2
        x_sq = x_std**2
        sum_w_sq = x_sq.T @ x_sq  # shape (m, m), entry (i,j) is sum_t x_{t,i}^2 x_{t,j}^2
        w_bar = (x_std.T @ x_std) / float(t_eff)
        sum_centered_sq = np.maximum(sum_w_sq - float(t_eff) * (w_bar**2), 0.0)
        var_r = (float(t_eff) / float((t_eff - 1) ** 3)) * sum_centered_sq

        # Zero out diagonal elements (only off-diagonal correlations are shrunk toward 0)
        np.fill_diagonal(var_r, 0.0)
        r_off_sq = r_corr**2
        np.fill_diagonal(r_off_sq, 0.0)

        numerator = float(np.sum(var_r))
        denominator = float(np.sum(r_off_sq))

        if denominator <= 1e-15:
            lambda_lw = 1.0
        else:
            lambda_lw = float(np.clip(numerator / denominator, min_shrinkage, 1.0))

        w_shrink = (1.0 - lambda_lw) * w_raw + lambda_lw * d_target
        w_shrink = 0.5 * (w_shrink + w_shrink.T)

        raw_eigvals = np.linalg.eigvalsh(w_raw)
        shrunk_eigvals = np.linalg.eigvalsh(w_shrink)

        raw_rank = int(np.sum(raw_eigvals > 1e-9 * float(np.max(raw_eigvals))))
        shrunk_rank = int(np.sum(shrunk_eigvals > 1e-9 * float(np.max(shrunk_eigvals))))
        raw_min_eig = float(np.min(raw_eigvals))
        shrunk_min_eig = float(np.min(shrunk_eigvals))
        shrunk_max_eig = float(np.max(shrunk_eigvals))
        cond_num = float(shrunk_max_eig / max(shrunk_min_eig, 1e-15))

        return LedoitWolfShrinkageResult(
            raw_covariance=w_raw,
            shrunk_covariance=w_shrink,
            shrinkage_intensity=lambda_lw,
            raw_rank=raw_rank,
            shrunk_rank=shrunk_rank,
            raw_min_eigenvalue=raw_min_eig,
            shrunk_min_eigenvalue=shrunk_min_eig,
            shrunk_max_eigenvalue=shrunk_max_eig,
            condition_number=cond_num,
        )

    def fit(self, causal_residuals: np.ndarray) -> LedoitWolfShrinkageResult:
        """
        Fits the MinT-Shrink reconciliation operators (W_shrink, G_MinT, P_MinT)
        from causal 1-step-ahead forecast errors E in R^{T_eff x m}.
        """
        e_mat = np.asarray(causal_residuals, dtype=np.float64)
        if e_mat.ndim != 2 or e_mat.shape[1] != self.m:
            raise ValueError(
                f"Expected causal_residuals shape (T_eff, {self.m}), got {e_mat.shape}."
            )

        res = self.estimate_ledoit_wolf_diagonal_shrinkage(
            residuals=e_mat,
            min_shrinkage=self.min_shrinkage,
            diag_floor=self.diag_floor,
        )
        self._shrinkage_result = res

        # Solve W_shrink^{-1} and W_shrink^{-1} S via linear solver
        eye_m = np.eye(self.m, dtype=np.float64)
        w_inv = np.linalg.solve(res.shrunk_covariance, eye_m)
        w_inv = 0.5 * (w_inv + w_inv.T)
        self._w_shrink_inv = w_inv

        s_t_w_inv = self.s_matrix.T @ w_inv  # shape (n_b, m)
        q_qp = s_t_w_inv @ self.s_matrix  # shape (n_b, n_b)
        q_qp = 0.5 * (q_qp + q_qp.T)

        self._s_t_w_inv = s_t_w_inv
        self._q_qp = q_qp
        self._g_mint = np.linalg.solve(q_qp, s_t_w_inv)  # shape (n_b, m)
        self._p_mint = self.s_matrix @ self._g_mint  # shape (m, m)

        return res

    @property
    def shrinkage_result(self) -> LedoitWolfShrinkageResult:
        if self._shrinkage_result is None:
            raise RuntimeError(
                "MinTShrinkReconciler must be fitted before accessing shrinkage_result."
            )
        return self._shrinkage_result

    @property
    def g_matrix(self) -> np.ndarray:
        if self._g_mint is None:
            raise RuntimeError("MinTShrinkReconciler must be fitted before accessing g_matrix.")
        return self._g_mint

    @property
    def p_matrix(self) -> np.ndarray:
        if self._p_mint is None:
            raise RuntimeError("MinTShrinkReconciler must be fitted before accessing p_matrix.")
        return self._p_mint

    def reconcile_vector(
        self,
        base_forecast: np.ndarray,
        enforce_non_negative: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """
        Reconciles a single base forecast vector y_hat in R^m into (y_tilde, b_tilde, num_negatives_rescued).

        If enforce_non_negative=True and the unconstrained bottom-level projection
        b_unc = G_MinT * y_hat contains any negative entry, solves the strictly convex
        Non-Negative Quadratic Program (NNQP):
            b_tilde = argmin_{b >= 0} 0.5 * b^T Q b - c^T b
        where Q = S^T W_shrink^{-1} S and c = S^T W_shrink^{-1} y_hat.
        """
        if self._g_mint is None or self._q_qp is None or self._s_t_w_inv is None:
            raise RuntimeError(
                "MinTShrinkReconciler must be fitted before calling reconcile_vector."
            )

        y_hat = np.asarray(base_forecast, dtype=np.float64)
        if y_hat.shape != (self.m,):
            raise ValueError(f"Expected base_forecast shape ({self.m},), got {y_hat.shape}.")

        b_unc: np.ndarray = self._g_mint @ y_hat
        neg_count = int(np.sum(b_unc < -1e-12))

        if not enforce_non_negative or neg_count == 0:
            b_clean = np.maximum(b_unc, 0.0) if enforce_non_negative else b_unc
            y_tilde: np.ndarray = self.s_matrix @ b_clean
            return y_tilde, b_clean, neg_count

        # Solve strictly convex box-constrained QP: min_{b >= 0} 0.5 b^T Q b - c^T b
        q_mat = self._q_qp
        c_vec = self._s_t_w_inv @ y_hat
        b0 = np.maximum(b_unc, 0.0)

        def qp_obj_and_grad(b: np.ndarray) -> tuple[float, np.ndarray]:
            qb = q_mat @ b
            grad = qb - c_vec
            obj = 0.5 * float(np.dot(b, qb)) - float(np.dot(c_vec, b))
            return obj, grad

        bounds = [(0.0, None)] * self.n_b
        opt_res = minimize(
            qp_obj_and_grad,
            x0=b0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-14, "gtol": 1e-12, "maxiter": 500},
        )
        b_opt = np.maximum(np.asarray(opt_res.x, dtype=np.float64), 0.0)
        y_tilde_nnqp: np.ndarray = self.s_matrix @ b_opt
        return y_tilde_nnqp, b_opt, neg_count

    def reconcile_matrix(
        self,
        base_forecasts_matrix: np.ndarray,
        enforce_non_negative: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """
        Reconciles a matrix of base forecasts Y_hat of shape (T, m).
        Returns (Y_tilde of shape (T, m), B_tilde of shape (T, n_b), total_negatives_rescued).
        """
        y_mat = np.asarray(base_forecasts_matrix, dtype=np.float64)
        if y_mat.ndim == 1:
            return self.reconcile_vector(y_mat, enforce_non_negative=enforce_non_negative)
        if y_mat.ndim != 2 or y_mat.shape[1] != self.m:
            raise ValueError(f"Expected Y_hat shape (T, {self.m}), got {y_mat.shape}.")

        t_steps = y_mat.shape[0]
        y_tilde_mat = np.zeros((t_steps, self.m), dtype=np.float64)
        b_tilde_mat = np.zeros((t_steps, self.n_b), dtype=np.float64)
        total_rescued = 0

        for t_idx in range(t_steps):
            y_t, b_t, n_neg = self.reconcile_vector(
                y_mat[t_idx],
                enforce_non_negative=enforce_non_negative,
            )
            y_tilde_mat[t_idx] = y_t
            b_tilde_mat[t_idx] = b_t
            total_rescued += n_neg

        return y_tilde_mat, b_tilde_mat, total_rescued

    def reconcile(
        self,
        base_forecasts: dict[str, np.ndarray],
        summing_matrix: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Dictionary-based BaseReconciler interface."""
        keys = list(base_forecasts.keys())
        if len(keys) != self.m:
            return base_forecasts
        stacked = np.column_stack([np.asarray(base_forecasts[k], dtype=np.float64) for k in keys])
        y_tilde, _, _ = self.reconcile_matrix(stacked, enforce_non_negative=True)
        return {k: y_tilde[:, idx] for idx, k in enumerate(keys)}
