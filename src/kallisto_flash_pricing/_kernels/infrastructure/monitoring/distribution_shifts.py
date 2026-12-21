"""
Data Distribution Shift Detection.
Extracted from Chip Huyen, "Designing Machine Learning Systems" (2022) - Chapter 8.
"""

from dataclasses import dataclass

import numpy as np
import scipy.stats as st


@dataclass(slots=True)
class ShiftDetector:
    """
    Detects Covariate Shift, Label Shift, and Concept Drift using two-sample statistical tests.
    """

    p_value_threshold: float = 0.05

    def detect_covariate_shift(
        self, source_features: np.ndarray, target_features: np.ndarray
    ) -> bool:
        """
        Tests if P(X_source) != P(X_target) using the Kolmogorov-Smirnov test (for continuous 1D data).
        In production, this is applied to individual state variables S_t.
        """
        statistic, p_value = st.ks_2samp(source_features, target_features)  # noqa: RUF059
        return bool(p_value < self.p_value_threshold)

    def detect_label_shift(self, source_labels: np.ndarray, target_labels: np.ndarray) -> bool:
        """
        Tests if P(Y_source) != P(Y_target).
        """
        statistic, p_value = st.ks_2samp(source_labels, target_labels)  # noqa: RUF059
        return bool(p_value < self.p_value_threshold)


@dataclass(slots=True)
class WassersteinOptimalTransportMonitor:
    """
    Wasserstein / Entropic Optimal Transport distribution-shift monitor with Sinkhorn
    scaling, debiased Sinkhorn divergence S_epsilon, and permutation two-sample test
    (Peyre & Cuturi, 2019/2020, Ch. 2, 4, 8; Chewi et al., 2024, Ch. 2 & 4;
    Ramdas, Trillos, & Cuturi, 2017, Sec. 3-4).
    """

    epsilon: float = 0.1
    n_sinkhorn_iters: int = 100
    n_permutations: int = 200
    p_value_threshold: float = 0.05

    @staticmethod
    def wasserstein_1d(source: np.ndarray, target: np.ndarray, p: int = 1) -> float:
        """
        Exact 1D p-Wasserstein distance via empirical quantile L_p coupling
        (Ramdas, Trillos, & Cuturi, 2017, Prop. 1 Eq. 11; Peyre & Cuturi, 2019, Sec. 2.6):
            W_p^p(P_n, Q_m) = integral_0^1 |F_n^{-1}(t) - G_m^{-1}(t)|^p dt.
        """
        x = np.sort(np.asarray(source, dtype=np.float64).ravel())
        y = np.sort(np.asarray(target, dtype=np.float64).ravel())
        if len(x) == 0 or len(y) == 0 or p < 1:
            raise ValueError("Samples must be non-empty and p >= 1.")
        if p == 1:
            return float(st.wasserstein_distance(x, y))
        grid = np.linspace(0.0, 1.0, max(len(x), len(y)) * 4 + 1)[1:-1]
        qx = np.quantile(x, grid)
        qy = np.quantile(y, grid)
        return float((np.mean(np.abs(qx - qy) ** p)) ** (1.0 / float(p)))

    def _entropic_ot_cost(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Solve entropic OT via Sinkhorn scaling (Peyre & Cuturi, 2019, Eq. 4.15) with
        squared Euclidean ground cost c(x, y) = ||x - y||_2^2 and uniform marginals.
        """
        x_2d = np.atleast_2d(x) if x.ndim > 1 else x[:, np.newaxis]
        y_2d = np.atleast_2d(y) if y.ndim > 1 else y[:, np.newaxis]
        n, m = x_2d.shape[0], y_2d.shape[0]
        diff = x_2d[:, np.newaxis, :] - y_2d[np.newaxis, :, :]
        c_mat = np.sum(diff * diff, axis=2)
        scale = max(float(np.mean(c_mat)), 1e-12)
        c_norm = c_mat / scale
        k_mat = np.exp(-c_norm / max(self.epsilon, 1e-4))
        a = np.full(n, 1.0 / float(n), dtype=np.float64)
        b = np.full(m, 1.0 / float(m), dtype=np.float64)
        u = np.ones(n, dtype=np.float64)
        v = np.ones(m, dtype=np.float64)
        for _ in range(self.n_sinkhorn_iters):
            u = a / np.maximum(k_mat @ v, 1e-300)
            v = b / np.maximum(k_mat.T @ u, 1e-300)
        plan = (u[:, np.newaxis] * k_mat) * v[np.newaxis, :]
        # Debiased Sinkhorn formula uses full primal regularized cost <P, C> + eps * KL(P | a x b)
        kl = float(
            np.sum(plan * np.log(np.maximum(plan, 1e-300) / (a[:, np.newaxis] * b[np.newaxis, :])))
        )
        return float(np.sum(plan * c_mat) + self.epsilon * scale * kl)

    def debiased_sinkhorn_divergence(self, source: np.ndarray, target: np.ndarray) -> float:
        """
        Compute debiased positive Sinkhorn divergence (Peyre & Cuturi, 2019, Sec. 8.5;
        Chewi et al., 2024, Sec. 4.5, p. 130):
            S_eps(alpha, beta) = OT_eps(alpha, beta) - 0.5 * OT_eps(alpha, alpha) - 0.5 * OT_eps(beta, beta).
        Achieves O(n^{-1/2}) parametric sample rate independent of dimension d.
        """
        x = np.asarray(source, dtype=np.float64)
        y = np.asarray(target, dtype=np.float64)
        ot_xy = self._entropic_ot_cost(x, y)
        ot_xx = self._entropic_ot_cost(x, x)
        ot_yy = self._entropic_ot_cost(y, y)
        return max(0.0, ot_xy - 0.5 * (ot_xx + ot_yy))

    def detect_shift_permutation_test(
        self,
        source: np.ndarray,
        target: np.ndarray,
        seed: int = 42,
    ) -> tuple[float, float, bool]:
        """
        Two-sample nonparametric Wasserstein/Sinkhorn permutation test
        (Ramdas, Trillos, & Cuturi, 2017, Sec. 4.2, p. 8).
        Returns (observed_sinkhorn_divergence, p_value, shift_detected).
        """
        x = np.asarray(source, dtype=np.float64)
        y = np.asarray(target, dtype=np.float64)
        obs = self.debiased_sinkhorn_divergence(x, y)
        pooled = np.concatenate([x, y], axis=0)
        n_x = x.shape[0]
        rng = np.random.default_rng(seed)
        exceed = 0
        for _ in range(self.n_permutations):
            perm = rng.permutation(pooled.shape[0])
            x_p = pooled[perm[:n_x]]
            y_p = pooled[perm[n_x:]]
            stat_p = self.debiased_sinkhorn_divergence(x_p, y_p)
            if stat_p >= obs - 1e-12:
                exceed += 1
        p_val = float(exceed + 1) / float(self.n_permutations + 1)
        return obs, p_val, p_val < self.p_value_threshold
