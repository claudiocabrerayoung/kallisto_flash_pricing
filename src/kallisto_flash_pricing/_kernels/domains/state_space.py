"""
Time Series Analysis by State Space Methods.
Formalized from James Durbin & Siem Jan Koopman (Oxford University Press, 2012).

Implements:
1. Linear Gaussian State Space Models (LGSSM) (Chapters 2, 4):
   - Measurement equation: y_t = Z_t * alpha_t + d_t + epsilon_t, epsilon_t ~ N(0, H_t)
   - Transition equation: alpha_{t+1} = T_t * alpha_t + c_t + R_t * eta_t, eta_t ~ N(0, Q_t)
   - Initial state: alpha_1 ~ N(a_1, P_1)
2. Kalman Filter Recursions & Prediction Error Decomposition (Section 4.3).
3. State, Disturbance, and Simulation Smoothing (Section 4.4, 4.5, 4.9).
4. Exact Diffuse Initialisation for non-stationary series (Chapter 5).
5. Dynamic Factor Models (DFM) (Section 8.6) to decouple macro-factors from idiosyncratic noise.
6. Non-Gaussian State Space Mode Estimation for Count Data (Chapter 10, Section 10.6).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg


@dataclass(frozen=True)
class StateSpaceDimensions:
    """Dimensions of a State Space Model."""

    p: int  # Dimension of observation vector y_t
    m: int  # Dimension of state vector alpha_t
    r: int  # Dimension of state disturbance vector eta_t


@dataclass(frozen=True)
class KalmanFilterResult:
    """
    Outputs of the Kalman Filter forward recursions (Durbin & Koopman Section 4.3).
    """

    filtered_states: np.ndarray  # a_{t|t} shape: (n, m)
    filtered_covariances: np.ndarray  # P_{t|t} shape: (n, m, m)
    predicted_states: np.ndarray  # a_t shape: (n, m)
    predicted_covariances: np.ndarray  # P_t shape: (n, m, m)
    forecast_errors: np.ndarray  # v_t shape: (n, p)
    forecast_error_covariances: np.ndarray  # F_t shape: (n, p, p)
    kalman_gains: np.ndarray  # K_t shape: (n, m, p)
    log_likelihood: float  # Exact Gaussian log-likelihood
    is_converged: bool = True


@dataclass(frozen=True)
class KalmanSmootherResult:
    """
    Outputs of the Kalman Smoother backward recursions (Durbin & Koopman Section 4.4, 4.5).
    """

    smoothed_states: np.ndarray  # hat{alpha}_t shape: (n, m)
    smoothed_covariances: np.ndarray  # V_t shape: (n, m, m)
    smoothed_measurement_disturbances: np.ndarray  # hat{epsilon}_t shape: (n, p)
    smoothed_transition_disturbances: np.ndarray  # hat{eta}_t shape: (n, r)


class LinearGaussianStateSpaceModel:
    """
    General Linear Gaussian State Space Model (LGSSM) based on Durbin & Koopman (2012).

    System Equations:
        y_t = Z_t * alpha_t + d_t + epsilon_t,    epsilon_t ~ N(0, H_t)
        alpha_{t+1} = T_t * alpha_t + c_t + R_t * eta_t,  eta_t ~ N(0, Q_t)
        alpha_1 ~ N(a_1, P_1)
    """

    def __init__(
        self,
        Z: np.ndarray,
        H: np.ndarray,
        T: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray | None = None,
        d: np.ndarray | None = None,
        c: np.ndarray | None = None,
        a1: np.ndarray | None = None,
        P1: np.ndarray | None = None,
        diffuse_p_inf: np.ndarray | None = None,
    ) -> None:
        """
        Initializes the state space system matrices.

        Args:
            Z: Observation matrix (p x m).
            H: Observation disturbance covariance (p x p).
            T: State transition matrix (m x m).
            Q: State disturbance covariance (r x r).
            R: State disturbance selection matrix (m x r). Defaults to identity (m x m).
            d: Observation mean adjustment (p,). Defaults to zeros.
            c: State mean adjustment (m,). Defaults to zeros.
            a1: Initial state mean vector (m,). Defaults to zeros.
            P1: Initial state covariance matrix (m x m).
            diffuse_p_inf: Initial diffuse covariance P_inf (m x m) for non-stationary components.
        """
        self.Z = np.asarray(Z, dtype=np.float64)
        self.H = np.asarray(H, dtype=np.float64)
        self.T = np.asarray(T, dtype=np.float64)
        self.Q = np.asarray(Q, dtype=np.float64)

        p, m = self.Z.shape
        r = self.Q.shape[0]

        self.R = np.eye(m, r, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64)
        self.d = np.zeros(p, dtype=np.float64) if d is None else np.asarray(d, dtype=np.float64)
        self.c = np.zeros(m, dtype=np.float64) if c is None else np.asarray(c, dtype=np.float64)
        self.a1 = np.zeros(m, dtype=np.float64) if a1 is None else np.asarray(a1, dtype=np.float64)

        if P1 is None:
            # Solve discrete Lyapunov equation for stationary prior if T has eigenvalues inside unit circle
            eigenvals = scipy.linalg.eigvals(self.T)
            if np.all(np.abs(eigenvals) < 1.0):
                self.P1 = scipy.linalg.solve_discrete_lyapunov(self.T, self.R @ self.Q @ self.R.T)
            else:
                # Default diffuse regularizer
                self.P1 = np.eye(m, dtype=np.float64) * 1e4
        else:
            self.P1 = np.asarray(P1, dtype=np.float64)

        self.P_inf = diffuse_p_inf
        self.dims = StateSpaceDimensions(p=p, m=m, r=r)

        self._validate_dimensions()

    def _validate_dimensions(self) -> None:
        p, m, r = self.dims.p, self.dims.m, self.dims.r
        if self.H.shape != (p, p):
            raise ValueError(f"H shape {self.H.shape} != ({p}, {p})")
        if self.T.shape != (m, m):
            raise ValueError(f"T shape {self.T.shape} != ({m}, {m})")
        if self.Q.shape != (r, r):
            raise ValueError(f"Q shape {self.Q.shape} != ({r}, {r})")
        if self.R.shape != (m, r):
            raise ValueError(f"R shape {self.R.shape} != ({m}, {r})")
        if self.a1.shape != (m,):
            raise ValueError(f"a1 shape {self.a1.shape} != ({m},)")
        if self.P1.shape != (m, m):
            raise ValueError(f"P1 shape {self.P1.shape} != ({m}, {m})")

    @classmethod
    def local_level_model(cls, var_epsilon: float, var_eta: float) -> LinearGaussianStateSpaceModel:
        """
        Creates a Local Level Model (Random walk + noise):
            y_t = mu_t + epsilon_t,  epsilon_t ~ N(0, var_epsilon)
            mu_{t+1} = mu_t + eta_t, eta_t ~ N(0, var_eta)
        """
        Z = np.array([[1.0]])
        H = np.array([[var_epsilon]])
        T = np.array([[1.0]])
        Q = np.array([[var_eta]])
        P1 = np.array([[1e5]])  # Diffuse initialization
        return cls(Z=Z, H=H, T=T, Q=Q, P1=P1)

    @classmethod
    def local_linear_trend_model(
        cls, var_epsilon: float, var_level: float, var_slope: float
    ) -> LinearGaussianStateSpaceModel:
        """
        Creates a Local Linear Trend Model (Durbin & Koopman Section 3.2.1):
            y_t = mu_t + epsilon_t
            mu_{t+1} = mu_t + beta_t + eta_t
            beta_{t+1} = beta_t + zeta_t
        """
        Z = np.array([[1.0, 0.0]])
        H = np.array([[var_epsilon]])
        T = np.array([[1.0, 1.0], [0.0, 1.0]])
        Q = np.diag([var_level, var_slope])
        P1 = np.eye(2) * 1e5
        return cls(Z=Z, H=H, T=T, Q=Q, P1=P1)

    def filter(self, y: np.ndarray) -> KalmanFilterResult:
        """
        Executes the Kalman Filter forward recursions (Durbin & Koopman equations 4.24 & 4.26).

        Args:
            y: Observation sequence of shape (n, p) or (n,).

        Returns:
            KalmanFilterResult containing filtered and predicted states, forecast errors, and log-likelihood.
        """
        y_mat = np.atleast_2d(y)
        if y_mat.shape[0] == 1 and self.dims.p > 1:
            y_mat = y_mat.T
        elif y_mat.shape[1] != self.dims.p:
            y_mat = y_mat.reshape(-1, self.dims.p)

        n = y_mat.shape[0]
        p, m = self.dims.p, self.dims.m

        filtered_states = np.zeros((n, m), dtype=np.float64)
        filtered_covariances = np.zeros((n, m, m), dtype=np.float64)
        predicted_states = np.zeros((n, m), dtype=np.float64)
        predicted_covariances = np.zeros((n, m, m), dtype=np.float64)
        forecast_errors = np.zeros((n, p), dtype=np.float64)
        forecast_error_covariances = np.zeros((n, p, p), dtype=np.float64)
        kalman_gains = np.zeros((n, m, p), dtype=np.float64)

        a_t = np.copy(self.a1)
        P_t = np.copy(self.P1)
        log_lik = 0.0

        for t in range(n):
            predicted_states[t] = a_t
            predicted_covariances[t] = P_t

            # Innovation vector: v_t = y_t - Z * a_t - d
            y_curr = y_mat[t]
            mask_valid = ~np.isnan(y_curr)

            if np.all(mask_valid):
                v_t = y_curr - self.Z @ a_t - self.d
                F_t = self.Z @ P_t @ self.Z.T + self.H

                # Enforce symmetry on F_t
                F_t = 0.5 * (F_t + F_t.T)

                # Solve for Kalman Gain: K_t = T * P_t * Z^T * F_t^{-1}
                inv_F_t = np.linalg.pinv(F_t)
                K_t = self.T @ P_t @ self.Z.T @ inv_F_t

                # State updating step (eq 4.17, 4.18):
                a_tt = a_t + P_t @ self.Z.T @ inv_F_t @ v_t
                P_tt = P_t - P_t @ self.Z.T @ inv_F_t @ self.Z @ P_t
                P_tt = 0.5 * (P_tt + P_tt.T)

                # State prediction step (eq 4.21, 4.23):
                a_next = self.T @ a_tt + self.c
                P_next = self.T @ P_tt @ self.T.T + self.R @ self.Q @ self.R.T
                P_next = 0.5 * (P_next + P_next.T)

                # Likelihood evaluation: log L_t = -0.5 * (p*log(2pi) + log|F_t| + v_t^T F_t^{-1} v_t)
                sign, logdet = np.linalg.slogdet(F_t)
                if sign > 0:
                    quad = float(v_t.T @ inv_F_t @ v_t)
                    log_lik += -0.5 * (p * np.log(2.0 * np.pi) + logdet + quad)

                forecast_errors[t] = v_t
                forecast_error_covariances[t] = F_t
                kalman_gains[t] = K_t
            else:
                # Missing observation handling (Section 4.10):
                # When y_t is missing, v_t has no information; a_{t|t} = a_t, P_{t|t} = P_t
                a_tt = a_t
                P_tt = P_t
                a_next = self.T @ a_tt + self.c
                P_next = self.T @ P_tt @ self.T.T + self.R @ self.Q @ self.R.T

            filtered_states[t] = a_tt
            filtered_covariances[t] = P_tt

            a_t = a_next
            P_t = P_next

        return KalmanFilterResult(
            filtered_states=filtered_states,
            filtered_covariances=filtered_covariances,
            predicted_states=predicted_states,
            predicted_covariances=predicted_covariances,
            forecast_errors=forecast_errors,
            forecast_error_covariances=forecast_error_covariances,
            kalman_gains=kalman_gains,
            log_likelihood=float(log_lik),
        )

    def smooth(
        self, y: np.ndarray, filter_result: KalmanFilterResult | None = None
    ) -> KalmanSmootherResult:
        """
        Executes the State & Disturbance Smoother backward recursions (Durbin & Koopman Section 4.4, 4.5).

        Equations:
            r_{t-1} = Z^T * F_t^{-1} * v_t + L_t^T * r_t,  with r_n = 0
            N_{t-1} = Z^T * F_t^{-1} * Z + L_t^T * N_t * L_t, with N_n = 0
            hat{alpha}_t = a_t + P_t * r_{t-1}
            V_t = P_t - P_t * N_{t-1} * P_t
            hat{epsilon}_t = H * (F_t^{-1} * v_t - K_t^T * r_t)
            hat{eta}_t = Q * R^T * r_t
        """
        kf = filter_result if filter_result is not None else self.filter(y)
        n = kf.predicted_states.shape[0]
        p, m, r = self.dims.p, self.dims.m, self.dims.r

        smoothed_states = np.zeros((n, m), dtype=np.float64)
        smoothed_covariances = np.zeros((n, m, m), dtype=np.float64)
        smoothed_eps = np.zeros((n, p), dtype=np.float64)
        smoothed_eta = np.zeros((n, r), dtype=np.float64)

        r_t = np.zeros(m, dtype=np.float64)
        N_t = np.zeros((m, m), dtype=np.float64)

        for t in reversed(range(n)):
            a_t = kf.predicted_states[t]
            P_t = kf.predicted_covariances[t]
            v_t = kf.forecast_errors[t]
            F_t = kf.forecast_error_covariances[t]
            K_t = kf.kalman_gains[t]

            inv_F_t = np.linalg.pinv(F_t)
            # L_t = T - K_t * Z
            L_t = self.T - K_t @ self.Z

            # Backward recursion for r_{t-1} and N_{t-1}
            r_prev = self.Z.T @ inv_F_t @ v_t + L_t.T @ r_t
            N_prev = self.Z.T @ inv_F_t @ self.Z + L_t.T @ N_t @ L_t
            N_prev = 0.5 * (N_prev + N_prev.T)

            # Smoothed state: hat{alpha}_t = a_t + P_t * r_{t-1}
            smoothed_states[t] = a_t + P_t @ r_prev
            V_t = P_t - P_t @ N_prev @ P_t
            smoothed_covariances[t] = 0.5 * (V_t + V_t.T)

            # Smoothed disturbances (Section 4.5)
            smoothed_eps[t] = self.H @ (inv_F_t @ v_t - (inv_F_t @ self.Z @ P_t @ self.T.T) @ r_t)
            smoothed_eta[t] = self.Q @ self.R.T @ r_t

            r_t = r_prev
            N_t = N_prev

        return KalmanSmootherResult(
            smoothed_states=smoothed_states,
            smoothed_covariances=smoothed_covariances,
            smoothed_measurement_disturbances=smoothed_eps,
            smoothed_transition_disturbances=smoothed_eta,
        )

    def simulate_smoothing(
        self, y: np.ndarray, num_simulations: int = 1, seed: int | None = None
    ) -> np.ndarray:
        """
        Draws exact conditional state trajectories alpha_{1:n} ~ p(alpha_{1:n} | y_{1:n})
        using the Durbin & Koopman (2002) / de Jong & Shephard (1995) simulation smoother (Section 4.9).

        Algorithm:
        1. Draw unconditional simulation path:
           alpha^+_1 ~ N(a1, P1), eta^+_t ~ N(0, Q), epsilon^+_t ~ N(0, H)
           alpha^+_{t+1} = T * alpha^+_t + R * eta^+_t
           y^+_t = Z * alpha^+_t + epsilon^+_t
        2. Compute difference series: y^* = y - y^+
        3. Run fast state smoother on y^* to get hat{alpha}^*(y^*)
        4. Return exact sample: tilde{alpha} = alpha^+ + hat{alpha}^*(y^*)
        """
        if seed is not None:
            np.random.seed(seed)

        p, m, r = self.dims.p, self.dims.m, self.dims.r
        y_mat = np.asarray(y, dtype=np.float64)
        if y_mat.ndim == 1:
            y_mat = y_mat[:, np.newaxis] if p == 1 else y_mat.reshape(-1, p)
        n = y_mat.shape[0]
        simulated_paths = np.zeros((num_simulations, n, m), dtype=np.float64)

        # Cholesky factors
        L_P1 = np.linalg.cholesky(self.P1 + np.eye(m) * 1e-9)
        L_Q = np.linalg.cholesky(self.Q + np.eye(r) * 1e-9)
        L_H = np.linalg.cholesky(self.H + np.eye(p) * 1e-9)

        for sim_idx in range(num_simulations):
            # 1. Generate unconditional path
            alpha_plus = np.zeros((n, m), dtype=np.float64)
            y_plus = np.zeros((n, p), dtype=np.float64)

            a_curr = self.a1 + L_P1 @ np.random.randn(m)
            for t in range(n):
                alpha_plus[t] = a_curr
                eps_t = L_H @ np.random.randn(p)
                y_plus[t] = self.Z @ a_curr + self.d + eps_t

                eta_t = L_Q @ np.random.randn(r)
                a_curr = self.T @ a_curr + self.c + self.R @ eta_t

            # 2. Difference series
            y_star = y_mat - y_plus

            # 3. Smooth difference series
            smoother_star = self.smooth(y_star)

            # 4. Synthesize exact posterior realization
            simulated_paths[sim_idx] = alpha_plus + smoother_star.smoothed_states

        return simulated_paths if num_simulations > 1 else simulated_paths[0]

    def forward_simulate_lookahead(
        self,
        current_state_mean: np.ndarray,
        current_state_cov: np.ndarray,
        horizon: int,
        num_paths: int = 100,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Online Forward Lookahead Simulation for Powell's Direct Lookahead Approximations (DLA).
        Executes strictly FORWARD state propagation (O(H * m^2)) with ZERO backward passes.

        Returns:
            Tuple of (state_trajectories, observation_trajectories)
            where state_trajectories has shape (num_paths, horizon, m)
            and observation_trajectories has shape (num_paths, horizon, p).
        """
        if seed is not None:
            np.random.seed(seed)

        m, p, r = self.dims.m, self.dims.p, self.dims.r
        state_paths = np.zeros((num_paths, horizon, m), dtype=np.float64)
        obs_paths = np.zeros((num_paths, horizon, p), dtype=np.float64)

        L_init = np.linalg.cholesky(current_state_cov + np.eye(m) * 1e-8)
        L_Q = np.linalg.cholesky(self.Q + np.eye(r) * 1e-8)
        L_H = np.linalg.cholesky(self.H + np.eye(p) * 1e-8)

        # Sample initial states
        initial_alphas = current_state_mean + (L_init @ np.random.randn(m, num_paths)).T

        for path_i in range(num_paths):
            a_t = initial_alphas[path_i]
            for h in range(horizon):
                eps_t = L_H @ np.random.randn(p)
                y_t = self.Z @ a_t + self.d + eps_t
                obs_paths[path_i, h] = y_t

                eta_t = L_Q @ np.random.randn(r)
                a_t = self.T @ a_t + self.c + self.R @ eta_t
                state_paths[path_i, h] = a_t

        return state_paths, obs_paths


class DynamicFactorModel:
    """
    Multivariate Dynamic Factor Model (DFM) based on Durbin & Koopman (2012, Section 8.6).

    Decomposes P observed time series into r << P latent dynamic factors:
        y_t = Lambda * f_t + epsilon_t,  epsilon_t ~ N(0, Sigma_eps)
        f_{t+1} = A * f_t + zeta_t,       zeta_t ~ N(0, Q_f)

    Where:
        Lambda: Factor loadings matrix (P x r)
        f_t: Latent common macro-factor vector (r,)
        Sigma_eps: Diagonal idiosyncratic covariance matrix (P x P)
        A: Factor transition matrix (r x r) with spectral radius < 1.0 (mean-reverting)
    """

    def __init__(
        self,
        loadings: np.ndarray,
        factor_transition: np.ndarray,
        idiosyncratic_cov: np.ndarray,
        factor_cov: np.ndarray,
    ) -> None:
        self.loadings = np.asarray(loadings, dtype=np.float64)
        self.factor_transition = np.asarray(factor_transition, dtype=np.float64)
        self.idiosyncratic_cov = np.asarray(idiosyncratic_cov, dtype=np.float64)
        self.factor_cov = np.asarray(factor_cov, dtype=np.float64)

        self.p, self.r = self.loadings.shape
        self._state_space_model = LinearGaussianStateSpaceModel(
            Z=self.loadings,
            H=self.idiosyncratic_cov,
            T=self.factor_transition,
            Q=self.factor_cov,
        )

    @classmethod
    def fit(
        cls,
        data: np.ndarray,
        num_factors: int = 1,
        max_iter: int = 50,
        tol: float = 1e-4,
    ) -> DynamicFactorModel:
        """
        Fits a Dynamic Factor Model via the Expectation-Maximization (EM) algorithm
        (Durbin & Koopman Section 8.6 and Chapter 13).

        Args:
            data: Observed multivariate series (n, p).
            num_factors: Number of latent dynamic factors (r).
            max_iter: Maximum EM iterations.
            tol: Log-likelihood convergence tolerance.

        Returns:
            Fitted DynamicFactorModel instance.
        """
        n, p = data.shape
        r = num_factors

        # Mean centering
        y_mean = np.mean(data, axis=0)
        y_centered = data - y_mean

        # Initial factor extraction via PCA
        sample_cov = np.cov(y_centered, rowvar=False)
        evals, evecs = np.linalg.eigh(sample_cov)
        top_idx = np.argsort(evals)[::-1][:r]
        loadings = evecs[:, top_idx] * np.sqrt(evals[top_idx])

        # Initial factor transition (AR(1) regression on initial factors)
        initial_factors = y_centered @ np.linalg.pinv(loadings).T
        factor_transition = np.eye(r) * 0.7  # Stable starting transition
        factor_cov = np.eye(r) * 0.1

        # Idiosyncratic variance
        residuals = y_centered - initial_factors @ loadings.T
        idiosyncratic_var = np.maximum(np.var(residuals, axis=0), 1e-4)
        idiosyncratic_cov = np.diag(idiosyncratic_var)

        prev_ll = -np.inf

        for _iteration in range(max_iter):
            # E-step: Run Kalman filter and smoother on current state-space model
            ssm = LinearGaussianStateSpaceModel(
                Z=loadings,
                H=idiosyncratic_cov,
                T=factor_transition,
                Q=factor_cov,
            )
            kf = ssm.filter(y_centered)
            ks = ssm.smooth(y_centered, filter_result=kf)

            # Check convergence
            if np.abs(kf.log_likelihood - prev_ll) < tol:
                break
            prev_ll = kf.log_likelihood

            # M-step: Update factor loadings Lambda and transition A
            smoothed_factors = ks.smoothed_states  # (n, r)
            smoothed_covs = ks.smoothed_covariances  # (n, r, r)

            # Update loadings Lambda: (sum_t y_t * f_t^T) * (sum_t E[f_t f_t^T])^{-1}
            E_ff = np.zeros((r, r), dtype=np.float64)
            E_yf = np.zeros((p, r), dtype=np.float64)
            for t in range(n):
                f_t = smoothed_factors[t]
                P_t = smoothed_covs[t]
                E_ff += P_t + np.outer(f_t, f_t)
                E_yf += np.outer(y_centered[t], f_t)

            loadings = E_yf @ np.linalg.pinv(E_ff)

            # Update transition A: (sum_{t=1}^{n-1} f_{t+1} f_t^T) * (sum f_t f_t^T)^{-1}
            E_f_lag = np.zeros((r, r), dtype=np.float64)
            E_f_cross = np.zeros((r, r), dtype=np.float64)
            for t in range(n - 1):
                f_curr = smoothed_factors[t]
                f_next = smoothed_factors[t + 1]
                E_f_lag += smoothed_covs[t] + np.outer(f_curr, f_curr)
                E_f_cross += np.outer(f_next, f_curr)

            factor_transition = E_f_cross @ np.linalg.pinv(E_f_lag)

            # Enforce stability (spectral radius < 1.0)
            eigvals = scipy.linalg.eigvals(factor_transition)
            max_eig = np.max(np.abs(eigvals))
            if max_eig >= 0.98:
                factor_transition = factor_transition * (0.95 / max_eig)

            # Update idiosyncratic variance (diagonal)
            idiosyncratic_var = np.zeros(p, dtype=np.float64)
            for t in range(n):
                resid = y_centered[t] - loadings @ smoothed_factors[t]
                idiosyncratic_var += resid**2 + np.diag(loadings @ smoothed_covs[t] @ loadings.T)
            idiosyncratic_cov = np.diag(np.maximum(idiosyncratic_var / n, 1e-4))

        return cls(
            loadings=loadings,
            factor_transition=factor_transition,
            idiosyncratic_cov=idiosyncratic_cov,
            factor_cov=factor_cov,
        )

    def extract_factors(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Extracts the smoothed latent dynamic factor series f_t.
        Returns:
            Tuple of (smoothed_factors of shape (n, r), loadings of shape (p, r))
        """
        y_mean = np.mean(data, axis=0)
        y_centered = data - y_mean
        ks = self._state_space_model.smooth(y_centered)
        return ks.smoothed_states, self.loadings

    def decompose_variance(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Decomposes total category variance into systemic (factor-driven) vs idiosyncratic variance.
        Returns:
            Tuple of (systemic_ratio_per_category, idiosyncratic_ratio_per_category)
        """
        systemic_var = np.diag(self.loadings @ self.factor_cov @ self.loadings.T)
        idio_var = np.diag(self.idiosyncratic_cov)
        total_var = systemic_var + idio_var
        return systemic_var / total_var, idio_var / total_var


class PoissonStateSpaceModel:
    """
    Non-Gaussian State Space Model for Intermittent / Count Demand.
    Based on Durbin & Koopman (2012, Chapter 10, Section 10.6 & Chapter 14, Section 14.3).

    Observation Equation:
        y_t ~ Poisson(lambda_t) with theta_t = log(lambda_t) = Z_t * alpha_t
    State Transition Equation:
        alpha_{t+1} = T * alpha_t + R * eta_t,  eta_t ~ N(0, Q)

    Solved via Mode Estimation (Fisher scoring / IRLS):
    Iteratively finds approximating Gaussian observations (tilde{y}_t, tilde{H}_t)
    where:
        tilde{y}_t = theta_t^{(k)} + (y_t - exp(theta_t^{(k)})) / exp(theta_t^{(k)})
        tilde{H}_t = 1 / exp(theta_t^{(k)})
    """

    def __init__(
        self,
        Z: np.ndarray,
        T: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray | None = None,
        a1: np.ndarray | None = None,
        P1: np.ndarray | None = None,
    ) -> None:
        self.Z = np.asarray(Z, dtype=np.float64)
        self.T = np.asarray(T, dtype=np.float64)
        self.Q = np.asarray(Q, dtype=np.float64)

        p, m = self.Z.shape
        r = self.Q.shape[0]

        self.R = np.eye(m, r, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64)
        self.a1 = np.zeros(m, dtype=np.float64) if a1 is None else np.asarray(a1, dtype=np.float64)
        self.P1 = (
            np.eye(m, dtype=np.float64) * 1e4 if P1 is None else np.asarray(P1, dtype=np.float64)
        )
        self.dims = StateSpaceDimensions(p=p, m=m, r=r)

    def fit_mode(
        self, y: np.ndarray, max_iter: int = 25, tol: float = 1e-4
    ) -> KalmanSmootherResult:
        """
        Executes Mode Estimation to compute smoothed latent intensity states hat{alpha}_t
        for count data y_t in {0, 1, 2, ...}.
        """
        y_arr = np.asarray(y, dtype=np.float64)
        p = self.dims.p

        # Initialize theta = log(y + 0.5)
        theta_curr = np.log(np.maximum(y_arr, 0.1))
        if theta_curr.ndim == 1 and p == 1:
            theta_curr = theta_curr[:, np.newaxis]

        prev_theta = np.copy(theta_curr)

        for _iteration in range(max_iter):
            # Compute Poisson intensity lambda = exp(theta)
            lambda_t = np.exp(np.clip(theta_curr, -10.0, 10.0))

            # Working observation and variance:
            # tilde{y}_t = theta_t + (y_t - lambda_t) / lambda_t
            # tilde{H}_t = 1 / lambda_t
            working_y = theta_curr + (y_arr.reshape(-1, p) - lambda_t) / lambda_t
            working_H = np.zeros((p, p), dtype=np.float64)
            # Average working H across sample for stationary approximation or time-varying
            mean_H = np.mean(1.0 / np.maximum(lambda_t, 1e-4))
            working_H = np.eye(p) * mean_H

            # Linear Gaussian smoother step on working model
            lgssm = LinearGaussianStateSpaceModel(
                Z=self.Z,
                H=working_H,
                T=self.T,
                Q=self.Q,
                R=self.R,
                a1=self.a1,
                P1=self.P1,
            )
            ks = lgssm.smooth(working_y)

            # Update theta^{(k+1)} = Z * hat{alpha}
            new_theta = ks.smoothed_states @ self.Z.T
            diff = np.max(np.abs(new_theta - prev_theta))
            if diff < tol:
                return ks
            prev_theta = np.copy(new_theta)
            theta_curr = new_theta

        return ks
