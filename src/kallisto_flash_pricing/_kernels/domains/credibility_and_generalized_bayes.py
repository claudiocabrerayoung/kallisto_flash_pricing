"""
Actuarial Credibility, Generalized Bayes, SafeBayes, and Generalized Variational Inference.

Grounded in:
- Buhlmann, H. (1967). Experience rating and credibility. *ASTIN Bulletin*, 4(3), 199-207.
- Buhlmann, H., & Gisler, A. (2005). *A Course in Credibility Theory and its Applications*.
  Springer. Chapters 3, 4, 6, 7, 8.
- Wuthrich, M. V., & Merz, M. (2023). *Statistical Foundations of Actuarial Learning and
  its Applications*. Springer Actuarial. Chapters 2, 5, 6, 7.
- Bissiri, P. G., Holmes, C. C., & Walker, S. G. (2016). A general framework for updating
  belief distributions. *JRSS Series B*, 78(5), 1103-1130.
- Grunwald, P., & van Ommen, T. (2017). Inconsistency of Bayesian inference for misspecified
  linear models, and a proposal for repairing it. *Bayesian Analysis*, 12(4), 1069-1103.
- Knoblauch, J., Jewson, J., & Damoulas, T. (2022). An optimization-centric view on Bayes'
  rule: Reviewing and generalizing variational inference. *JMLR*, 23, 1-109.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B.
  (2014). *Bayesian Data Analysis* (3rd ed.). Chapman & Hall/CRC. Chapters 5, 6, 7, 11.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BuhlmannStraubResult:
    """Output of empirical Buhlmann-Straub credibility model."""

    collective_mean_mu0: float
    process_variance_sigma2: float
    between_variance_tau2: float
    credibility_coeff_kappa: float
    credibility_weights: FloatArray
    risk_weighted_means: FloatArray
    credibility_premiums: FloatArray


@dataclass(frozen=True)
class GeneralizedBayesPosterior:
    """Discrete-grid generalized Bayes / SafeBayes posterior result."""

    weights: FloatArray
    learning_rate_eta: float
    posterior_mean: FloatArray
    posterior_cov: FloatArray


@dataclass(frozen=True)
class BDAComparisonAndDiagnostics:
    """WAIC (p_WAIC1/p_WAIC2) and Split-Rhat / ESS diagnostics (Gelman et al., 2014, Ch. 7, 11)."""

    lppd: float
    p_waic1: float
    p_waic2: float
    elppd_waic: float
    waic: float
    r_hat: float | None = None
    n_eff: float | None = None


class CredibilityEstimatorSuite:
    """
    Distribution-free Buhlmann (1967), exposure-weighted Buhlmann-Straub (Ch. 4),
    multidimensional credibility (Ch. 7), and actuarial balance-property recalibration
    (Wuthrich & Merz, 2023, Ch. 5 & Eq. 7.41).
    """

    @staticmethod
    def simple_buhlmann(
        risk_observations: Sequence[ArrayLike],
        prior_mean_mu0: float | None = None,
    ) -> BuhlmannStraubResult:
        """
        Simple balanced/unbalanced Buhlmann credibility Z_i = n_i / (n_i + kappa)
        (Buhlmann, 1967; Buhlmann & Gisler, 2005, Thm. 3.2).
        """
        weights_seq = [
            np.ones(len(np.asarray(x, dtype=np.float64)), dtype=np.float64)
            for x in risk_observations
        ]
        return CredibilityEstimatorSuite.buhlmann_straub(
            risk_observations=risk_observations,
            exposure_weights=weights_seq,
            prior_mean_mu0=prior_mean_mu0,
        )

    @staticmethod
    def buhlmann_straub(
        risk_observations: Sequence[ArrayLike],
        exposure_weights: Sequence[ArrayLike],
        prior_mean_mu0: float | None = None,
    ) -> BuhlmannStraubResult:
        """
        Empirical homogeneous (or inhomogeneous if prior_mean_mu0 provided) Buhlmann-Straub
        credibility estimator (Buhlmann & Gisler, 2005, Ch. 4 Thms. 4.2, 4.4 & Eqs. 4.24-4.27).
        """
        n_risks = len(risk_observations)
        if n_risks < 2 or len(exposure_weights) != n_risks:
            raise ValueError(
                "At least 2 risks with matching observation and exposure lists are required."
            )

        x_bars = np.zeros(n_risks, dtype=np.float64)
        w_dots = np.zeros(n_risks, dtype=np.float64)
        per_risk_ssw: list[float] = []
        total_periods_minus_one = 0

        for i in range(n_risks):
            xi = np.asarray(risk_observations[i], dtype=np.float64)
            wi = np.asarray(exposure_weights[i], dtype=np.float64)
            if xi.shape != wi.shape or len(xi) == 0 or np.any(wi <= 0.0):
                raise ValueError(
                    "Each risk must have matching non-empty observations and positive exposures."
                )
            w_i = float(np.sum(wi))
            w_dots[i] = w_i
            x_bar_i = float(np.sum(wi * xi) / w_i)
            x_bars[i] = x_bar_i
            if len(xi) > 1:
                per_risk_ssw.append(float(np.sum(wi * (xi - x_bar_i) ** 2)))
                total_periods_minus_one += len(xi) - 1

        if total_periods_minus_one == 0:
            raise ValueError(
                "At least one risk must have >= 2 periods to estimate process variance sigma^2."
            )

        sigma2_hat = float(sum(per_risk_ssw) / float(total_periods_minus_one))
        w_dot_dot = float(np.sum(w_dots))
        x_bar_total = float(np.sum((w_dots / w_dot_dot) * x_bars))

        rel_w = w_dots / w_dot_dot
        c_denom = float(np.sum(rel_w * (1.0 - rel_w)))
        between_ss = float(np.sum(w_dots * (x_bars - x_bar_total) ** 2))
        tau2_raw = (between_ss - float(n_risks - 1) * sigma2_hat) / max(
            w_dot_dot * (float(n_risks) / float(n_risks - 1)) * c_denom
            if False
            else (w_dot_dot - float(np.sum(w_dots**2)) / w_dot_dot),
            1e-12,
        )
        tau2_hat = max(0.0, float(tau2_raw))

        if tau2_hat <= 1e-15 or sigma2_hat <= 0.0:
            if tau2_hat <= 1e-15:
                alphas = np.zeros(n_risks, dtype=np.float64)
                kappa = float("inf")
            else:
                alphas = np.ones(n_risks, dtype=np.float64)
                kappa = 0.0
        else:
            kappa = sigma2_hat / tau2_hat
            alphas = w_dots / (w_dots + kappa)

        if prior_mean_mu0 is None:
            alpha_sum = float(np.sum(alphas))
            mu0_hat = float(np.sum(alphas * x_bars) / alpha_sum) if alpha_sum > 0.0 else x_bar_total
        else:
            mu0_hat = float(prior_mean_mu0)

        premiums = alphas * x_bars + (1.0 - alphas) * mu0_hat
        return BuhlmannStraubResult(
            collective_mean_mu0=mu0_hat,
            process_variance_sigma2=sigma2_hat,
            between_variance_tau2=tau2_hat,
            credibility_coeff_kappa=kappa,
            credibility_weights=np.asarray(alphas, dtype=np.float64),
            risk_weighted_means=np.asarray(x_bars, dtype=np.float64),
            credibility_premiums=np.asarray(premiums, dtype=np.float64),
        )

    @staticmethod
    def actuarial_auto_calibration_blend(
        glm_linear_pred: ArrayLike,
        nn_linear_pred: ArrayLike,
        alpha_glm: float,
        link: str = "log",
        observed_targets: ArrayLike | None = None,
        exposures: ArrayLike | None = None,
    ) -> FloatArray:
        """
        GLM + Network credibility blend (Wuthrich & Merz, 2023, Sec. 7.4.3 Eq. 7.41 & Cor. 5.7):
            mu(x) = g^{-1}(alpha * eta_GLM + (1 - alpha) * eta_NN).
        When observed_targets and exposures are supplied for canonical log-link / identity-link,
        applies multiplicative (or additive) balance-property recalibration so sum v_i mu_i = sum v_i y_i.
        """
        if not 0.0 <= alpha_glm <= 1.0:
            raise ValueError("alpha_glm must lie in [0, 1].")
        eta_glm = np.asarray(glm_linear_pred, dtype=np.float64)
        eta_nn = np.asarray(nn_linear_pred, dtype=np.float64)
        eta = alpha_glm * eta_glm + (1.0 - alpha_glm) * eta_nn
        if link == "log":
            mu = np.exp(eta)
        elif link == "logit":
            mu = 1.0 / (1.0 + np.exp(-eta))
        elif link == "identity":
            mu = eta.copy()
        else:
            raise ValueError("link must be one of 'log', 'logit', or 'identity'.")

        if observed_targets is not None:
            y = np.asarray(observed_targets, dtype=np.float64)
            v = np.ones_like(y) if exposures is None else np.asarray(exposures, dtype=np.float64)
            actual_total = float(np.sum(v * y))
            pred_total = float(np.sum(v * mu))
            if link == "log" and pred_total > 0.0:
                mu = mu * (actual_total / pred_total)
            elif link == "identity":
                mu = mu + (actual_total - pred_total) / max(float(np.sum(v)), 1e-12)
        return np.asarray(mu, dtype=np.float64)


class GeneralizedBayesAndGVISolver:
    """
    Coherent Gibbs loss-based updating (Bissiri, Holmes, & Walker, 2016), SafeBayes
    learning-rate calibration (Grunwald & van Ommen, 2017), and Rule of Three GVI
    P(loss, D, Pi) (Knoblauch, Jewson, & Damoulas, 2022, Thms. 6, 7, 10).
    """

    @staticmethod
    def coherent_gibbs_update(
        theta_grid: ArrayLike,
        prior_weights: ArrayLike,
        cumulative_losses: ArrayLike,
        learning_rate_w: float = 1.0,
    ) -> GeneralizedBayesPosterior:
        """
        Compute discrete coherent Gibbs posterior:
            pi_w(theta | x) proportional_to exp(-w * sum_i loss(theta, x_i)) * pi(theta)
        (Bissiri, Holmes, & Walker, 2016, Thm. 1 Eq. 2 / Eq. 8).
        """
        if learning_rate_w < 0.0:
            raise ValueError("learning_rate_w must be non-negative.")
        grid = np.asarray(theta_grid, dtype=np.float64)
        if grid.ndim == 1:
            grid = grid[:, np.newaxis]
        pi = np.asarray(prior_weights, dtype=np.float64)
        losses = np.asarray(cumulative_losses, dtype=np.float64)
        if grid.shape[0] != len(pi) or len(pi) != len(losses):
            raise ValueError(
                "theta_grid, prior_weights, and cumulative_losses must have equal particle count."
            )
        log_w = np.log(np.maximum(pi, 1e-300)) - learning_rate_w * losses
        log_w -= float(np.max(log_w))
        w = np.exp(log_w)
        w /= float(np.sum(w))
        mean = np.asarray(w @ grid, dtype=np.float64)
        centered = grid - mean[np.newaxis, :]
        cov = np.asarray((centered * w[:, np.newaxis]).T @ centered, dtype=np.float64)
        return GeneralizedBayesPosterior(
            weights=np.asarray(w, dtype=np.float64),
            learning_rate_eta=float(learning_rate_w),
            posterior_mean=mean,
            posterior_cov=cov,
        )

    @classmethod
    def select_safebayes_eta(
        cls,
        theta_grid: ArrayLike,
        prior_weights: ArrayLike,
        step_losses_matrix: ArrayLike,
        eta_candidates: Sequence[float] | None = None,
    ) -> tuple[float, GeneralizedBayesPosterior]:
        """
        Select SafeBayes tempering factor eta <= 1 via R-SafeBayes cumulative prequential
        expected log-loss minimization (Grunwald & van Ommen, 2017, Sec. 4 Alg. 1 Eqs. 23-24).

        step_losses_matrix has shape (n_obs, n_particles) where entry (i, k) is -log p(y_i | x_i, theta_k).
        """
        l_mat = np.asarray(step_losses_matrix, dtype=np.float64)
        if l_mat.ndim != 2 or l_mat.shape[0] < 1:
            raise ValueError("step_losses_matrix must be 2D with shape (n_obs, n_particles).")
        pi0 = np.asarray(prior_weights, dtype=np.float64)
        grid = np.asarray(theta_grid, dtype=np.float64)
        if eta_candidates is None:
            eta_candidates = [2.0 ** (-0.5 * k) for k in range(13)]  # 1, ..., 2^-6

        n_obs = l_mat.shape[0]
        best_eta = 1.0
        best_risk = float("inf")
        best_post: GeneralizedBayesPosterior | None = None

        for eta in eta_candidates:
            post_w = pi0 / float(np.sum(pi0))
            cum_loss_seq = 0.0
            for i in range(n_obs):
                cum_loss_seq += float(np.sum(post_w * l_mat[i]))
                log_upd = np.log(np.maximum(post_w, 1e-300)) - eta * l_mat[i]
                log_upd -= float(np.max(log_upd))
                post_w = np.exp(log_upd)
                post_w /= float(np.sum(post_w))
            if cum_loss_seq < best_risk:
                best_risk = cum_loss_seq
                best_eta = float(eta)
                best_post = cls.coherent_gibbs_update(
                    theta_grid=grid,
                    prior_weights=pi0,
                    cumulative_losses=np.sum(l_mat, axis=0),
                    learning_rate_w=best_eta,
                )
        assert best_post is not None
        return best_eta, best_post

    @staticmethod
    def gvi_objective(
        q_probs: ArrayLike,
        pi_probs: ArrayLike,
        expected_losses: ArrayLike,
        divergence: str = "kl",
        alpha: float = 0.5,
    ) -> float:
        """
        Evaluate Generalized Variational Inference (Rule of Three P(loss, D, Pi)) objective
        over discrete support (Knoblauch, Jewson, & Damoulas, 2022, Thms. 6-7 Eq. 10 & Eq. 15):
            J(q) = sum_k q_k * L_k + D(q || pi),
        supporting 'kl' and 'renyi' (alpha != 0, alpha != 1).
        """
        q = np.asarray(q_probs, dtype=np.float64)
        pi = np.asarray(pi_probs, dtype=np.float64)
        losses = np.asarray(expected_losses, dtype=np.float64)
        q = np.clip(q, 1e-300, 1.0)
        pi = np.clip(pi, 1e-300, 1.0)
        q /= float(np.sum(q))
        pi /= float(np.sum(pi))
        expected_loss = float(np.sum(q * losses))
        if divergence == "kl":
            div = float(np.sum(q * np.log(q / pi)))
        elif divergence == "renyi":
            if math.isclose(alpha, 1.0, abs_tol=1e-9) or math.isclose(alpha, 0.0, abs_tol=1e-9):
                raise ValueError("Renyi divergence requires alpha not equal to 0 or 1.")
            integral = float(np.sum((q**alpha) * (pi ** (1.0 - alpha))))
            div = math.log(max(integral, 1e-300)) / (alpha * (alpha - 1.0))
        else:
            raise ValueError("divergence must be 'kl' or 'renyi'.")
        return expected_loss + div


class BDAModelDiagnostics:
    """
    Bayesian Data Analysis hierarchical normal partial pooling (Ch. 5 Eq. 5.17),
    WAIC (Ch. 7 Eqs. 7.11-7.13), and Split-Rhat / ESS convergence diagnostics
    (Gelman et al., 2014, Ch. 11 Eqs. 11.3-11.8).
    """

    @staticmethod
    def hierarchical_normal_partial_pooling(
        group_means: ArrayLike,
        group_se: ArrayLike,
        prior_mu: float,
        between_tau: float,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """
        Precision-weighted hierarchical normal partial pooling (BDA3, Eq. 5.17, p. 116):
            theta_hat_j = lambda_j * y_j + (1 - lambda_j) * mu,  lambda_j = tau^2 / (tau^2 + sigma_j^2).
        Returns (posterior_means, posterior_variances, pooling_weights_lambda).
        """
        y = np.asarray(group_means, dtype=np.float64)
        s = np.asarray(group_se, dtype=np.float64)
        if y.shape != s.shape or np.any(s <= 0.0) or between_tau < 0.0:
            raise ValueError("Invalid group means, standard errors, or between_tau.")
        tau2 = between_tau * between_tau
        sig2 = s * s
        if tau2 == 0.0:
            lam = np.zeros_like(y)
            post_var = np.zeros_like(y)
            post_mean = np.full_like(y, float(prior_mu))
            return post_mean, post_var, lam
        lam = tau2 / (tau2 + sig2)
        post_mean = lam * y + (1.0 - lam) * float(prior_mu)
        post_var = 1.0 / (1.0 / sig2 + 1.0 / tau2)
        return (
            np.asarray(post_mean, dtype=np.float64),
            np.asarray(post_var, dtype=np.float64),
            np.asarray(lam, dtype=np.float64),
        )

    @staticmethod
    def compute_waic_and_mcmc_diagnostics(
        log_lik_draws: ArrayLike,
        chains: ArrayLike | None = None,
    ) -> BDAComparisonAndDiagnostics:
        """
        Compute WAIC (BDA3, Ch. 7 Eqs. 7.11-7.13) from log_lik_draws of shape (n_draws, n_obs),
        plus Split-Rhat and Geyer initial-positive-sequence ESS (Ch. 11 Eqs. 11.3-11.8) if
        chains of shape (n_chains, n_samples) are provided.
        """
        ll = np.asarray(log_lik_draws, dtype=np.float64)
        if ll.ndim != 2 or ll.shape[0] < 2:
            raise ValueError("log_lik_draws must have shape (n_draws >= 2, n_obs).")
        max_ll = np.max(ll, axis=0, keepdims=True)
        lppd_i = np.squeeze(max_ll, axis=0) + np.log(np.mean(np.exp(ll - max_ll), axis=0))
        lppd = float(np.sum(lppd_i))
        mean_ll_i = np.mean(ll, axis=0)
        p_waic1 = float(2.0 * np.sum(lppd_i - mean_ll_i))
        p_waic2 = float(np.sum(np.var(ll, axis=0, ddof=1)))
        elppd_waic = lppd - p_waic2
        waic = -2.0 * elppd_waic

        r_hat: float | None = None
        n_eff: float | None = None
        if chains is not None:
            ch = np.asarray(chains, dtype=np.float64)
            if ch.ndim != 2 or ch.shape[0] < 2 or ch.shape[1] < 4:
                raise ValueError("chains must have shape (n_chains >= 2, n_samples >= 4).")
            # Split each chain in half per BDA3 Sec. 11.4
            half = ch.shape[1] // 2
            split = np.concatenate([ch[:, :half], ch[:, half : 2 * half]], axis=0)
            m, n = split.shape
            chain_means = np.mean(split, axis=1)
            total_mean = float(np.mean(chain_means))
            b_var = float(n) / float(m - 1) * float(np.sum((chain_means - total_mean) ** 2))
            w_var = float(np.mean(np.var(split, axis=1, ddof=1)))
            var_plus = ((float(n - 1) / float(n)) * w_var) + (b_var / float(n))
            r_hat = math.sqrt(var_plus / w_var) if w_var > 0.0 else 1.0

            # Autocorrelation & Geyer's initial positive sequence for ESS (Eqs. 11.5-11.8)
            rho_sum = 0.0
            rhos: list[float] = []
            for t in range(1, n - 1):
                vt = float(np.mean((split[:, t:] - split[:, :-t]) ** 2))
                rho_t = 1.0 - vt / (2.0 * var_plus) if var_plus > 0.0 else 0.0
                rhos.append(rho_t)
            for k in range(0, len(rhos) - 1, 2):
                pair = rhos[k] + rhos[k + 1]
                if pair < 0.0:
                    break
                rho_sum += pair
            n_eff = float(m * n) / max(1.0 + 2.0 * rho_sum, 1.0)

        return BDAComparisonAndDiagnostics(
            lppd=lppd,
            p_waic1=p_waic1,
            p_waic2=p_waic2,
            elppd_waic=elppd_waic,
            waic=waic,
            r_hat=r_hat,
            n_eff=n_eff,
        )
