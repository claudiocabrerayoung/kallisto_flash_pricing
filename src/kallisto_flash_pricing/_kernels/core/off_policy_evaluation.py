"""
Off-Policy Evaluation (OPE) for Contextual Bandits and Reinforcement Learning.

Pure core mathematical module (no infrastructure, domain, or I/O dependencies).

Grounded in:
- Wang, Y.-X., Agarwal, A., & Dudik, M. (2017). Optimal and adaptive off-policy
  evaluation in contextual bandits. *ICML 2017*, PMLR 70.
- Uehara, M., Shi, C., & Kallus, N. (2026). A review of off-policy evaluation in
  reinforcement learning. *Statistical Science*, 41(3), 561-581.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BanditOPEResult:
    """Result from contextual bandit OPE estimator with MSE diagnostics."""

    estimate: float
    standard_error: float
    selected_tau: float | None = None
    estimated_var: float | None = None
    estimated_bias_sq: float | None = None


class ContextualBanditOPEEvaluator:
    """
    DM, IPS, Doubly Robust (DR), Trimmed IPS, exact SWITCH, and SWITCH-DR estimators
    with automatic MSE-upper-bound threshold selection (Wang, Agarwal, & Dudik, 2017,
    Eqs. 2-4, 7-9, pp. 2-6).
    """

    @staticmethod
    def importance_weights(pi_logged: ArrayLike, mu_logged: ArrayLike) -> FloatArray:
        """Compute importance ratios rho_i = pi(a_i | x_i) / mu(a_i | x_i)."""
        pi = np.asarray(pi_logged, dtype=np.float64)
        mu = np.asarray(mu_logged, dtype=np.float64)
        if pi.shape != mu.shape or np.any(mu <= 0.0):
            raise ValueError("mu_logged must match pi_logged and be strictly positive.")
        return np.asarray(pi / mu, dtype=np.float64)

    @staticmethod
    def direct_method(pi_all_actions: ArrayLike, r_hat_all_actions: ArrayLike) -> BanditOPEResult:
        """Direct Method (DM) Eq. (3): (1/n) sum_i sum_a pi(a | x_i) r_hat(x_i, a)."""
        pi_mat = np.asarray(pi_all_actions, dtype=np.float64)
        r_mat = np.asarray(r_hat_all_actions, dtype=np.float64)
        if pi_mat.shape != r_mat.shape or pi_mat.ndim != 2:
            raise ValueError("pi_all_actions and r_hat_all_actions must be matching 2D matrices.")
        vals = np.sum(pi_mat * r_mat, axis=1)
        est = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        return BanditOPEResult(estimate=est, standard_error=se)

    @classmethod
    def inverse_propensity_scoring(
        cls,
        rewards: ArrayLike,
        pi_logged: ArrayLike,
        mu_logged: ArrayLike,
        clip_max: float | None = None,
    ) -> BanditOPEResult:
        """Normalized IPS (with optional weight clipping or Trimmed IPS mask)."""
        r = np.asarray(rewards, dtype=np.float64)
        rho = cls.importance_weights(pi_logged, mu_logged)
        if clip_max is not None:
            rho = np.minimum(rho, clip_max)
        vals = rho * r
        est = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        return BanditOPEResult(estimate=est, standard_error=se, selected_tau=clip_max)

    @classmethod
    def doubly_robust(
        cls,
        rewards: ArrayLike,
        pi_logged: ArrayLike,
        mu_logged: ArrayLike,
        r_hat_logged: ArrayLike,
        pi_all_actions: ArrayLike,
        r_hat_all_actions: ArrayLike,
    ) -> BanditOPEResult:
        """Doubly Robust (DR) Eq. (4) (Dudik et al., 2011; Wang et al., 2017, Eq. 4)."""
        r = np.asarray(rewards, dtype=np.float64)
        r_hat_i = np.asarray(r_hat_logged, dtype=np.float64)
        rho = cls.importance_weights(pi_logged, mu_logged)
        dm_vals = np.sum(
            np.asarray(pi_all_actions, dtype=np.float64)
            * np.asarray(r_hat_all_actions, dtype=np.float64),
            axis=1,
        )
        vals = rho * (r - r_hat_i) + dm_vals
        est = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        return BanditOPEResult(estimate=est, standard_error=se)

    @staticmethod
    def _switch_terms(
        tau: float,
        rewards: FloatArray,
        rho_logged: FloatArray,
        r_hat_logged: FloatArray,
        pi_all: FloatArray,
        mu_all: FloatArray,
        r_hat_all: FloatArray,
        use_dr: bool,
    ) -> FloatArray:
        rho_all = pi_all / mu_all
        le_mask_logged = rho_logged <= tau
        gt_mask_all = rho_all > tau
        dm_gt = np.sum(pi_all * r_hat_all * gt_mask_all, axis=1)
        if use_dr:
            le_mask_all = ~gt_mask_all
            dm_le = np.sum(pi_all * r_hat_all * le_mask_all, axis=1)
            return rho_logged * (rewards - r_hat_logged) * le_mask_logged + dm_le + dm_gt
        return rewards * rho_logged * le_mask_logged + dm_gt

    @classmethod
    def evaluate_switch(
        cls,
        rewards: ArrayLike,
        logged_actions: Sequence[int],
        pi_all_actions: ArrayLike,
        mu_all_actions: ArrayLike,
        r_hat_all_actions: ArrayLike,
        r_max: float = 1.0,
        tau: float | None = None,
        use_dr: bool = True,
        tau_grid: Sequence[float] | None = None,
    ) -> BanditOPEResult:
        """
        Evaluate exact SWITCH (Eq. 7) or SWITCH-DR estimator with automatic MSE-optimal
        threshold tuning (Wang, Agarwal, & Dudik, 2017, Sec. 4.1-4.2, Eqs. 7-9):
            tau_hat = argmin_tau [Var_hat_tau + Bias_hat_tau^2]
        where Var_hat_tau = (1/n^2) sum (Y_i(tau) - Y_bar(tau))^2
        and   Bias_hat_tau = (1/n) sum_i E_pi[R_max * 1{rho > tau} | x_i].
        """
        r = np.asarray(rewards, dtype=np.float64)
        pi_all = np.asarray(pi_all_actions, dtype=np.float64)
        mu_all = np.asarray(mu_all_actions, dtype=np.float64)
        r_hat_all = np.asarray(r_hat_all_actions, dtype=np.float64)
        n = len(r)
        if (
            len(logged_actions) != n
            or pi_all.shape[0] != n
            or pi_all.shape != mu_all.shape
            or pi_all.shape != r_hat_all.shape
        ):
            raise ValueError("Mismatched sample or action dimensions across inputs.")
        if np.any(mu_all <= 0.0):
            raise ValueError("Logging propensities must be strictly positive.")

        idx = np.arange(n)
        act = np.asarray(logged_actions, dtype=np.int64)
        rho_all = pi_all / mu_all
        rho_logged = rho_all[idx, act]
        r_hat_logged = r_hat_all[idx, act]

        if tau is not None:
            grid = [float(tau)]
        elif tau_grid is not None:
            grid = [float(t) for t in tau_grid]
        else:
            candidates = np.unique(
                np.concatenate([rho_all.ravel(), [0.0, float(np.max(rho_all)) + 1.0]])
            )
            if len(candidates) > 50:
                grid = [float(x) for x in np.quantile(candidates, np.linspace(0.0, 1.0, 50))]
            else:
                grid = [float(x) for x in candidates]

        best_mse = float("inf")
        best_res: BanditOPEResult | None = None
        for t_cand in grid:
            y_terms = cls._switch_terms(
                t_cand, r, rho_logged, r_hat_logged, pi_all, mu_all, r_hat_all, use_dr=use_dr
            )
            est = float(np.mean(y_terms))
            var_hat = float(np.mean((y_terms - est) ** 2) / float(n))
            bias_term = float(np.mean(np.sum(pi_all * (rho_all > t_cand), axis=1)) * r_max)
            bias_sq = bias_term * bias_term
            mse_hat = var_hat + bias_sq
            if mse_hat < best_mse:
                best_mse = mse_hat
                se = float(np.std(y_terms, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
                best_res = BanditOPEResult(
                    estimate=est,
                    standard_error=se,
                    selected_tau=t_cand,
                    estimated_var=var_hat,
                    estimated_bias_sq=bias_sq,
                )
        assert best_res is not None
        return best_res


class MarkovDecisionOPEEvaluator:
    """
    Marginalized Importance Sampling (MIS) and Double Reinforcement Learning (DRL / EIF)
    Breaking the Curse of Horizon in Markovian MDPs (Uehara, Shi, & Kallus, 2026,
    Sec. 3.5 & Sec. 4.3, Eqs. 8-9, 14).
    """

    @staticmethod
    def marginalized_importance_sampling(
        rewards: ArrayLike,
        marginal_density_ratios: ArrayLike,
        gamma: float,
    ) -> tuple[float, float]:
        """
        MIS estimator (Uehara, Shi, & Kallus, 2026, Sec. 4.3, p. 13):
            J_hat_MIS = (1 - gamma)^{-1} * E_N[mu_hat*(s, a) * r].
        Returns (estimate, standard_error).
        """
        if not 0.0 <= gamma < 1.0:
            raise ValueError("Discount factor gamma must lie in [0, 1).")
        r = np.asarray(rewards, dtype=np.float64)
        mu_star = np.asarray(marginal_density_ratios, dtype=np.float64)
        if r.shape != mu_star.shape or len(r) == 0:
            raise ValueError(
                "rewards and marginal_density_ratios must have matching non-empty shape."
            )
        scale = 1.0 / (1.0 - gamma)
        vals = scale * mu_star * r
        est = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        return est, se

    @staticmethod
    def double_reinforcement_learning(
        initial_q_target: ArrayLike,
        rewards: ArrayLike,
        q_hat_sa: ArrayLike,
        v_hat_next_target: ArrayLike,
        marginal_density_ratios: ArrayLike,
        gamma: float,
        z_alpha: float = 1.95996398454,
    ) -> tuple[float, float, float, float]:
        """
        Semiparametrically efficient Double Reinforcement Learning (DRL) estimator
        using the stationary MDP Efficient Influence Function (Uehara, Shi, & Kallus, 2026,
        Thm. 5 Eq. 14 & Sec. 4.3, pp. 12-13):
            J_hat_DRL = E_initial[q_hat(s0, pi_e)]
                      + (1 - gamma)^{-1} E_N[mu_hat*(s, a) * (r + gamma * v_hat(s') - q_hat(s, a))].

        Returns:
            (estimate, standard_error, ci_lower, ci_upper)
        """
        if not 0.0 <= gamma < 1.0:
            raise ValueError("Discount factor gamma must lie in [0, 1).")
        q0 = np.asarray(initial_q_target, dtype=np.float64)
        r = np.asarray(rewards, dtype=np.float64)
        q_sa = np.asarray(q_hat_sa, dtype=np.float64)
        v_next = np.asarray(v_hat_next_target, dtype=np.float64)
        mu_star = np.asarray(marginal_density_ratios, dtype=np.float64)
        if not (r.shape == q_sa.shape == v_next.shape == mu_star.shape) or len(r) == 0:
            raise ValueError("Transition arrays must share identical non-empty shape.")
        td_residuals = (1.0 / (1.0 - gamma)) * mu_star * (r + gamma * v_next - q_sa)
        init_mean = float(np.mean(q0))
        est = init_mean + float(np.mean(td_residuals))
        var_td = float(np.var(td_residuals, ddof=1)) / float(len(r)) if len(r) > 1 else 0.0
        var_init = float(np.var(q0, ddof=1)) / float(len(q0)) if len(q0) > 1 else 0.0
        se = math.sqrt(max(0.0, var_td + var_init))
        return est, se, est - z_alpha * se, est + z_alpha * se


@dataclass(frozen=True)
class GessAxiomReport:
    """Axiom C1-C5 classification and values for Generalized ESS measures (Martino et al.)."""

    kong_p2: float
    hellinger_s_half: float
    entropy_perplexity: float
    max_weight_d_inf: float
    uniform_equals_n: bool
    bounds_satisfied: bool
    scale_rate_invariant: bool


class GeneralizedDiscrepancyESS:
    """Generalized Importance Sampling ESS family and axioms C1-C5 (Martino et al., Eqs. 17-23)."""

    @staticmethod
    def normalize_weights(weights: ArrayLike) -> FloatArray:
        """Normalizes non-negative IS weights so sum(w_bar) == 1."""
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or len(w) == 0 or np.any(w < 0.0):
            raise ValueError("weights must be a non-empty 1D array of non-negative values.")
        total = float(np.sum(w))
        if total <= 0.0:
            raise ValueError("At least one weight must be strictly positive.")
        return np.asarray(w / total, dtype=np.float64)

    @classmethod
    def kong_ess(cls, weights: ArrayLike) -> float:
        """Proper-Stable L2 discrepancy family P_N^(2) = 1 / sum(w_bar^2)."""
        w_bar = cls.normalize_weights(weights)
        return 1.0 / float(np.sum(w_bar**2))

    @classmethod
    def hellinger_s_half_ess(cls, weights: ArrayLike) -> float:
        """Proper-Stable discrepancy family S_N^(1/2) = (sum sqrt(w_bar))^2 (Martino et al. Eq. 23)."""
        w_bar = cls.normalize_weights(weights)
        return float(np.sum(np.sqrt(w_bar))) ** 2

    @classmethod
    def perplexity_ess(cls, weights: ArrayLike) -> float:
        """Shannon entropy perplexity ESS = 2^{H(w_bar)}."""
        w_bar = cls.normalize_weights(weights)
        pos = w_bar[w_bar > 0.0]
        h = -float(np.sum(pos * np.log2(pos)))
        return float(2.0**h)

    @classmethod
    def max_weight_ess(cls, weights: ArrayLike) -> float:
        """Proper-Stable L_inf discrepancy family D_N^(inf) = 1 / max(w_bar) (Table 3)."""
        w_bar = cls.normalize_weights(weights)
        return 1.0 / float(np.max(w_bar))

    @classmethod
    def d_family_ess(cls, weights: ArrayLike, r: float) -> float:
        """Parametric discrepancy family D_N^(r) (Martino et al. Eq. 18, r > 0, r != 1)."""
        if r <= 0.0 or abs(r - 1.0) < 1e-12:
            raise ValueError("r must be > 0 and != 1 for Eq. (18) closed form.")
        w_bar = cls.normalize_weights(weights)
        n = len(w_bar)
        if n == 1:
            return 1.0
        lp_norm = float(np.sum(w_bar**r)) ** (1.0 / r)
        n_pow = float(n) ** (1.0 / r)
        a_r = (n - 1) / (n - n_pow)
        b_r = (1.0 - n_pow) / (n - n_pow)
        return float(1.0 / (a_r * lp_norm + b_r))

    @classmethod
    def verify_axioms(cls, weights: ArrayLike, replication_M: int = 2) -> GessAxiomReport:
        """Verifies Martino et al. C1-C5 bounds and C5 stability rate invariance E_MN(v)/(MN) == E_N(w)/N."""
        w_bar = cls.normalize_weights(weights)
        n = len(w_bar)
        p2 = cls.kong_ess(w_bar)
        s_half = cls.hellinger_s_half_ess(w_bar)
        perp = cls.perplexity_ess(w_bar)
        d_inf = cls.max_weight_ess(w_bar)

        v_rep = np.tile(w_bar / float(replication_M), replication_M)
        p2_rep = cls.kong_ess(v_rep)
        s_half_rep = cls.hellinger_s_half_ess(v_rep)
        d_inf_rep = cls.max_weight_ess(v_rep)
        c5_ok = (
            abs((p2 / n) - (p2_rep / (replication_M * n))) < 1e-9
            and abs((s_half / n) - (s_half_rep / (replication_M * n))) < 1e-9
            and abs((d_inf / n) - (d_inf_rep / (replication_M * n))) < 1e-9
        )
        u_ok = (
            abs(cls.kong_ess(np.ones(n)) - float(n)) < 1e-9
            and abs(cls.hellinger_s_half_ess(np.ones(n)) - float(n)) < 1e-9
        )
        b_ok = all(1.0 - 1e-9 <= val <= float(n) + 1e-9 for val in (p2, s_half, perp, d_inf))
        return GessAxiomReport(
            kong_p2=p2,
            hellinger_s_half=s_half,
            entropy_perplexity=perp,
            max_weight_d_inf=d_inf,
            uniform_equals_n=u_ok,
            bounds_satisfied=b_ok,
            scale_rate_invariant=c5_ok,
        )


class ShannonChannelMetrics:
    """Discrete information-theoretic entropy, equivocation, mutual information, and redundancy (Shannon, 1948)."""

    @staticmethod
    def discrete_entropy(probs: ArrayLike, base: float = 2.0) -> float:
        """Theorem 2: H(X) = -sum_i p_i log_b(p_i)."""
        p = np.asarray(probs, dtype=np.float64)
        if p.ndim != 1 or len(p) == 0 or np.any(p < -1e-12) or abs(float(np.sum(p)) - 1.0) > 1e-6:
            raise ValueError("probs must be a valid 1D probability simplex.")
        pos = p[p > 0.0]
        return -float(np.sum(pos * (np.log(pos) / math.log(base))))

    @classmethod
    def joint_and_conditional_entropy(
        cls, joint_probs: ArrayLike, base: float = 2.0
    ) -> tuple[float, float, float, float]:
        """Returns (H(X), H(Y), H(X,Y), H(X|Y) equivocation, wait -> returns (H_X, H_Y, H_XY, H_X_given_Y)."""
        pxy = np.asarray(joint_probs, dtype=np.float64)
        if pxy.ndim != 2 or np.any(pxy < -1e-12) or abs(float(np.sum(pxy)) - 1.0) > 1e-6:
            raise ValueError("joint_probs must be a valid 2D probability table summing to 1.")
        px = np.sum(pxy, axis=1)
        py = np.sum(pxy, axis=0)
        h_x = cls.discrete_entropy(px, base=base)
        h_y = cls.discrete_entropy(py, base=base)
        pos = pxy[pxy > 0.0]
        h_xy = -float(np.sum(pos * (np.log(pos) / math.log(base))))
        h_x_given_y = max(0.0, h_xy - h_y)
        return h_x, h_y, h_xy, h_x_given_y

    @classmethod
    def redundancy(cls, probs: ArrayLike) -> float:
        """Shannon Part I Sec. 7: Redundancy R = 1 - H(X) / log_2(|X|)."""
        p = np.asarray(probs, dtype=np.float64)
        n = len(p)
        if n <= 1:
            return 0.0
        h_x = cls.discrete_entropy(p, base=2.0)
        return 1.0 - (h_x / math.log2(float(n)))
