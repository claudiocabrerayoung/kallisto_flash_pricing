"""Nonparametric and parametric survival analysis under right censoring.

References:
- Kaplan & Meier (1958), *Nonparametric Estimation from Incomplete Observations*, JASA 53(282), Eqs. (2e)-(2k).
- Collett, D. (2023), *Modelling Survival Data in Medical Research* (4th ed., Chapman & Hall/CRC):
  - Chapter 2: Product-Limit estimator, Greenwood SE (2.12), complementary log-log `log(-log S(t))` CI (2.2.3),
    Mantel-Haenszel two-group log-rank test Eqs. (2.18)-(2.23).
  - Chapter 5: Weibull PH Eqs. (5.4)-(5.5) & Weibull AFT Eqs. (5.66)-(5.68) right-censored MLE.
  - Chapter 11.3: Restricted Mean Survival Time (RMST) & standard error (p. 340).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.stats import chi2, norm

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SurvivalCurvePoint:
    """Single step on the Kaplan-Meier Product-Limit survival curve."""

    time: float
    n_at_risk: int
    n_events: int
    n_censored_before: int
    survival: float
    greenwood_se: float
    ci_lower_loglog: float
    ci_upper_loglog: float


@dataclass(frozen=True)
class KaplanMeierResult:
    """Full Kaplan-Meier curve, median survival time, and optional Restricted Mean Survival Time."""

    points: tuple[SurvivalCurvePoint, ...]
    median_survival_time: float | None
    rmst: float
    rmst_se: float


@dataclass(frozen=True)
class LogRankTestResult:
    """Mantel-Haenszel / Peto-Mantel-Haenszel two-group log-rank test output (Collett Eq. 2.20-2.23)."""

    statistic_U_L: float
    variance_V_L: float
    chi_square_W_L: float
    p_value: float


@dataclass(frozen=True)
class CompetingRiskClaimRealizationResult:
    """Aalen-Johansen two-cause claim settlement vs. final denial realization (ASC 606 healthcare AR)."""

    horizon_tau: float
    cum_incidence_paid: float
    cum_incidence_denied: float
    still_pending_prob: float
    net_expected_realization_fraction: float
    implicit_price_concession_fraction: float


class KaplanMeierEstimator:
    """Product-Limit estimator with Greenwood SE, complementary log-log CIs, RMST, and log-rank test."""

    @staticmethod
    def fit(
        times: ArrayLike,
        events: ArrayLike,
        tau: float | None = None,
        confidence_level: float = 0.95,
    ) -> KaplanMeierResult:
        """Fits Kaplan-Meier survival curve, log(-log S(t)) CIs, median survival, and RMST up to tau."""
        t_arr = np.asarray(times, dtype=np.float64)
        e_arr = np.asarray(events, dtype=np.int64)
        if t_arr.ndim != 1 or t_arr.shape != e_arr.shape or len(t_arr) == 0:
            raise ValueError("times and events must be matching non-empty 1D arrays.")
        if np.any(t_arr < 0.0) or not np.all(np.isin(e_arr, (0, 1))):
            raise ValueError("times must be >= 0 and events must be binary (0 or 1).")
        if not 0.0 < confidence_level < 1.0:
            raise ValueError("confidence_level must lie strictly in (0, 1).")

        z = float(norm.ppf(0.5 + 0.5 * confidence_level))
        order = np.argsort(t_arr, kind="mergesort")
        t_sorted = t_arr[order]
        e_sorted = e_arr[order]

        unique_event_times = sorted(
            {float(t_sorted[i]) for i in range(len(t_sorted)) if e_sorted[i] == 1}
        )
        surv = 1.0
        greenwood_sum = 0.0
        pts: list[SurvivalCurvePoint] = []
        prev_event_t = -1.0

        for tj in unique_event_times:
            n_at_risk = int(np.sum(t_sorted >= tj))
            d_j = int(np.sum((t_sorted == tj) & (e_sorted == 1)))
            c_before = int(np.sum((t_sorted >= prev_event_t) & (t_sorted < tj) & (e_sorted == 0)))
            prev_event_t = tj
            if n_at_risk <= 0:
                continue
            surv *= 1.0 - (float(d_j) / float(n_at_risk))
            if n_at_risk > d_j > 0:
                greenwood_sum += float(d_j) / (float(n_at_risk) * float(n_at_risk - d_j))
            gw_se = surv * math.sqrt(max(0.0, greenwood_sum))

            # Collett Sec. 2.2.3 complementary log-log bounds S(t)^{exp(+- z * SE_loglog)}
            if 0.0 < surv < 1.0 and greenwood_sum > 0.0:
                log_s = math.log(surv)
                se_loglog = math.sqrt(greenwood_sum) / abs(log_s)
                ci_lo = surv ** math.exp(z * se_loglog)
                ci_hi = surv ** math.exp(-z * se_loglog)
            elif surv >= 1.0:
                ci_lo, ci_hi = 1.0, 1.0
            else:
                ci_lo, ci_hi = 0.0, 0.0

            pts.append(
                SurvivalCurvePoint(
                    time=tj,
                    n_at_risk=n_at_risk,
                    n_events=d_j,
                    n_censored_before=c_before,
                    survival=surv,
                    greenwood_se=gw_se,
                    ci_lower_loglog=ci_lo,
                    ci_upper_loglog=ci_hi,
                )
            )

        median_t = next((p.time for p in pts if p.survival <= 0.5), None)
        horizon = float(np.max(t_arr)) if tau is None else float(tau)
        rmst_val, rmst_se = KaplanMeierEstimator._compute_rmst_and_se(pts, horizon)
        return KaplanMeierResult(
            points=tuple(pts),
            median_survival_time=median_t,
            rmst=rmst_val,
            rmst_se=rmst_se,
        )

    @staticmethod
    def _compute_rmst_and_se(pts: Sequence[SurvivalCurvePoint], tau: float) -> tuple[float, float]:
        """Collett Sec. 11.3 (p. 340) Restricted Mean Survival Time int_0^tau S(u) du and Greenwood-type SE."""
        if tau <= 0.0:
            return 0.0, 0.0
        boundaries: list[tuple[float, float]] = [(0.0, 1.0)]
        for p in pts:
            if p.time < tau:
                boundaries.append((p.time, p.survival))
        t_grid = [b[0] for b in boundaries] + [tau]
        s_grid = [b[1] for b in boundaries]
        areas = [s_grid[i] * (t_grid[i + 1] - t_grid[i]) for i in range(len(s_grid))]
        rmst_total = sum(areas)

        # Tail integrals A_j = int_{t_(j)}^tau S(u) du for each event time t_(j) < tau
        var_sum = 0.0
        for idx, p in enumerate(pts):
            if p.time >= tau:
                break
            a_j = sum(areas[idx + 1 :])
            if p.n_at_risk > p.n_events and p.n_events > 0:
                var_sum += (a_j**2) * (
                    float(p.n_events) / (float(p.n_at_risk) * float(p.n_at_risk - p.n_events))
                )
        return rmst_total, math.sqrt(max(0.0, var_sum))

    @staticmethod
    def log_rank_test(
        times_1: ArrayLike,
        events_1: ArrayLike,
        times_2: ArrayLike,
        events_2: ArrayLike,
    ) -> LogRankTestResult:
        """Mantel-Haenszel / Peto-Mantel-Haenszel two-sample log-rank test (Collett Eqs. 2.18-2.23)."""
        t1 = np.asarray(times_1, dtype=np.float64)
        e1 = np.asarray(events_1, dtype=np.int64)
        t2 = np.asarray(times_2, dtype=np.float64)
        e2 = np.asarray(events_2, dtype=np.int64)
        if t1.shape != e1.shape or t2.shape != e2.shape or len(t1) == 0 or len(t2) == 0:
            raise ValueError("Both groups require non-empty matching time and event arrays.")

        death_times = sorted(
            {
                *{float(t1[i]) for i in range(len(t1)) if e1[i] == 1},
                *{float(t2[i]) for i in range(len(t2)) if e2[i] == 1},
            }
        )
        u_l = 0.0
        v_l = 0.0
        for tj in death_times:
            n1j = int(np.sum(t1 >= tj))
            n2j = int(np.sum(t2 >= tj))
            nj = n1j + n2j
            if nj <= 1:
                continue
            d1j = int(np.sum((t1 == tj) & (e1 == 1)))
            d2j = int(np.sum((t2 == tj) & (e2 == 1)))
            dj = d1j + d2j
            e1j = float(n1j * dj) / float(nj)
            v1j = float(n1j * n2j * dj * (nj - dj)) / float((nj**2) * (nj - 1))
            u_l += float(d1j) - e1j
            v_l += v1j

        w_l = (u_l**2) / v_l if v_l > 0.0 else 0.0
        p_val = float(chi2.sf(w_l, df=1))
        return LogRankTestResult(
            statistic_U_L=u_l,
            variance_V_L=v_l,
            chi_square_W_L=w_l,
            p_value=p_val,
        )

    @staticmethod
    def competing_risk_claim_realization(
        times: ArrayLike,
        event_types: ArrayLike,
        tau: float | None = None,
    ) -> CompetingRiskClaimRealizationResult:
        """
        Aalen-Johansen nonparametric competing-risk estimator for ASC 606 claim settlement
        (event_type=1) vs. unrecoverable denial (event_type=2), with pending censored AR (event_type=0).
        """
        t_arr = np.asarray(times, dtype=np.float64)
        e_arr = np.asarray(event_types, dtype=np.int64)
        if t_arr.ndim != 1 or t_arr.shape != e_arr.shape or len(t_arr) == 0:
            raise ValueError("times and event_types must be matching non-empty 1D arrays.")
        if np.any(t_arr < 0.0) or not np.all(np.isin(e_arr, (0, 1, 2))):
            raise ValueError(
                "times must be >= 0 and event_types must lie in {0=censored, 1=paid, 2=denied}."
            )

        horizon = float(np.max(t_arr)) if tau is None else float(tau)
        event_times = sorted(
            {
                float(t_arr[i])
                for i in range(len(t_arr))
                if e_arr[i] in (1, 2) and t_arr[i] <= horizon
            }
        )
        s_all = 1.0
        cif_paid = 0.0
        cif_denied = 0.0

        for tj in event_times:
            n_at_risk = int(np.sum(t_arr >= tj))
            if n_at_risk <= 0:
                continue
            d_paid = int(np.sum((t_arr == tj) & (e_arr == 1)))
            d_denied = int(np.sum((t_arr == tj) & (e_arr == 2)))
            cif_paid += s_all * (float(d_paid) / float(n_at_risk))
            cif_denied += s_all * (float(d_denied) / float(n_at_risk))
            s_all *= 1.0 - (float(d_paid + d_denied) / float(n_at_risk))

        resolved = cif_paid + cif_denied
        concession_frac = (cif_denied / resolved) if resolved > 1e-12 else 0.0
        return CompetingRiskClaimRealizationResult(
            horizon_tau=horizon,
            cum_incidence_paid=cif_paid,
            cum_incidence_denied=cif_denied,
            still_pending_prob=s_all,
            net_expected_realization_fraction=cif_paid,
            implicit_price_concession_fraction=concession_frac,
        )


@dataclass(frozen=True)
class WeibullFitResult:
    """Right-censored Weibull Proportional Hazards and AFT MLE summary (Collett Ch. 5)."""

    scale_lambda: float
    shape_gamma: float
    ph_beta: tuple[float, ...]
    aft_alpha: tuple[float, ...]
    aft_mu: float
    aft_sigma: float
    log_likelihood: float
    converged: bool


class WeibullSurvivalFitter:
    """Exact right-censored MLE for Weibull PH and AFT regression models (Collett Secs. 5.1.2, 5.12.1)."""

    @staticmethod
    def fit(
        times: ArrayLike,
        events: ArrayLike,
        covariates: ArrayLike | None = None,
    ) -> WeibullFitResult:
        """Maximizes right-censored Weibull log-likelihood and returns both PH and AFT parameters."""
        t_arr = np.asarray(times, dtype=np.float64)
        d_arr = np.asarray(events, dtype=np.float64)
        if t_arr.ndim != 1 or t_arr.shape != d_arr.shape or np.any(t_arr <= 0.0):
            raise ValueError("times must be strictly positive 1D array matching events.")
        if int(np.sum(d_arr)) < 1:
            raise ValueError("At least one uncensored event is required for MLE.")

        if covariates is None:
            x_mat = np.zeros((len(t_arr), 0), dtype=np.float64)
        else:
            x_mat = np.asarray(covariates, dtype=np.float64)
            if x_mat.ndim == 1:
                x_mat = x_mat.reshape(-1, 1)
            if x_mat.shape[0] != len(t_arr):
                raise ValueError("covariates row count must match len(times).")
        p = x_mat.shape[1]
        log_t = np.log(t_arr)

        def neg_log_lik(params: FloatArray) -> float:
            log_lam = float(params[0])
            log_gam = float(params[1])
            beta = params[2:]
            gam = math.exp(np.clip(log_gam, -10.0, 10.0))
            eta = x_mat @ beta if p > 0 else 0.0
            log_hazard = log_lam + log_gam + (gam - 1.0) * log_t + eta
            cum_hazard = np.exp(np.clip(log_lam + eta + gam * log_t, -50.0, 50.0))
            ll = float(np.sum(d_arr * log_hazard - cum_hazard))
            return -ll

        init = np.zeros(2 + p, dtype=np.float64)
        init[0] = math.log(max(1e-6, float(np.sum(d_arr)) / float(np.sum(t_arr))))
        res = minimize(neg_log_lik, init, method="BFGS")
        if not res.success:
            res = minimize(neg_log_lik, init, method="L-BFGS-B")

        lam = math.exp(float(res.x[0]))
        gam = math.exp(float(res.x[1]))
        beta = tuple(float(v) for v in res.x[2:])
        # Collett Sec. 5.12.1 exact correspondence: alpha = -beta / gamma, sigma = 1/gamma, mu = -log(lambda)/gamma
        sigma = 1.0 / gam
        mu = -math.log(lam) / gam
        alpha = tuple(-b / gam for b in beta)
        return WeibullFitResult(
            scale_lambda=lam,
            shape_gamma=gam,
            ph_beta=beta,
            aft_alpha=alpha,
            aft_mu=mu,
            aft_sigma=sigma,
            log_likelihood=-float(res.fun),
            converged=bool(res.success),
        )

    @staticmethod
    def predict_survival(fit_res: WeibullFitResult, t: float, x: Sequence[float] = ()) -> float:
        """Collett Eq. (5.68): S_i(t) = exp(-exp(beta^T x) * lambda * t^gamma)."""
        if t < 0.0:
            raise ValueError("t must be non-negative.")
        if t == 0.0:
            return 1.0
        eta = sum(b * xv for b, xv in zip(fit_res.ph_beta, x, strict=True))
        return math.exp(-math.exp(eta) * fit_res.scale_lambda * (t**fit_res.shape_gamma))

    @staticmethod
    def predict_quantile(
        fit_res: WeibullFitResult, p_event: float, x: Sequence[float] = ()
    ) -> float:
        """Returns event-time quantile t(p) solving 1 - S_i(t) = p_event."""
        if not 0.0 < p_event < 1.0:
            raise ValueError("p_event must lie strictly in (0, 1).")
        eta = sum(b * xv for b, xv in zip(fit_res.ph_beta, x, strict=True))
        denom = fit_res.scale_lambda * math.exp(eta)
        return float((-math.log(1.0 - p_event) / denom) ** (1.0 / fit_res.shape_gamma))

    @staticmethod
    def net_realizable_cash_curve(
        fit_res: WeibullFitResult,
        t: float,
        terminal_denial_rate_pi: float,
        x: Sequence[float] = (),
    ) -> float:
        """Cure-fraction ASC 606 net realizable cash share (1 - pi_deny) * (1 - S_cond(t | x))."""
        if not 0.0 <= terminal_denial_rate_pi <= 1.0:
            raise ValueError("terminal_denial_rate_pi must lie in [0, 1].")
        s_cond = WeibullSurvivalFitter.predict_survival(fit_res, t, x=x)
        return (1.0 - terminal_denial_rate_pi) * (1.0 - s_cond)
