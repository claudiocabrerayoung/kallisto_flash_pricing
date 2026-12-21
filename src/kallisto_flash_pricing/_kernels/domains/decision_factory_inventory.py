"""Right-censored Gaussian Tobit EM demand de-censoring.

Recovers latent uncensored demand mean and standard deviation from stockout-capped
retail sales observations using classical right-censored Tobit EM (Tobin, 1958;
Dempster, Laird, & Rubin, 1977), separating observed stockout-capped sales from
latent unconstrained demand (Powell, 2022; DeJans Jr., 2026).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True, slots=True)
class CensoredDemandEstimate:
    """Comparison of naive capped-sales moments versus right-censored Tobit EM estimates."""

    naive_sales_mean: float
    naive_sales_std: float
    uncensored_mean: float
    uncensored_std: float
    censored_fraction: float


def estimate_uncensored_demand_moments(
    observed_sales: Sequence[float],
    stockout_flags: Sequence[bool],
    *,
    max_em_iters: int = 50,
    tol: float = 1e-6,
) -> CensoredDemandEstimate:
    """Estimate uncensored demand mean and SD from stockout-capped sales via Gaussian Tobit EM."""
    if len(observed_sales) < 2 or len(observed_sales) != len(stockout_flags):
        raise ValueError("observed_sales and stockout_flags must share length >= 2.")

    y = np.asarray(observed_sales, dtype=np.float64)
    cens = np.asarray(stockout_flags, dtype=bool)
    naive_mean = float(np.mean(y))
    naive_std = float(np.std(y, ddof=1))

    cens_frac = float(np.mean(cens))
    if not np.any(cens):
        return CensoredDemandEstimate(
            naive_sales_mean=naive_mean,
            naive_sales_std=naive_std,
            uncensored_mean=naive_mean,
            uncensored_std=naive_std,
            censored_fraction=0.0,
        )

    mu = naive_mean
    sigma = max(naive_std, 1e-3)
    n = float(len(y))

    for _ in range(max_em_iters):
        y_cens = y[cens]
        alpha = (y_cens - mu) / sigma
        # Numerically stable inverse Mills ratio lambda(alpha) = phi(alpha) / sf(alpha)
        sf_vals = np.maximum(stats.norm.sf(alpha), 1e-12)
        lam = stats.norm.pdf(alpha) / sf_vals
        lam = np.where(alpha > 8.0, alpha + 1.0 / np.maximum(alpha, 1e-6), lam)

        cond_mean = mu + sigma * lam
        cond_var_factor = np.maximum(0.0, 1.0 + alpha * lam - lam * lam)
        cond_var = (sigma * sigma) * cond_var_factor

        imputed_d = y.copy()
        imputed_d[cens] = cond_mean

        mu_new = float(np.mean(imputed_d))
        sq_devs = (imputed_d - mu_new) ** 2
        sq_devs[cens] += cond_var
        sigma_new = math.sqrt(max(float(np.sum(sq_devs)) / n, 1e-8))

        if abs(mu_new - mu) <= tol and abs(sigma_new - sigma) <= tol:
            mu, sigma = mu_new, sigma_new
            break
        mu, sigma = mu_new, sigma_new

    return CensoredDemandEstimate(
        naive_sales_mean=naive_mean,
        naive_sales_std=naive_std,
        uncensored_mean=float(mu),
        uncensored_std=float(sigma),
        censored_fraction=cens_frac,
    )
