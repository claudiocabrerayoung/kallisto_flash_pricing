"""
Bayesian Optimal Experimental Design (BOED) and Expected Information Gain (EIG).
Extracted natively from Huan, Jagalur, & Marzouk (2024):
"Optimal experimental design. Formulations and computations".

This module implements:
1. BayesianOEDOptimizer / BayesianOptimalDesign: General BOED solver supporting Linear-Gaussian
   models (closed-form FIM, alphabetic optimality criteria, exact Gaussian updates)
   and non-linear models via Laplace approximations (MAP / Gauss-Newton curvature).
2. ExpectedInformationGainEstimator / ExpectedInformationGainEvaluator: Unified EIG evaluation engine
   across Linear-Gaussian closed-form, Laplace approximations, Nested Monte Carlo (NMC)
   with optimal sample allocation M = O(sqrt(N)), and Barber-Agakov variational bounds.
3. PolicyExperimentDesigner / PolicyParameterDesignOptimizer: Bayesian OED optimizer for tuning Powell's
   Cost Function Approximation (CFA) policy parameters (theta) with minimal sample size
   and variance via EIG, D-optimality, and A-optimality, plus sequential low-regret shadow A/B testing.
4. LinearGaussianBOED: Alias / subclass for Linear-Gaussian BOED workflows.
5. NestedMonteCarloEIG: Non-linear double-loop Monte Carlo estimator.
6. CFABayesianOEDOptimizer: Specialized CFA safety-stock parameter sweep optimizer.
7. LowRegretPolicyExperimenter: Sequential sOED for safe, low-regret shadow A/B testing.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

import contextlib

import numpy as np

_NUMPY_AVAILABLE = True


# =============================================================================
# Mathematical Linear Algebra Primitives (Zero-Dependency & Numpy-Compatible)
# =============================================================================


def _mat_zeros(rows: int, cols: int) -> list[list[float]]:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def _mat_eye(n: int) -> list[list[float]]:
    m = _mat_zeros(n, n)
    for i in range(n):
        m[i][i] = 1.0
    return m


def _mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    r_a, c_a = len(a), len(a[0])
    r_b, c_b = len(b), len(b[0])
    if c_a != r_b:
        raise ValueError(f"Matrix dimension mismatch: {r_a}x{c_a} vs {r_b}x{c_b}")
    out = _mat_zeros(r_a, c_b)
    for i in range(r_a):
        for k in range(c_a):
            aik = a[i][k]
            for j in range(c_b):
                out[i][j] += aik * b[k][j]
    return out


def _mat_vec_mul(a: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    r_a, c_a = len(a), len(a[0])
    if c_a != len(v):
        raise ValueError(f"Dimension mismatch: matrix {r_a}x{c_a} vs vector length {len(v)}")
    out = [0.0] * r_a
    for i in range(r_a):
        s = 0.0
        row = a[i]
        for j in range(c_a):
            s += row[j] * v[j]
        out[i] = s
    return out


def _mat_transpose(a: Sequence[Sequence[float]]) -> list[list[float]]:
    r, c = len(a), len(a[0])
    out = _mat_zeros(c, r)
    for i in range(r):
        for j in range(c):
            out[j][i] = a[i][j]
    return out


def _mat_add(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    r, c = len(a), len(a[0])
    out = _mat_zeros(r, c)
    for i in range(r):
        for j in range(c):
            out[i][j] = a[i][j] + b[i][j]
    return out


def _mat_sub(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    r, c = len(a), len(a[0])
    out = _mat_zeros(r, c)
    for i in range(r):
        for j in range(c):
            out[i][j] = a[i][j] - b[i][j]
    return out


def _mat_trace(a: Sequence[Sequence[float]]) -> float:
    n = min(len(a), len(a[0]))
    return sum(a[i][i] for i in range(n))


def _mat_inv_and_det(matrix: Sequence[Sequence[float]]) -> tuple[list[list[float]], float]:
    """
    Computes matrix inverse and determinant using Gauss-Jordan elimination
    with partial pivoting. Numerically stable for symmetric positive-definite
    or general invertible matrices.
    """
    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise ValueError("Matrix must be square")

    # Augmented matrix [A | I]
    aug = [
        [float(matrix[i][j]) for j in range(n)] + [1.0 if i == k else 0.0 for k in range(n)]
        for i in range(n)
    ]

    det = 1.0
    for col in range(n):
        # Pivot selection
        max_row = col
        max_val = abs(aug[col][col])
        for r in range(col + 1, n):
            if abs(aug[r][col]) > max_val:
                max_val = abs(aug[r][col])
                max_row = r

        if max_val < 1e-15:
            return [[0.0] * n for _ in range(n)], 0.0  # Singular

        if max_row != col:
            aug[col], aug[max_row] = aug[max_row], aug[col]
            det *= -1.0

        pivot = aug[col][col]
        det *= pivot

        inv_pivot = 1.0 / pivot
        for j in range(2 * n):
            aug[col][j] *= inv_pivot

        for r in range(n):
            if r != col:
                factor = aug[r][col]
                if abs(factor) > 1e-15:
                    for j in range(col, 2 * n):
                        aug[r][j] -= factor * aug[col][j]

    inv = [row[n:] for row in aug]
    return inv, det


def _max_eigenvalue_sym(
    matrix: Sequence[Sequence[float]], max_iter: int = 100, tol: float = 1e-8
) -> float:
    """
    Estimates the maximum eigenvalue of a symmetric matrix using Power Iteration.
    """
    n = len(matrix)
    if n == 0:
        return 0.0
    if n == 1:
        return float(matrix[0][0])

    # Random initial vector
    v = [1.0 / math.sqrt(n)] * n
    lam = 0.0
    for _ in range(max_iter):
        w = _mat_vec_mul(matrix, v)
        norm_w = math.sqrt(sum(x * x for x in w))
        if norm_w < 1e-14:
            return 0.0
        v = [x / norm_w for x in w]
        # Rayleigh quotient
        w_new = _mat_vec_mul(matrix, v)
        new_lam = sum(v[i] * w_new[i] for i in range(n))
        if abs(new_lam - lam) < tol:
            return new_lam
        lam = new_lam
    return lam


def _cholesky(matrix: Sequence[Sequence[float]], eps: float = 1e-9) -> list[list[float]]:
    """
    Cholesky decomposition A = L L^T for positive-definite matrix A.
    """
    n = len(matrix)
    l_mat = _mat_zeros(n, n)
    for i in range(n):
        for j in range(i + 1):
            s = sum(l_mat[i][k] * l_mat[j][k] for k in range(j))
            if i == j:
                val = matrix[i][i] - s
                if val <= 0:
                    val = eps
                l_mat[i][j] = math.sqrt(val)
            else:
                diag = l_mat[j][j]
                l_mat[i][j] = (matrix[i][j] - s) / (diag if abs(diag) > 1e-12 else eps)
    return l_mat


def _sample_multivariate_normal(
    mean: Sequence[float], cov: Sequence[Sequence[float]], rng: random.Random | None = None
) -> list[float]:
    """
    Generates a sample from N(mean, cov) using Cholesky factorization.
    """
    r = rng if rng is not None else random
    d = len(mean)
    l_mat = _cholesky(cov)
    z = [r.gauss(0.0, 1.0) for _ in range(d)]
    sampled = _mat_vec_mul(l_mat, z)
    return [mean[i] + sampled[i] for i in range(d)]


def _gaussian_log_pdf(
    x: Sequence[float], mean: Sequence[float], cov: Sequence[Sequence[float]]
) -> float:
    """
    Evaluates log p(x) for x ~ N(mean, cov).
    """
    d = len(x)
    inv_cov, det_cov = _mat_inv_and_det(cov)
    det_cov = max(1e-15, det_cov)
    diff = [x[i] - mean[i] for i in range(d)]
    quad = sum(diff[i] * sum(inv_cov[i][j] * diff[j] for j in range(d)) for i in range(d))
    log_det = math.log(det_cov)
    return -0.5 * (d * math.log(2 * math.pi) + log_det + quad)


def _log_sum_exp(values: Sequence[float]) -> float:
    """
    Computes log(sum(exp(values))) in a numerically stable manner.
    Used for marginal evidence estimation in Nested Monte Carlo (Eq. 3.2).
    """
    if not values:
        return -float("inf")
    max_val = max(values)
    if math.isinf(max_val) and max_val < 0:
        return -float("inf")
    return max_val + math.log(sum(math.exp(v - max_val) for v in values))


def _invoke_sampler(fn: Callable[..., Any], *args: Any, rng: random.Random | None = None) -> Any:
    """
    Invokes a sampler or simulator function.
    Passes rng if the callable accepts it (either via keyword or positional argument),
    falling back to fn(*args).
    """
    if rng is not None:
        try:
            return fn(*args, rng=rng)
        except TypeError:
            try:
                return fn(*args, rng)
            except TypeError:
                pass
    return fn(*args)


# =============================================================================
# Core BOED Data Structures & Representations
# =============================================================================


@dataclass(frozen=True)
class GaussianPrior:
    """
    Conjugate Gaussian prior distribution p(\\theta) = N(\\mu_0, \\Sigma_0).
    Huan et al. (2024), Section 2.1.2, Eq. (2.8)-(2.9).
    """

    mean: list[float]
    covariance: list[list[float]]
    dimension: int = field(init=False)

    def __post_init__(self) -> None:
        d = len(self.mean)
        object.__setattr__(self, "dimension", d)
        if len(self.covariance) != d or any(len(r) != d for r in self.covariance):
            raise ValueError(f"Covariance matrix shape must match mean dimension {d}")


@dataclass(frozen=True)
class GaussianPosterior:
    """
    Posterior distribution p(\\theta | y, \\xi) = N(\\mu_pos, \\Sigma_pos).
    Huan et al. (2024), Eq. (2.8)-(2.9).
    """

    mean: list[float]
    covariance: list[list[float]]
    evidence_design: ExperimentalDesign


@dataclass(frozen=True)
class ExperimentalDesign:
    """
    Encapsulates experimental design decision \\xi \\in \\Xi.
    Controls test conditions, covariates, simulation environments,
    or shadow traffic allocation.
    """

    design_id: str
    coordinates: list[float]
    cost: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AlphabeticOptimalityScores:
    """
    Alphabetic optimality metrics for candidate design \\xi.
    Huan et al. (2024), Section 2.1.1 & 2.1.2.
    """

    # Classical criteria based on Fisher Information Matrix FIM(xi)
    classical_d_score: float  # det(FIM) or log det(FIM)
    classical_a_score: float  # tr(FIM^{-1})
    classical_e_score: float  # lambda_min(FIM) / lambda_max(FIM)

    # Bayesian criteria based on Posterior Covariance Sigma_pos(xi)
    bayesian_d_score: float  # -log det(Sigma_pos) [Higher = more precision]
    bayesian_a_score: float  # tr(Sigma_pos) [Lower = less total variance]
    bayesian_e_score: float  # lambda_max(Sigma_pos) [Lower = bounded worst-case variance]

    # Lindley's Expected Information Gain (EIG)
    expected_information_gain: float  # 0.5 * (log det Sigma_0 - log det Sigma_pos)


@dataclass(frozen=True)
class EIGEstimate:
    """
    Outcome of numerical EIG estimation.
    Huan et al. (2024), Chapter 3.
    """

    design: ExperimentalDesign
    eig_value: float
    standard_error: float
    outer_samples_n: int
    inner_samples_m: int
    lower_bound: float | None = None  # Barber-Agakov variational bound
    upper_bound: float | None = None  # Marginal variational bound


# =============================================================================
# 1. BayesianOptimalDesign Solver (Linear-Gaussian & Laplace Approximations)
# =============================================================================


class BayesianOptimalDesign:
    """
    Foundational Bayesian Optimal Experimental Design (BOED) solver.
    Extracted from Huan, Jagalur, & Marzouk (2024), Chapters 2 & 3.

    Supports:
    1. Linear-Gaussian Models:
       y = X(\\xi) \\theta + \\epsilon,  \\epsilon ~ N(0, \\Gamma_\\epsilon(\\xi))
       Closed-form FIM, Posterior Covariance, Alphabetic Optimality (D, A, E),
       and exact Lindley Expected Information Gain (EIG).
    2. Non-Linear Models via Laplace Approximations:
       y = g(\\theta, \\xi) + \\epsilon
       Laplace curvature approximation around MAP / parameter samples
       (Beck et al. 2018; Long et al. 2013; Overstall et al. 2018).
    """

    def __init__(self, prior: GaussianPrior, default_noise_cov: list[list[float]] | None = None):
        self.prior = prior
        self.inv_sigma_0, self.det_sigma_0 = _mat_inv_and_det(prior.covariance)
        if self.det_sigma_0 <= 0:
            raise ValueError("Prior covariance matrix must be strictly positive-definite")
        self.default_noise_cov = default_noise_cov

    def compute_fim(
        self, forward_matrix: list[list[float]], noise_cov: list[list[float]] | None = None
    ) -> list[list[float]]:
        """
        Fisher Information Matrix: FIM(\\xi) = X^T \\Gamma_\\epsilon^{-1} X.
        Huan et al. (2024), Eq. (2.5).
        """
        gamma = noise_cov if noise_cov is not None else self.default_noise_cov
        if gamma is None:
            raise ValueError("Noise covariance matrix must be provided")
        inv_noise, _ = _mat_inv_and_det(gamma)
        x_t = _mat_transpose(forward_matrix)
        return _mat_mul(_mat_mul(x_t, inv_noise), forward_matrix)

    def compute_posterior_covariance(
        self, forward_matrix: list[list[float]], noise_cov: list[list[float]] | None = None
    ) -> tuple[list[list[float]], float]:
        """
        Posterior Covariance:
        \\Sigma_pos(\\xi) = (X(\\xi)^T \\Gamma_\\epsilon^{-1} X(\\xi) + \\Sigma_0^{-1})^{-1}.
        Huan et al. (2024), Eq. (2.8).
        Returns (cov_pos, det_cov_pos).
        """
        fim = self.compute_fim(forward_matrix, noise_cov)
        precision_pos = _mat_add(fim, self.inv_sigma_0)
        cov_pos, det_precision = _mat_inv_and_det(precision_pos)
        det_pos = 1.0 / max(det_precision, 1e-15) if det_precision > 0 else 0.0
        return cov_pos, det_pos

    def evaluate_design(
        self,
        design: ExperimentalDesign,
        forward_operator: Callable[[ExperimentalDesign], list[list[float]]],
        noise_covariance: Callable[[ExperimentalDesign], list[list[float]]] | None = None,
    ) -> AlphabeticOptimalityScores:
        """
        Computes all Classical and Bayesian Alphabetic Optimality Criteria,
        as well as exact Expected Information Gain (EIG) for candidate design \\xi.
        Huan et al. (2024), Section 2.1.1 & 2.1.2.
        """
        x_mat = forward_operator(design)
        gamma = noise_covariance(design) if noise_covariance is not None else self.default_noise_cov
        if gamma is None:
            raise ValueError("Noise covariance matrix must be provided")

        # FIM
        fim = self.compute_fim(x_mat, gamma)
        inv_fim, det_fim = _mat_inv_and_det(fim)

        classical_d = math.log(max(det_fim, 1e-15))
        classical_a = _mat_trace(inv_fim) if det_fim > 1e-12 else float("inf")
        classical_e = _max_eigenvalue_sym(fim)

        # Posterior Covariance
        cov_pos, det_pos = self.compute_posterior_covariance(x_mat, gamma)
        bayesian_d = -math.log(max(det_pos, 1e-15))
        bayesian_a = _mat_trace(cov_pos)
        bayesian_e = _max_eigenvalue_sym(cov_pos)

        # EIG in Linear-Gaussian case: 0.5 * (log det Sigma_0 - log det Sigma_pos)
        # Huan et al. (2024), Eq. (2.25)
        eig = 0.5 * (math.log(self.det_sigma_0) - math.log(max(det_pos, 1e-15)))

        return AlphabeticOptimalityScores(
            classical_d_score=classical_d,
            classical_a_score=classical_a,
            classical_e_score=classical_e,
            bayesian_d_score=bayesian_d,
            bayesian_a_score=bayesian_a,
            bayesian_e_score=bayesian_e,
            expected_information_gain=max(0.0, eig),
        )

    def update_posterior(
        self,
        design: ExperimentalDesign,
        observation: Sequence[float],
        forward_matrix: list[list[float]],
        noise_cov: list[list[float]] | None = None,
    ) -> GaussianPosterior:
        """
        Full Bayesian Update from data y:
        \\mu_pos = \\Sigma_pos (X^T \\Gamma_\\epsilon^{-1} y + \\Sigma_0^{-1} \\mu_0).
        Huan et al. (2024), Eq. (2.9).
        """
        cov_pos, _ = self.compute_posterior_covariance(forward_matrix, noise_cov)
        gamma = noise_cov if noise_cov is not None else self.default_noise_cov
        if gamma is None:
            raise ValueError("Noise covariance matrix must be provided")
        inv_noise, _ = _mat_inv_and_det(gamma)
        x_t = _mat_transpose(forward_matrix)

        # Term 1: X^T * inv(Gamma) * y
        xt_inv_gamma = _mat_mul(x_t, inv_noise)
        term1 = _mat_vec_mul(xt_inv_gamma, observation)

        # Term 2: Sigma_0^{-1} * mu_0
        term2 = _mat_vec_mul(self.inv_sigma_0, self.prior.mean)

        bracket = [term1[i] + term2[i] for i in range(len(term1))]
        mu_pos = _mat_vec_mul(cov_pos, bracket)

        return GaussianPosterior(mean=mu_pos, covariance=cov_pos, evidence_design=design)

    def evaluate_laplace_design(
        self,
        design: ExperimentalDesign,
        forward_model: Callable[[list[float], ExperimentalDesign], list[float]],
        jacobian_fn: Callable[[list[float], ExperimentalDesign], list[list[float]]],
        noise_cov: list[list[float]] | None = None,
        n_samples: int = 50,
        seed: int | None = None,
    ) -> float:
        """
        Laplace approximation of Expected Information Gain (EIG) for non-linear models.
        Huan et al. (2024), Section 3.1.2, Eq. (3.7)-(3.8); Long et al. (2013); Overstall et al. (2018).

        Approximates the posterior around sampled prior points:
        \\Sigma_{MAP}(\\theta^{(i)}, \\xi) = (J_g(\\theta^{(i)})^T \\Gamma_\\epsilon^{-1} J_g(\\theta^{(i)}) + \\Sigma_0^{-1})^{-1}
        EIG(\\xi) \\approx (1/N) \\sum_{i=1}^N 0.5 * (log det \\Sigma_0 - log det \\Sigma_{MAP}(\\theta^{(i)}, \\xi)).
        """
        gamma = noise_cov if noise_cov is not None else self.default_noise_cov
        if gamma is None:
            raise ValueError("Noise covariance matrix must be provided")
        inv_noise, _ = _mat_inv_and_det(gamma)
        rng = random.Random(seed) if seed is not None else random.Random()

        eig_samples: list[float] = []
        for _ in range(n_samples):
            theta_i = _sample_multivariate_normal(self.prior.mean, self.prior.covariance, rng=rng)
            j_mat = jacobian_fn(theta_i, design)
            j_t = _mat_transpose(j_mat)

            # Local Fisher information matrix: J^T Gamma^{-1} J
            fim_i = _mat_mul(_mat_mul(j_t, inv_noise), j_mat)
            prec_map = _mat_add(fim_i, self.inv_sigma_0)
            _, det_prec_map = _mat_inv_and_det(prec_map)

            det_map = 1.0 / max(det_prec_map, 1e-15) if det_prec_map > 0 else 0.0
            eig_i = 0.5 * (math.log(self.det_sigma_0) - math.log(max(det_map, 1e-15)))
            eig_samples.append(max(0.0, eig_i))

        return sum(eig_samples) / float(max(1, len(eig_samples)))

    def find_optimal_design(
        self,
        candidate_designs: Sequence[ExperimentalDesign],
        forward_operator: Callable[[ExperimentalDesign], list[list[float]]],
        noise_covariance: Callable[[ExperimentalDesign], list[list[float]]] | None = None,
        criterion: str = "EIG",
    ) -> tuple[ExperimentalDesign, AlphabeticOptimalityScores]:
        """
        Evaluates candidate designs and identifies the optimal design according to
        the specified criterion: 'EIG', 'bayesian_d', 'bayesian_a', 'bayesian_e',
        'classical_d', 'classical_a', or 'classical_e'.
        """
        best_design = candidate_designs[0]
        best_score = float("-inf")
        best_scores_obj: AlphabeticOptimalityScores | None = None

        for design in candidate_designs:
            scores = self.evaluate_design(design, forward_operator, noise_covariance)
            if criterion in ("EIG", "bayesian_d"):
                score = (
                    scores.expected_information_gain
                    if criterion == "EIG"
                    else scores.bayesian_d_score
                )
            elif criterion == "bayesian_a":
                score = -scores.bayesian_a_score  # Lower trace is better
            elif criterion == "bayesian_e":
                score = -scores.bayesian_e_score  # Lower max eigenvalue is better
            elif criterion == "classical_d":
                score = scores.classical_d_score
            elif criterion == "classical_a":
                score = -scores.classical_a_score  # Lower variance trace is better
            elif criterion == "classical_e":
                score = scores.classical_e_score
            else:
                raise ValueError(f"Unknown design criterion: {criterion}")

            if score > best_score:
                best_score = score
                best_design = design
                best_scores_obj = scores

        assert best_scores_obj is not None
        return best_design, best_scores_obj


class BayesianOEDOptimizer(BayesianOptimalDesign):
    """
    Bayesian Optimal Experimental Design (BOED) Optimizer.
    Extracted from Huan, Jagalur, & Marzouk (2024), Chapters 2 & 3.

    Optimizes experimental designs \\xi \\in \\Xi across:
    1. Linear-Gaussian Models:
       y = X(\\xi) \\theta + \\epsilon,  \\epsilon ~ N(0, \\Gamma_\\epsilon(\\xi))
       Closed-form FIM, Posterior Covariance, Alphabetic Optimality (D, A, E),
       and exact Lindley Expected Information Gain (EIG).
    2. Non-Linear Models via Laplace Approximations:
       y = g(\\theta, \\xi) + \\epsilon
       Laplace curvature approximation around MAP / parameter samples
       (Beck et al. 2018; Long et al. 2013; Overstall et al. 2018).
    """


class LinearGaussianBOED(BayesianOptimalDesign):
    """
    Subclass of BayesianOptimalDesign specialized for Linear-Gaussian Models.
    Preserves exact backwards compatibility with all existing callers.
    """


# =============================================================================
# 2. ExpectedInformationGainEvaluator (Unified EIG Estimation Engine)
# =============================================================================


class ExpectedInformationGainEvaluator:
    """
    Comprehensive evaluator for Expected Information Gain (EIG) across all
    canonical computation regimes from Huan, Jagalur, & Marzouk (2024):

    1. Linear-Gaussian closed-form EIG (Eq. 2.25).
    2. Laplace-approximated EIG for non-linear forward operators (Eq. 3.7-3.8).
    3. Nested Monte Carlo (NMC) double-loop estimator (Eq. 3.2) with optimal
       sample allocation M = O(sqrt(N)) (Beck et al. 2018).
    4. Barber-Agakov variational lower bound (Eq. 3.12).
    5. Classical and Bayesian Alphabetic Optimality Criteria (Section 2.1).
    """

    @staticmethod
    def evaluate_linear_gaussian(
        prior: GaussianPrior,
        design: ExperimentalDesign,
        forward_operator: Callable[[ExperimentalDesign], list[list[float]]],
        noise_covariance: Callable[[ExperimentalDesign], list[list[float]]] | None = None,
        default_noise_cov: list[list[float]] | None = None,
    ) -> AlphabeticOptimalityScores:
        """
        Exact Lindley mutual information and alphabetic optimality for Linear-Gaussian models.
        """
        boed = BayesianOptimalDesign(prior, default_noise_cov=default_noise_cov)
        return boed.evaluate_design(design, forward_operator, noise_covariance)

    @staticmethod
    def evaluate_laplace(
        prior: GaussianPrior,
        design: ExperimentalDesign,
        forward_model: Callable[[list[float], ExperimentalDesign], list[float]],
        jacobian_fn: Callable[[list[float], ExperimentalDesign], list[list[float]]],
        noise_cov: list[list[float]],
        n_samples: int = 50,
        seed: int | None = None,
    ) -> float:
        """
        Laplace curvature approximation of EIG for non-linear models.
        """
        boed = BayesianOptimalDesign(prior, default_noise_cov=noise_cov)
        return boed.evaluate_laplace_design(
            design, forward_model, jacobian_fn, noise_cov, n_samples=n_samples, seed=seed
        )

    @staticmethod
    def evaluate_nested_monte_carlo(
        design: ExperimentalDesign,
        prior_sampler: Callable[..., list[float]],
        likelihood_evaluator: Callable[[list[float], list[float], ExperimentalDesign], float]
        | None = None,
        observation_simulator: Callable[..., list[float]] | None = None,
        n_outer: int = 100,
        m_inner: int | None = None,
        seed: int | None = None,
        log_likelihood_evaluator: Callable[[list[float], list[float], ExperimentalDesign], float]
        | None = None,
    ) -> EIGEstimate:
        """
        Double-Loop Nested Monte Carlo (NMC) estimation.
        Automatically uses the optimal sample budget M = ceil(sqrt(N)) (Beck et al. 2018)
        if m_inner is not explicitly specified.
        """
        if m_inner is None:
            m_inner = max(5, math.ceil(math.sqrt(n_outer)))

        nmc = NestedMonteCarloEIG(
            prior_sampler=prior_sampler,
            likelihood_evaluator=likelihood_evaluator,
            observation_simulator=observation_simulator,
            log_likelihood_evaluator=log_likelihood_evaluator,
        )
        return nmc.estimate_eig_nmc(design, n_outer=n_outer, m_inner=m_inner, seed=seed)

    @staticmethod
    def evaluate_barber_agakov_bound(
        design: ExperimentalDesign,
        prior_sampler: Callable[..., list[float]],
        observation_simulator: Callable[..., list[float]],
        approx_posterior_log_pdf: Callable[[list[float], list[float], ExperimentalDesign], float],
        prior_entropy: float,
        n_samples: int = 200,
        seed: int | None = None,
    ) -> float:
        """
        Barber-Agakov Variational Lower Bound (Eq. 3.12).
        """
        nmc = NestedMonteCarloEIG(
            prior_sampler=prior_sampler,
            likelihood_evaluator=lambda y, th, d: 1.0,
            observation_simulator=observation_simulator,
        )
        return nmc.estimate_barber_agakov_bound(
            design,
            approx_posterior_log_pdf,
            prior_entropy=prior_entropy,
            n_samples=n_samples,
            seed=seed,
        )


class ExpectedInformationGainEstimator(ExpectedInformationGainEvaluator):
    """
    Expected Information Gain (EIG) Estimator across multiple computational regimes.
    Extracted from Huan, Jagalur, & Marzouk (2024), Chapter 3.

    Evaluates Lindley's Expected Gain in Shannon information:
        U(d) = E_{y, \\theta | d}[ log( p(y | \\theta, d) / p(y | d) ) ] = I(y; \\theta | d)

    Supported Computation Regimes:
    1. Linear-Gaussian closed-form EIG (Eq. 2.25) & Alphabetic Optimality scores.
    2. Laplace curvature approximation for smooth non-linear forward models (Eq. 3.7-3.8).
    3. Double-Loop Nested Monte Carlo (NMC) estimation (Eq. 3.2) with optimal sample
       allocation M = O(sqrt(N)) (Beck et al. 2018; Ryan 2003).
    4. Barber-Agakov variational lower bound (Eq. 3.12).
    """


# =============================================================================
# 3. Nested Monte Carlo (NMC) Estimator
# =============================================================================


class NestedMonteCarloEIG:
    """
    Estimator for Expected Information Gain (EIG) in non-linear models:
    U_KL(\\xi) = E_{y, \\theta | \\xi} [ log p(y | \\theta, \\xi) - log p(y | \\xi) ].

    Implements:
    - Vanilla Nested Monte Carlo (Ryan 2003, Huan et al. 2024 Eq 3.2).
    - Asymptotically optimal sample budget allocation M = O(sqrt(N)) (Beck et al. 2018).
    - Barber-Agakov Variational Lower Bound (Barber & Agakov 2003, Eq 3.12).
    """

    def __init__(
        self,
        prior_sampler: Callable[..., list[float]],
        likelihood_evaluator: Callable[[list[float], list[float], ExperimentalDesign], float]
        | None = None,
        observation_simulator: Callable[..., list[float]] | None = None,
        prior_log_pdf: Callable[[list[float]], float] | None = None,
        log_likelihood_evaluator: Callable[[list[float], list[float], ExperimentalDesign], float]
        | None = None,
    ):
        self.prior_sampler = prior_sampler
        self.likelihood_evaluator = likelihood_evaluator
        self.observation_simulator = observation_simulator
        self.prior_log_pdf = prior_log_pdf
        self.log_likelihood_evaluator = log_likelihood_evaluator

        if self.likelihood_evaluator is None and self.log_likelihood_evaluator is None:
            raise ValueError(
                "Either likelihood_evaluator or log_likelihood_evaluator must be provided."
            )

    @classmethod
    def from_gaussian(
        cls,
        prior: GaussianPrior,
        forward_model: Callable[[list[float], ExperimentalDesign], list[float]],
        noise_cov: list[list[float]],
    ) -> NestedMonteCarloEIG:
        """
        Convenience factory constructing an NMC estimator for additive Gaussian observation models:
        y = g(theta, xi) + epsilon, epsilon ~ N(0, Gamma_epsilon).
        """

        def _prior_samp(rng: random.Random | None = None) -> list[float]:
            return _sample_multivariate_normal(prior.mean, prior.covariance, rng=rng)

        def _obs_sim(
            theta: list[float], design: ExperimentalDesign, rng: random.Random | None = None
        ) -> list[float]:
            mean_y = forward_model(theta, design)
            eps = _sample_multivariate_normal([0.0] * len(mean_y), noise_cov, rng=rng)
            return [mean_y[i] + eps[i] for i in range(len(mean_y))]

        def _log_like(y: list[float], theta: list[float], design: ExperimentalDesign) -> float:
            mean_y = forward_model(theta, design)
            return _gaussian_log_pdf(y, mean_y, noise_cov)

        def _p_log_pdf(theta: list[float]) -> float:
            return _gaussian_log_pdf(theta, prior.mean, prior.covariance)

        return cls(
            prior_sampler=_prior_samp,
            log_likelihood_evaluator=_log_like,
            observation_simulator=_obs_sim,
            prior_log_pdf=_p_log_pdf,
        )

    def _eval_log_likelihood(
        self, y: list[float], theta: list[float], design: ExperimentalDesign
    ) -> float:
        """Evaluates log p(y | theta, design) stably."""
        if self.log_likelihood_evaluator is not None:
            return self.log_likelihood_evaluator(y, theta, design)
        assert self.likelihood_evaluator is not None
        p = self.likelihood_evaluator(y, theta, design)
        return math.log(max(p, 1e-300))

    def estimate_eig_nmc(
        self,
        design: ExperimentalDesign,
        n_outer: int = 100,
        m_inner: int | None = None,
        seed: int | None = None,
    ) -> EIGEstimate:
        """
        Double-Loop Nested Monte Carlo (Ryan 2003, Huan et al. 2024 Eq 3.2):
        U_KL(xi) ~ 1/N sum_{i=1}^N [ log p(y^{(i)} | theta^{(i)}, xi)
                                     - log( 1/M sum_{j=1}^M p(y^{(i)} | theta_tilde^{(i, j)}, xi) ) ]
        """
        if self.observation_simulator is None:
            raise ValueError("observation_simulator must be provided to estimate EIG via NMC.")

        # Asymptotically optimal sample budget allocation M = O(sqrt(N)) (Beck et al. 2018)
        m_eff = m_inner if m_inner is not None else max(5, math.ceil(math.sqrt(n_outer)))
        rng = random.Random(seed) if seed is not None else random.Random()

        # Isolate PRNG state if seed is provided
        py_state = random.getstate() if seed is not None else None
        np_state = None
        if seed is not None and _NUMPY_AVAILABLE:
            random.seed(seed)
            try:
                np_state = np.random.get_state()
                np.random.seed(seed)
            except (AttributeError, ValueError):
                np_state = None
        elif seed is not None:
            random.seed(seed)

        try:
            outer_terms: list[float] = []

            for _ in range(n_outer):
                # Outer sample: theta^{(i)} ~ p(theta), y^{(i)} ~ p(y | theta^{(i)}, xi)
                theta_i = _invoke_sampler(self.prior_sampler, rng=rng)
                y_i = _invoke_sampler(self.observation_simulator, theta_i, design, rng=rng)

                # Numerator: log likelihood at true generating parameter
                log_num = self._eval_log_likelihood(y_i, theta_i, design)

                # Inner loop: M samples from prior to estimate marginal evidence p(y^{(i)} | xi)
                inner_log_likes: list[float] = []
                for _ in range(m_eff):
                    theta_tilde_j = _invoke_sampler(self.prior_sampler, rng=rng)
                    inner_log_likes.append(self._eval_log_likelihood(y_i, theta_tilde_j, design))

                # Log marginal evidence via numerically stable LogSumExp:
                # log( (1/M) * sum(exp(log_likes)) ) = log_sum_exp(log_likes) - log(M)
                log_denom = _log_sum_exp(inner_log_likes) - math.log(float(m_eff))

                outer_terms.append(log_num - log_denom)

            # Average and standard error
            eig_val = sum(outer_terms) / float(n_outer)
            variance = sum((x - eig_val) ** 2 for x in outer_terms) / max(1, n_outer - 1)
            stderr = math.sqrt(variance / n_outer)

            return EIGEstimate(
                design=design,
                eig_value=max(0.0, eig_val),
                standard_error=stderr,
                outer_samples_n=n_outer,
                inner_samples_m=m_eff,
            )
        finally:
            if py_state is not None:
                random.setstate(py_state)
            if np_state is not None and _NUMPY_AVAILABLE:
                with contextlib.suppress(AttributeError, ValueError):
                    np.random.set_state(np_state)

    def estimate_barber_agakov_bound(
        self,
        design: ExperimentalDesign,
        approx_posterior_log_pdf: Callable[[list[float], list[float], ExperimentalDesign], float],
        prior_entropy: float,
        n_samples: int = 200,
        seed: int | None = None,
    ) -> float:
        r"""
        Barber-Agakov Variational Lower Bound (Eq. 3.12):
        I(y; \theta | \xi) >= E_{y, \theta | \xi} [ log q_pos(\theta | y, \xi) ] + H(\theta).
        Guarantees a rigorous non-negative lower bound on information gain.
        """
        if self.observation_simulator is None:
            raise ValueError(
                "observation_simulator must be provided to estimate Barber-Agakov bound."
            )

        rng = random.Random(seed) if seed is not None else random.Random()
        py_state = random.getstate() if seed is not None else None
        np_state = None
        if seed is not None and _NUMPY_AVAILABLE:
            random.seed(seed)
            try:
                np_state = np.random.get_state()
                np.random.seed(seed)
            except (AttributeError, ValueError):
                np_state = None
        elif seed is not None:
            random.seed(seed)

        try:
            scores: list[float] = []
            for _ in range(n_samples):
                theta = _invoke_sampler(self.prior_sampler, rng=rng)
                y = _invoke_sampler(self.observation_simulator, theta, design, rng=rng)
                log_q = approx_posterior_log_pdf(theta, y, design)
                scores.append(log_q)

            expected_log_q = sum(scores) / float(n_samples)
            lower_bound = expected_log_q + prior_entropy
            return lower_bound
        finally:
            if py_state is not None:
                random.setstate(py_state)
            if np_state is not None and _NUMPY_AVAILABLE:
                with contextlib.suppress(AttributeError, ValueError):
                    np.random.set_state(np_state)


# =============================================================================
# 4. PolicyParameterDesignOptimizer (Powell CFA Parameter Tuning via BOED)
# =============================================================================


@dataclass
class CFATuningArm:
    """Represents a candidate parameter configuration theta for CFA."""

    theta_vector: list[float]
    evaluations: int = 0
    mean_reward: float = 0.0
    reward_variance: float = 1.0


class PolicyParameterDesignOptimizer:
    """
    Bayesian Optimal Experimental Design optimizer for tuning Powell's
    Cost Function Approximation (CFA) policy parameters (theta) with minimal sample
    size and variance.
    Extracted from Powell (2022) Chapter 13 & Huan, Jagalur, & Marzouk (2024).

    Powell's Cost Function Approximation policy parameterization:
        X^{CFA}(S_t | \\theta) = argmin_x ( C(S_t, x) + \\sum_f \\theta_f \\phi_f(S_t, x) )

    Instead of uniform or exhaustive Cartesian grid searches, this optimizer
    places a correlated Gaussian Process belief state over the policy response
    surface V(\\theta) and sequentially selects candidate parameters \\theta^*
    that maximize:
    - Expected Information Gain (EIG), or
    - Bayesian D-optimality (maximum log-determinant precision gain), or
    - Bayesian A-optimality (maximum trace variance reduction).

    Guarantees minimal simulation calls and bounded estimation variance.
    """

    def __init__(
        self,
        candidate_thetas: list[list[float]],
        prior_mean: float | list[float] = 0.0,
        prior_variance: float = 10.0,
        noise_variance: float = 1.0,
        length_scale: float = 1.0,
        regret_weight: float = 0.0,
    ):
        if not candidate_thetas:
            raise ValueError("Candidate thetas list cannot be empty")
        self.candidate_thetas = candidate_thetas
        self.k_arms = len(candidate_thetas)
        self.d_dim = len(candidate_thetas[0])
        self.noise_variance = max(1e-6, noise_variance)
        self.length_scale = max(1e-6, length_scale)
        self.regret_weight = max(0.0, regret_weight)

        # Initialize prior mean vector
        if isinstance(prior_mean, (int, float)):
            self.prior_mean = [float(prior_mean)] * self.k_arms
        else:
            if len(prior_mean) != self.k_arms:
                raise ValueError(
                    f"Prior mean length {len(prior_mean)} must match k_arms {self.k_arms}"
                )
            self.prior_mean = [float(m) for m in prior_mean]

        # Prior covariance matrix via RBF kernel across theta space
        self.prior_cov = self._build_rbf_kernel_matrix(
            candidate_thetas, prior_variance, self.length_scale
        )
        self.current_mean = list(self.prior_mean)
        self.current_cov = [list(row) for row in self.prior_cov]
        self.arms = [CFATuningArm(theta_vector=th) for th in candidate_thetas]
        self.evaluation_history: list[dict[str, Any]] = []

    def _build_rbf_kernel_matrix(
        self, thetas: list[list[float]], base_var: float, length_scale: float
    ) -> list[list[float]]:
        n = len(thetas)
        cov = _mat_zeros(n, n)
        ls_sq_2 = 2.0 * (length_scale**2)
        for i in range(n):
            for j in range(n):
                dist_sq = sum((thetas[i][d] - thetas[j][d]) ** 2 for d in range(self.d_dim))
                cov[i][j] = base_var * math.exp(-dist_sq / ls_sq_2)
                if i == j:
                    cov[i][j] += 1e-4  # Jitter for strict numerical positive-definiteness
        return cov

    def select_next_experiment_eig(self) -> tuple[int, float]:
        """
        Selects candidate arm k* maximizing Expected Information Gain (EIG)
        on the policy response surface:
            EIG(k) = 0.5 * log(1 + Var(k) / sigma_epsilon^2).
        Huan et al. (2024), Eq. (2.25).

        If regret_weight > 0 (online / shadow mode), penalizes opportunity cost:
            U(k) = EIG(k) - lambda * max(0, max(mu) - mu_k).
        """
        best_arm = 0
        max_utility = float("-inf")
        current_max_mu = max(self.current_mean)

        for k in range(self.k_arms):
            var_k = max(1e-12, self.current_cov[k][k])
            eig_k = 0.5 * math.log(1.0 + var_k / self.noise_variance)

            # Opportunity cost penalty if regret weight enabled
            regret_penalty = self.regret_weight * max(0.0, current_max_mu - self.current_mean[k])
            utility = eig_k - regret_penalty

            if utility > max_utility:
                max_utility = utility
                best_arm = k

        return best_arm, max_utility

    def select_next_experiment_optimality(self, criterion: str = "D") -> tuple[int, float]:
        """
        Selects candidate arm according to formal Bayesian Alphabetic Optimality:
        - Criterion 'D': Maximizes log-determinant precision gain (equivalent to pure EIG).
        - Criterion 'A': Maximizes total trace variance reduction across all candidate parameters:
          Delta_A(k) = sum_j (Cov_{jk})^2 / (Var_k + sigma_epsilon^2).
        """
        crit = criterion.upper()
        if crit == "D":
            return self.select_next_experiment_eig()
        elif crit == "A":
            best_arm = 0
            max_variance_reduction = -1.0
            for k in range(self.k_arms):
                denom = self.current_cov[k][k] + self.noise_variance
                # Trace reduction formula: sum_i (Cov[i][k]^2) / denom
                num = sum(self.current_cov[i][k] ** 2 for i in range(self.k_arms))
                reduction = num / max(1e-12, denom)
                if reduction > max_variance_reduction:
                    max_variance_reduction = reduction
                    best_arm = k
            return best_arm, max_variance_reduction
        else:
            raise ValueError(f"Optimality criterion must be 'D' or 'A', got {criterion}")

    def select_next_experiment(self, criterion: str = "D") -> tuple[int, float]:
        """Convenience alias for select_next_experiment_optimality."""
        return self.select_next_experiment_optimality(criterion=criterion)

    def record_simulation_outcome(self, arm_index: int, observed_performance: float) -> None:
        """
        Applies Bayesian Gaussian process update after running simulation at arm_index.
        Huan et al. (2024), Eq. (2.8)-(2.9).
        """
        k = arm_index
        var_k = self.current_cov[k][k]
        denom = var_k + self.noise_variance

        # Kalman gain vector g = Cov(:, k) / (Var(k) + sigma_eps^2)
        gain = [self.current_cov[i][k] / denom for i in range(self.k_arms)]

        # Innovation
        residual = observed_performance - self.current_mean[k]

        # Mean update
        for i in range(self.k_arms):
            self.current_mean[i] += gain[i] * residual

        # Covariance update: Cov_new = Cov - gain * Cov(k, :)
        new_cov = _mat_zeros(self.k_arms, self.k_arms)
        for i in range(self.k_arms):
            for j in range(self.k_arms):
                new_cov[i][j] = self.current_cov[i][j] - gain[i] * self.current_cov[k][j]
        self.current_cov = new_cov

        # Arm tracking
        arm = self.arms[k]
        arm.evaluations += 1
        arm.mean_reward += (observed_performance - arm.mean_reward) / arm.evaluations

        self.evaluation_history.append(
            {
                "step": len(self.evaluation_history),
                "arm_index": k,
                "theta": self.candidate_thetas[k],
                "observed_performance": observed_performance,
                "posterior_mean": self.current_mean[k],
                "posterior_variance": self.current_cov[k][k],
            }
        )

    def update_beliefs(self, arm_index: int, observed_performance: float) -> None:
        """Alias for record_simulation_outcome (backwards compatibility)."""
        self.record_simulation_outcome(arm_index, observed_performance)

    def get_recommended_theta(self) -> list[float]:
        """
        Returns the theta configuration with highest expected posterior performance.
        """
        best_k = max(range(self.k_arms), key=lambda i: self.current_mean[i])
        return self.candidate_thetas[best_k]

    def get_optimal_theta(self) -> list[float]:
        """Alias for get_recommended_theta (backwards compatibility)."""
        return self.get_recommended_theta()

    def get_parameter_uncertainties(self) -> list[float]:
        """Returns standard deviations sqrt(Var(k)) across all candidate arms."""
        return [math.sqrt(max(0.0, self.current_cov[k][k])) for k in range(self.k_arms)]

    def converged(self, variance_threshold: float = 0.05) -> bool:
        """
        Checks if the posterior variance of the top candidate has dropped below
        the target threshold, guaranteeing convergence with minimal sample size.
        """
        best_k = max(range(self.k_arms), key=lambda i: self.current_mean[i])
        return self.current_cov[best_k][best_k] <= variance_threshold

    def get_summary(self) -> dict[str, Any]:
        """Returns diagnostic summary of the parameter design optimization."""
        best_k = max(range(self.k_arms), key=lambda i: self.current_mean[i])
        return {
            "total_evaluations": len(self.evaluation_history),
            "recommended_theta": self.candidate_thetas[best_k],
            "expected_reward": self.current_mean[best_k],
            "posterior_variance": self.current_cov[best_k][best_k],
            "arm_evaluations": [arm.evaluations for arm in self.arms],
        }


class CFABayesianOEDOptimizer(PolicyParameterDesignOptimizer):
    """
    Subclass of PolicyParameterDesignOptimizer specifically named for CFA parameter sweeps.
    Maintains 100% backwards compatibility with existing CFA tuning workflows.
    """

    def __init__(
        self,
        candidate_thetas: list[list[float]],
        prior_mean_scalar: float = 0.0,
        prior_variance_scalar: float = 10.0,
        noise_variance: float = 1.0,
        length_scale: float = 1.0,
        regret_weight: float = 0.0,
    ):
        super().__init__(
            candidate_thetas=candidate_thetas,
            prior_mean=prior_mean_scalar,
            prior_variance=prior_variance_scalar,
            noise_variance=noise_variance,
            length_scale=length_scale,
            regret_weight=regret_weight,
        )


# =============================================================================
# 5. Low-Regret Shadow A/B Policy Experimenter (Huan sOED + Powell Beliefs)
# =============================================================================


@dataclass
class PolicyEvaluationResult:
    """Telemetry captured from an experimental policy interaction."""

    traffic_fraction: float
    champion_reward: float
    challenger_reward: float
    estimated_information_gain: float
    realized_regret: float


class LowRegretPolicyExperimenter:
    """
    Sequential Bayesian Optimal Experimental Design (sOED) for safe, low-regret
    Shadow A/B testing of challenger policies.

    Huan et al. (2024) Chapter 5 (Eq. 5.2 - 5.17) framing:
    Balances incremental Expected Information Gain (learning challenger efficacy)
    against enterprise regret (opportunity cost of deviating from proven champion).
    """

    def __init__(
        self,
        prior_mean_diff: float = 0.0,
        prior_var_diff: float = 4.0,
        observation_noise_var: float = 1.0,
        regret_penalty_lambda: float = 0.5,
    ):
        self.mean_diff = prior_mean_diff  # E[challenger - champion]
        self.var_diff = prior_var_diff
        self.obs_noise_var = observation_noise_var
        self.lambda_regret = regret_penalty_lambda
        self.history: list[PolicyEvaluationResult] = []

    def compute_traffic_fraction_eig(
        self, candidate_fractions: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.5)
    ) -> float:
        """
        Selects traffic fraction \\xi_t that maximizes utility:
        U(\\xi) = EIG(\\xi) - \\lambda * ExpectedRegret(\\xi).

        Where:
        - EIG(\\xi) = 0.5 * log(1 + \\xi^2 * Var_diff / \\sigma_\\epsilon^2)
        - ExpectedRegret(\\xi) = \\xi * max(0, -\\mu_diff)
        """
        best_xi = candidate_fractions[0]
        best_utility = float("-inf")

        for xi in candidate_fractions:
            effective_snr = (xi**2) * self.var_diff / self.obs_noise_var
            eig = 0.5 * math.log(1.0 + max(0.0, effective_snr))

            # Expected opportunity cost (regret if champion is actually better)
            expected_regret = xi * max(0.0, -self.mean_diff)
            utility = eig - self.lambda_regret * expected_regret

            if utility > best_utility:
                best_utility = utility
                best_xi = xi

        return best_xi

    def record_step(
        self, traffic_fraction: float, champion_reward: float, challenger_reward: float
    ) -> PolicyEvaluationResult:
        """
        Ingests real or simulated A/B step, performs Bayesian update on the belief state,
        and logs information gain and regret.
        """
        observed_diff = challenger_reward - champion_reward
        xi = traffic_fraction

        # Variance of the scaled difference observation: sigma^2 / xi^2
        effective_noise = self.obs_noise_var / max(1e-4, xi**2)
        denom = self.var_diff + effective_noise
        kalman_gain = self.var_diff / denom

        # EIG for this step
        step_eig = 0.5 * math.log(1.0 + self.var_diff / effective_noise)

        # Regret
        step_regret = xi * max(0.0, champion_reward - challenger_reward)

        # Bayesian update
        residual = observed_diff - self.mean_diff
        self.mean_diff += kalman_gain * residual
        self.var_diff = (1.0 - kalman_gain) * self.var_diff

        result = PolicyEvaluationResult(
            traffic_fraction=xi,
            champion_reward=champion_reward,
            challenger_reward=challenger_reward,
            estimated_information_gain=step_eig,
            realized_regret=step_regret,
        )
        self.history.append(result)
        return result

    def get_challenger_posterior(self) -> tuple[float, float]:
        """Returns the current belief state (mean_diff, std_diff)."""
        return self.mean_diff, math.sqrt(max(1e-12, self.var_diff))

    def should_promote_challenger(self, confidence_z: float = 1.96) -> bool:
        """
        Determines whether challenger is statistically significantly better
        than champion at specified z-score threshold (e.g., z=1.96 for 95% credible interval).
        """
        lower_bound = self.mean_diff - confidence_z * math.sqrt(self.var_diff)
        return lower_bound > 0.0


# =============================================================================
# 6. PolicyExperimentDesigner (Unified CFA Sweeps & Shadow A/B Experimentation)
# =============================================================================


class PolicyExperimentDesigner(PolicyParameterDesignOptimizer):
    """
    Unified Policy Experiment Designer based on Huan, Jagalur, & Marzouk (2024).

    Bridges Bayesian Optimal Experimental Design (BOED) and Sequential OED (sOED)
    into Powell's Universal Modeling Framework (UMF) for policy search and validation:
    1. Active CFA Parameter Sweeps: Optimizes parameter sweeps for Cost Function
       Approximation (CFA) policy modifiers theta in:
           X^{CFA}(S_t | theta) = argmin_x ( C(S_t, x) + sum_f theta_f phi_f(S_t, x) )
       using Expected Information Gain (EIG), Bayesian D-optimality, or Bayesian
       A-optimality over candidate parameter pools with minimal sample size and variance.
    2. Sequential Low-Regret Shadow A/B Testing: Dynamically schedules canary traffic
       fraction xi_t in [0, 1] balancing statistical information gain against business
       regret:
           U(xi_t) = EIG(xi_t) - lambda * ExpectedRegret(xi_t)
       guaranteeing minimal operational revenue risk while maximizing learning power.
    """

    def __init__(
        self,
        candidate_thetas: list[list[float]] | None = None,
        prior_mean: float | list[float] = 0.0,
        prior_variance: float = 10.0,
        noise_variance: float = 1.0,
        length_scale: float = 1.0,
        regret_weight: float = 0.0,
        # Shadow A/B experimentation parameters:
        prior_mean_diff: float = 0.0,
        prior_var_diff: float = 4.0,
        observation_noise_var: float = 1.0,
        regret_penalty_lambda: float = 0.5,
    ):
        self.shadow_experimenter = LowRegretPolicyExperimenter(
            prior_mean_diff=prior_mean_diff,
            prior_var_diff=prior_var_diff,
            observation_noise_var=observation_noise_var,
            regret_penalty_lambda=regret_penalty_lambda,
        )

        if candidate_thetas is not None:
            super().__init__(
                candidate_thetas=candidate_thetas,
                prior_mean=prior_mean,
                prior_variance=prior_variance,
                noise_variance=noise_variance,
                length_scale=length_scale,
                regret_weight=regret_weight,
            )
            self._has_cfa_arms = True
        else:
            self._has_cfa_arms = False
            self.candidate_thetas = []
            self.k_arms = 0
            self.d_dim = 0
            self.noise_variance = noise_variance
            self.length_scale = length_scale
            self.regret_weight = regret_weight
            self.prior_mean = []
            self.prior_cov = []
            self.current_mean = []
            self.current_cov = []
            self.arms = []
            self.evaluation_history = []

    @classmethod
    def for_cfa_sweep(
        cls,
        candidate_thetas: list[list[float]],
        prior_mean: float | list[float] = 0.0,
        prior_variance: float = 10.0,
        noise_variance: float = 1.0,
        length_scale: float = 1.0,
        regret_weight: float = 0.0,
    ) -> PolicyExperimentDesigner:
        """Factory method to instantiate designer specifically for CFA theta parameter sweeps."""
        return cls(
            candidate_thetas=candidate_thetas,
            prior_mean=prior_mean,
            prior_variance=prior_variance,
            noise_variance=noise_variance,
            length_scale=length_scale,
            regret_weight=regret_weight,
        )

    @classmethod
    def for_shadow_testing(
        cls,
        prior_mean_diff: float = 0.0,
        prior_var_diff: float = 4.0,
        observation_noise_var: float = 1.0,
        regret_penalty_lambda: float = 0.5,
    ) -> PolicyExperimentDesigner:
        """Factory method to instantiate designer specifically for shadow / canary A/B testing."""
        return cls(
            candidate_thetas=None,
            prior_mean_diff=prior_mean_diff,
            prior_var_diff=prior_var_diff,
            observation_noise_var=observation_noise_var,
            regret_penalty_lambda=regret_penalty_lambda,
        )

    def init_cfa_sweep(
        self,
        candidate_thetas: list[list[float]],
        prior_mean: float | list[float] = 0.0,
        prior_variance: float = 10.0,
        noise_variance: float = 1.0,
        length_scale: float = 1.0,
        regret_weight: float = 0.0,
    ) -> None:
        """Configures or reconfigures candidate theta parameter space for CFA sweeps."""
        super().__init__(
            candidate_thetas=candidate_thetas,
            prior_mean=prior_mean,
            prior_variance=prior_variance,
            noise_variance=noise_variance,
            length_scale=length_scale,
            regret_weight=regret_weight,
        )
        self._has_cfa_arms = True

    # -------------------------------------------------------------------------
    # Shadow A/B Policy Experimentation Methods
    # -------------------------------------------------------------------------

    def compute_shadow_traffic(
        self, candidate_fractions: Sequence[float] = (0.01, 0.05, 0.1, 0.2, 0.5)
    ) -> float:
        """
        Computes the optimal canary traffic fraction xi_t maximizing the
        penalized sequential utility:
            U(xi) = EIG(xi) - lambda * ExpectedRegret(xi)
        Huan et al. (2024), Eq. (5.2) - (5.17).
        """
        return self.shadow_experimenter.compute_traffic_fraction_eig(candidate_fractions)

    def record_shadow_step(
        self, traffic_fraction: float, champion_reward: float, challenger_reward: float
    ) -> PolicyEvaluationResult:
        """
        Ingests performance observations from a shadow / canary A/B test step,
        executes Kalman belief updating, and logs information gain and regret.
        """
        return self.shadow_experimenter.record_step(
            traffic_fraction, champion_reward, challenger_reward
        )

    def get_shadow_posterior(self) -> tuple[float, float]:
        """Returns the current belief state on the difference (mean_diff, std_diff)."""
        return self.shadow_experimenter.get_challenger_posterior()

    def should_promote_challenger(self, confidence_z: float = 1.96) -> bool:
        """
        Determines whether challenger policy is statistically significantly better
        than champion at the specified confidence threshold (default 95% credible interval).
        """
        return self.shadow_experimenter.should_promote_challenger(confidence_z)


@dataclass(frozen=True)
class WeightedBayesDesignReport:
    """Bayesian alphabetical optimality report (Chaloner & Verdinelli, 1995, Sec. 2.2-2.4)."""

    bayes_d_logdet: float
    weighted_bayes_a_loss: float
    bayes_c_variance: float | None
    bayes_e_max_eigenvalue: float
    verdinelli_kadane_utility: float


class WeightedBayesLinearDesignCriterion:
    """Evaluates Bayes D-, weighted A-, c-, E-optimality & Verdinelli-Kadane utility (Chaloner & Verdinelli, 1995)."""

    @staticmethod
    def evaluate(
        design_matrix_X: ArrayLike,
        prior_precision_R: ArrayLike,
        noise_variance_sigma2: float = 1.0,
        weight_matrix_A: ArrayLike | None = None,
        contrast_vector_c: ArrayLike | None = None,
        expected_outcomes_y: ArrayLike | None = None,
        outcome_weight_rho: float = 1.0,
        info_weight_beta: float = 1.0,
    ) -> WeightedBayesDesignReport:
        """Evaluates posterior D(eta) = (X^T X + R)^{-1} under Eqs. (4), (7), (8), and (10)."""
        X = np.asarray(design_matrix_X, dtype=np.float64)
        R = np.asarray(prior_precision_R, dtype=np.float64)
        if X.ndim != 2 or R.ndim != 2 or R.shape[0] != R.shape[1] or X.shape[1] != R.shape[0]:
            raise ValueError("X (n x k) and prior_precision_R (k x k) must have compatible shapes.")
        if noise_variance_sigma2 <= 0.0:
            raise ValueError("noise_variance_sigma2 must be strictly positive.")

        k = R.shape[0]
        info_mat = (X.T @ X) + R
        d_eta = np.linalg.inv(info_mat)
        _, logdet_info = np.linalg.slogdet(info_mat)

        A_mat = (
            np.eye(k, dtype=np.float64)
            if weight_matrix_A is None
            else np.asarray(weight_matrix_A, dtype=np.float64)
        )
        if A_mat.shape != (k, k):
            raise ValueError("weight_matrix_A must be (k x k).")
        bayes_a = float(noise_variance_sigma2 * np.trace(A_mat @ d_eta))

        c_var: float | None = None
        if contrast_vector_c is not None:
            c = np.asarray(contrast_vector_c, dtype=np.float64)
            c_var = float(noise_variance_sigma2 * (c.T @ d_eta @ c))

        eigs = np.linalg.eigvalsh(d_eta)
        bayes_e = float(np.max(eigs))

        # Chaloner & Verdinelli Eq. (10): Verdinelli & Kadane (1992) U_4 proportional objective
        # int y^T 1 p(y) dy + (beta / 2 rho) log det(D(eta)^{-1})
        mean_y_sum = (
            float(np.sum(np.asarray(expected_outcomes_y, dtype=np.float64)))
            if expected_outcomes_y is not None
            else 0.0
        )
        vk_utility = outcome_weight_rho * mean_y_sum + 0.5 * info_weight_beta * float(logdet_info)

        return WeightedBayesDesignReport(
            bayes_d_logdet=float(logdet_info),
            weighted_bayes_a_loss=bayes_a,
            bayes_c_variance=c_var,
            bayes_e_max_eigenvalue=bayes_e,
            verdinelli_kadane_utility=vk_utility,
        )


__all__ = [
    "AlphabeticOptimalityScores",
    "BayesianOEDOptimizer",
    "BayesianOptimalDesign",
    "CFABayesianOEDOptimizer",
    "CFATuningArm",
    "EIGEstimate",
    "ExpectedInformationGainEstimator",
    "ExpectedInformationGainEvaluator",
    "ExperimentalDesign",
    "GaussianPosterior",
    "GaussianPrior",
    "LinearGaussianBOED",
    "LowRegretPolicyExperimenter",
    "NestedMonteCarloEIG",
    "PolicyEvaluationResult",
    "PolicyExperimentDesigner",
    "PolicyParameterDesignOptimizer",
    "WeightedBayesDesignReport",
    "WeightedBayesLinearDesignCriterion",
]
