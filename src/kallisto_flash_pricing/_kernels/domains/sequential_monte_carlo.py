"""
Sequential Monte Carlo (SMC) & Particle Filtering Engine.
Extracted natively from Nicolas Chopin & Omiros Papaspiliopoulos (2020):
"An Introduction to Sequential Monte Carlo". Springer.

This module implements:
1. EffectiveSampleSizeEstimator: Computes exact Effective Sample Size (ESS),
   normalized ESS, relative weight variance, and perplexity (Chapter 8, Section 8.6).
2. ResamplingEngine: Unbiased particle resampling schemes including Multinomial,
   Residual, Stratified, and O(N) Systematic Resampling (Algorithm 9.6, Chapter 9).
3. FeynmanKacStateSpaceModel: Abstract protocol defining non-linear state-space
   transition kernels, initial priors, and observation likelihoods.
4. BootstrapParticleFilter (Sequential Importance Resampling - SIR): Generic
   particle filter with adaptive ESS-triggered systematic resampling and exact
   recursive marginal log-likelihood tracking (Chapter 10, Section 10.2).
5. AuxiliaryParticleFilter (APF): Lookahead first-stage importance sampling
   for reduced weight variance under highly informative observations (Chapter 10, Section 10.3).
6. ParticleBeliefState: Integration with Warren Powell's Epistemic
   Belief State B_t for non-linear, non-Gaussian Bayesian state tracking in
   sequential decision problems.
"""

from __future__ import annotations

import enum
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import (
    Generic,
    TypeVar,
)

import numpy as np  # noqa: F401

_NUMPY_AVAILABLE = True


TState = TypeVar("TState")
TObs = TypeVar("TObs")


# =============================================================================
# Mathematical Numerical Helpers (Log-Sum-Exp & Numerically Stable Softmax)
# =============================================================================


def log_sum_exp(log_weights: Sequence[float]) -> float:
    """
    Numerically stable computation of log(sum(exp(log_weights))).
    Prevents floating point overflow and underflow.
    """
    if not log_weights:
        return -float("inf")
    max_lw = max(log_weights)
    if math.isinf(max_lw) and max_lw < 0:
        return -float("inf")
    s = sum(math.exp(lw - max_lw) for lw in log_weights)
    return max_lw + math.log(s)


def normalize_log_weights(log_weights: Sequence[float]) -> tuple[list[float], float]:
    """
    Converts unnormalized log weights to normalized linear weights W_n in [0, 1],
    returning both the normalized weights and the log-normalizing constant (log evidence).
    """
    n = len(log_weights)
    if n == 0:
        return [], -float("inf")
    log_z = log_sum_exp(log_weights)
    if math.isinf(log_z) and log_z < 0:
        # All particles have zero probability; assign uniform weights
        return [1.0 / n for _ in range(n)], -float("inf")

    weights = [math.exp(lw - log_z) for lw in log_weights]
    # Guard against slight numerical sum drift
    total = sum(weights)
    weights = [w / total for w in weights] if total > 0.0 else [1.0 / n for _ in range(n)]
    return weights, log_z


# =============================================================================
# Effective Sample Size (ESS) & Weight Diagnostics (Chopin Section 8.6)
# =============================================================================


class EffectiveSampleSizeEstimator:
    """
    Computes Effective Sample Size (ESS) and associated weight degeneracy metrics
    as formulated in Chopin & Papaspiliopoulos (2020), Section 8.6:
        ESS(W_{1:N}) = 1 / sum_{n=1}^N (W^n)^2
    """

    @staticmethod
    def compute_ess(normalized_weights: Sequence[float]) -> float:
        """
        Computes the standard Effective Sample Size (ESS):
            ESS = 1.0 / sum(W_n^2)
        Returns a value in [1.0, N].
        """
        n = len(normalized_weights)
        if n == 0:
            return 0.0
        sum_sq = sum(w * w for w in normalized_weights)
        if sum_sq <= 0.0:
            return float(n)
        return min(float(n), max(1.0, 1.0 / sum_sq))

    @staticmethod
    def compute_normalized_ess(normalized_weights: Sequence[float]) -> float:
        """
        Computes normalized ESS = ESS / N in [1/N, 1.0].
        A value below 0.5 typically triggers adaptive resampling.
        """
        n = len(normalized_weights)
        if n == 0:
            return 0.0
        return EffectiveSampleSizeEstimator.compute_ess(normalized_weights) / float(n)

    @staticmethod
    def compute_relative_variance(normalized_weights: Sequence[float]) -> float:
        """
        Computes the relative variance of the weights (Chopin Eq 8.16):
            var_rel(W) = 1/N * sum_{n=1}^N (N * W^n - 1)^2 = (N / ESS) - 1
        """
        n = len(normalized_weights)
        if n == 0:
            return 0.0
        ess = EffectiveSampleSizeEstimator.compute_ess(normalized_weights)
        if ess <= 0.0:
            return float("inf")
        return max(0.0, (float(n) / ess) - 1.0)

    @staticmethod
    def compute_perplexity(normalized_weights: Sequence[float]) -> float:
        """
        Computes weight perplexity = exp(Shannon Entropy(W)):
            Perplexity = exp(- sum_{n=1}^N W^n * log(W^n))
        """
        ent = 0.0
        for w in normalized_weights:
            if w > 1e-15:
                ent -= w * math.log(w)
        return math.exp(ent)


# =============================================================================
# Resampling Engine (Chopin Chapter 9)
# =============================================================================


class ResamplingScheme(enum.Enum):
    """
    Unbiased particle resampling schemes defined in Chopin & Papaspiliopoulos (2020), Chapter 9.
    All schemes guarantee E[N^n | W_{1:N}] = N * W^n (unbiasedness).
    """

    MULTINOMIAL = "multinomial"  # Classic O(N log N) or O(N) i.i.d. categorical sampling (Alg 9.2)
    RESIDUAL = "residual"  # Deterministic floor allocation + remainder sampling (Alg 9.3)
    STRATIFIED = "stratified"  # Stratified uniform sampling across N intervals (Alg 9.5)
    SYSTEMATIC = "systematic"  # Optimal single-uniform deterministic shift O(N) sampling (Alg 9.6)


class ResamplingEngine:
    """
    Implements exact unbiased particle resampling algorithms from Chopin & Papaspiliopoulos (2020).
    Given weights W_{1:N}, produces ancestor indices A_1, ..., A_N in {0, ..., N-1}.
    """

    @staticmethod
    def resample(
        weights: Sequence[float],
        scheme: ResamplingScheme = ResamplingScheme.SYSTEMATIC,
        rng: random.Random | None = None,
    ) -> list[int]:
        """
        Dispatches resampling to the requested scheme. Default is Systematic (Algorithm 9.6),
        which achieves minimal variance and optimal O(N) computational complexity.
        """
        if not weights:
            return []
        r = rng if rng is not None else random.Random()
        if scheme == ResamplingScheme.SYSTEMATIC:
            return ResamplingEngine.systematic(weights, r)
        elif scheme == ResamplingScheme.STRATIFIED:
            return ResamplingEngine.stratified(weights, r)
        elif scheme == ResamplingScheme.RESIDUAL:
            return ResamplingEngine.residual(weights, r)
        elif scheme == ResamplingScheme.MULTINOMIAL:
            return ResamplingEngine.multinomial(weights, r)
        else:
            raise ValueError(f"Unknown resampling scheme: {scheme}")

    @staticmethod
    def systematic(weights: Sequence[float], rng: random.Random) -> list[int]:
        """
        Systematic Resampling (Chopin Algorithm 9.6).
        Generates a single uniform U ~ Uniform(0, 1/N), and evaluates points:
            U_n = (U + n - 1) / N for n = 1, ..., N.
        Runs in strictly O(N) operations with minimum sampling variance.
        """
        n = len(weights)
        if n == 0:
            return []

        # Cumulative sum of weights
        total = sum(weights)
        if total <= 0.0:
            return list(range(n))
        norm_w = [w / total for w in weights]

        u0 = rng.uniform(0.0, 1.0 / n)
        ancestors: list[int] = [0] * n
        cumsum = norm_w[0]
        j = 0

        for i in range(n):
            target = u0 + float(i) / float(n)
            while target > cumsum and j < n - 1:
                j += 1
                cumsum += norm_w[j]
            ancestors[i] = j

        return ancestors

    @staticmethod
    def stratified(weights: Sequence[float], rng: random.Random) -> list[int]:
        """
        Stratified Resampling (Chopin Algorithm 9.5).
        Generates N independent uniforms U_n ~ Uniform((n-1)/N, n/N).
        Guarantees lower variance than multinomial resampling in O(N) operations.
        """
        n = len(weights)
        if n == 0:
            return []

        total = sum(weights)
        if total <= 0.0:
            return list(range(n))
        norm_w = [w / total for w in weights]

        ancestors: list[int] = [0] * n
        cumsum = norm_w[0]
        j = 0

        for i in range(n):
            u_i = rng.uniform(float(i) / float(n), float(i + 1) / float(n))
            while u_i > cumsum and j < n - 1:
                j += 1
                cumsum += norm_w[j]
            ancestors[i] = j

        return ancestors

    @staticmethod
    def residual(weights: Sequence[float], rng: random.Random) -> list[int]:
        """
        Residual Resampling (Chopin Algorithm 9.3).
        Allocates floor(N * W_n) deterministic copies, then samples remainder R particles
        using systematic resampling over residual probabilities.
        """
        n = len(weights)
        if n == 0:
            return []

        total = sum(weights)
        if total <= 0.0:
            return list(range(n))
        norm_w = [w / total for w in weights]

        deterministic_counts = [math.floor(n * w) for w in norm_w]
        ancestors: list[int] = []
        for idx, count in enumerate(deterministic_counts):
            for _ in range(count):
                ancestors.append(idx)

        r = n - len(ancestors)
        if r > 0:
            residuals = [n * w - math.floor(n * w) for w in norm_w]
            residual_ancestors = ResamplingEngine.systematic(residuals, rng)
            # Take exactly r samples
            for i in range(r):
                ancestors.append(residual_ancestors[i % len(residual_ancestors)])

        return ancestors[:n]

    @staticmethod
    def multinomial(weights: Sequence[float], rng: random.Random) -> list[int]:
        """
        Multinomial Resampling (Chopin Algorithm 9.2).
        Samples N independent categorical variables with replacement.
        Variance Var(N^n) = N * W^n * (1 - W^n).
        """
        n = len(weights)
        if n == 0:
            return []

        total = sum(weights)
        if total <= 0.0:
            return list(range(n))
        norm_w = [w / total for w in weights]

        # Compute cumulative distribution
        cumsum: list[float] = []
        c = 0.0
        for w in norm_w:
            c += w
            cumsum.append(c)
        cumsum[-1] = 1.0  # Force exact upper bound

        # Generate sorted uniforms for O(N) cumulative lookup
        u = sorted(rng.random() for _ in range(n))
        ancestors: list[int] = [0] * n
        j = 0
        for i in range(n):
            target = u[i]
            while target > cumsum[j] and j < n - 1:
                j += 1
            ancestors[i] = j

        return ancestors

    @staticmethod
    def offspring_counts(ancestor_indices: Sequence[int], n_particles: int) -> list[int]:
        """
        Computes the number of offspring N^n allocated to each ancestor particle.
        Guarantees sum_{n=1}^N N^n = N.
        """
        counts = [0] * n_particles
        for idx in ancestor_indices:
            if 0 <= idx < n_particles:
                counts[idx] += 1
        return counts


# =============================================================================
# Particle Dataclass & State Space Model Protocol (Chopin Chapter 10)
# =============================================================================


@dataclass
class Particle(Generic[TState]):
    """
    Encapsulates an individual particle in the Sequential Monte Carlo filter.
    """

    state: TState
    weight: float = 1.0
    log_weight: float = 0.0
    ancestor_index: int = 0


class FeynmanKacStateSpaceModel(ABC, Generic[TState, TObs]):
    """
    Abstract state-space model formulation (Chopin & Papaspiliopoulos Chapter 10):
        X_0 ~ M_0(dx_0)                  (Initial distribution)
        X_t ~ M_t(X_{t-1}, dx_t)          (Markov transition kernel)
        Y_t ~ g_t(y_t | x_t)              (Observation density)
    """

    @abstractmethod
    def sample_initial(self, n_particles: int, rng: random.Random) -> list[TState]:
        """Draws initial particle states from M_0."""

    @abstractmethod
    def transition(self, state: TState, step: int, rng: random.Random) -> TState:
        """Propagates state X_{t-1} forward to X_t via Markov kernel M_t."""

    @abstractmethod
    def log_observation_density(self, observation: TObs, state: TState, step: int) -> float:
        """Evaluates log g_t(y_t | x_t)."""

    def predictive_state(self, state: TState, step: int) -> TState | None:
        """
        Optional deterministic predictive summary mu_t(X_{t-1}) (e.g. conditional mean)
        used by the Auxiliary Particle Filter (APF) for first-stage importance weights.
        """
        return None

    def state_to_vector(self, state: TState) -> list[float]:
        """Converts state to a real-valued vector for posterior moments calculation."""
        if isinstance(state, (int, float)):
            return [float(state)]
        elif isinstance(state, (list, tuple)):
            return [float(x) for x in state]
        else:
            raise NotImplementedError("Define state_to_vector for custom complex states.")


# =============================================================================
# Filter Output Dataclass
# =============================================================================


@dataclass
class SMCFilteringResult(Generic[TState]):
    """
    Output diagnostics from an SMC filtering step.
    """

    particles: list[TState]
    weights: list[float]
    ess: float
    normalized_ess: float
    resampled: bool
    log_marginal_likelihood: float  # Cumulative log p(y_{0:t})
    step_log_marginal_likelihood: float  # Incremental log p(y_t | y_{0:t-1})
    posterior_mean: list[float] = field(default_factory=list)
    posterior_variance: list[float] = field(default_factory=list)


# =============================================================================
# Bootstrap Particle Filter (Sequential Importance Resampling - SIR)
# =============================================================================


class BootstrapParticleFilter(Generic[TState, TObs]):
    """
    Standard Bootstrap Particle Filter (SIR) with adaptive ESS-triggered resampling
    and recursive marginal likelihood tracking (Chopin Section 10.2).
    """

    def __init__(
        self,
        model: FeynmanKacStateSpaceModel[TState, TObs],
        n_particles: int = 500,
        ess_threshold_ratio: float = 0.5,
        resampling_scheme: ResamplingScheme = ResamplingScheme.SYSTEMATIC,
        seed: int | None = None,
    ) -> None:
        self.model = model
        self.n_particles = n_particles
        self.ess_threshold_ratio = ess_threshold_ratio
        self.resampling_scheme = resampling_scheme
        self.rng = random.Random(seed)

        self.particles: list[TState] = []
        self.weights: list[float] = []
        self.log_marginal_likelihood: float = 0.0
        self.step_count: int = 0
        self.initialized: bool = False

    def initialize(self, first_observation: TObs | None = None) -> SMCFilteringResult[TState]:
        """
        Initializes particle cloud from M_0. If an initial observation y_0 is provided,
        weights are updated by g_0(y_0 | X_0^n).
        """
        self.particles = self.model.sample_initial(self.n_particles, self.rng)
        self.step_count = 0
        self.log_marginal_likelihood = 0.0

        if first_observation is not None:
            log_weights = [
                self.model.log_observation_density(first_observation, p, 0) for p in self.particles
            ]
            self.weights, log_z = normalize_log_weights(log_weights)
            # For t=0, log p(y_0) is log(1/N * sum exp(lw)) = log_z - log(N)
            step_log_lik = log_z - math.log(self.n_particles)
            self.log_marginal_likelihood += step_log_lik
        else:
            self.weights = [1.0 / self.n_particles for _ in range(self.n_particles)]
            step_log_lik = 0.0

        self.initialized = True
        return self._build_result(resampled=False, step_log_lik=step_log_lik)

    def step(self, observation: TObs) -> SMCFilteringResult[TState]:
        """
        Executes a single recursive SMC filtering step t-1 -> t:
        1. Check ESS(W_{t-1}). If ESS < tau * N, perform systematic resampling and reset weights to 1/N.
        2. Propagate particles X_t^n ~ M_t(X_{t-1}^n, .).
        3. Compute incremental weights w_t^n = W_{t-1}^n * g_t(y_t | X_t^n).
        4. Normalize weights and accumulate log marginal likelihood.
        """
        if not self.initialized:
            return self.initialize(observation)

        self.step_count += 1
        t = self.step_count
        ess = EffectiveSampleSizeEstimator.compute_ess(self.weights)
        resampled = False

        # 1. Adaptive Resampling Check
        if ess < self.ess_threshold_ratio * self.n_particles:
            ancestors = ResamplingEngine.resample(self.weights, self.resampling_scheme, self.rng)
            self.particles = [self.particles[idx] for idx in ancestors]
            self.weights = [1.0 / self.n_particles for _ in range(self.n_particles)]
            resampled = True

        # 2. Mutation / Propagation
        new_particles: list[TState] = [
            self.model.transition(p, t, self.rng) for p in self.particles
        ]

        # 3. Weighting
        log_obs_densities = [
            self.model.log_observation_density(observation, p, t) for p in new_particles
        ]

        # Unnormalized log-weights: lw_t^n = log(W_{t-1}^n) + log g_t(y_t | X_t^n)
        unnorm_log_weights = [
            math.log(max(1e-300, w)) + lod
            for w, lod in zip(self.weights, log_obs_densities, strict=False)
        ]

        # Marginal likelihood increment log p(y_t | y_{0:t-1}) = log sum_n (W_{t-1}^n * g_t(y_t | X_t^n))
        step_log_lik = log_sum_exp(unnorm_log_weights)
        self.log_marginal_likelihood += step_log_lik

        # Normalize weights
        self.weights, _ = normalize_log_weights(unnorm_log_weights)
        self.particles = new_particles

        return self._build_result(resampled=resampled, step_log_lik=step_log_lik)

    def filter_sequence(
        self,
        observations: Sequence[TObs],
    ) -> list[SMCFilteringResult[TState]]:
        """
        Filters an entire sequence of observations sequentially, returning the
        history of filtering distributions and diagnostics.
        """
        results: list[SMCFilteringResult[TState]] = []
        if not observations:
            return results

        # Step 0
        first_res = self.initialize(observations[0])
        results.append(first_res)

        # Steps 1 to T
        for obs in observations[1:]:
            res = self.step(obs)
            results.append(res)

        return results

    def _build_result(self, resampled: bool, step_log_lik: float) -> SMCFilteringResult[TState]:
        ess = EffectiveSampleSizeEstimator.compute_ess(self.weights)
        norm_ess = ess / float(self.n_particles)

        # Calculate posterior moments
        mean_vec, var_vec = self._compute_moments()

        return SMCFilteringResult(
            particles=list(self.particles),
            weights=list(self.weights),
            ess=ess,
            normalized_ess=norm_ess,
            resampled=resampled,
            log_marginal_likelihood=self.log_marginal_likelihood,
            step_log_marginal_likelihood=step_log_lik,
            posterior_mean=mean_vec,
            posterior_variance=var_vec,
        )

    def _compute_moments(self) -> tuple[list[float], list[float]]:
        try:
            vecs = [self.model.state_to_vector(p) for p in self.particles]
            dim = len(vecs[0])
            mean = [0.0] * dim
            for v, w in zip(vecs, self.weights, strict=False):
                for d in range(dim):
                    mean[d] += w * v[d]

            variance = [0.0] * dim
            for v, w in zip(vecs, self.weights, strict=False):
                for d in range(dim):
                    diff = v[d] - mean[d]
                    variance[d] += w * diff * diff
            return mean, variance
        except Exception:
            return [], []


# =============================================================================
# Auxiliary Particle Filter (APF - Chopin Section 10.3)
# =============================================================================


class AuxiliaryParticleFilter(Generic[TState, TObs]):
    """
    Auxiliary Particle Filter (Pitt & Shephard 1999; Chopin Section 10.3).
    Pre-weights particles using a deterministic predictive summary mu_t(X_{t-1}^n),
    resampling ancestors before propagation to drastically reduce weight variance.
    """

    def __init__(
        self,
        model: FeynmanKacStateSpaceModel[TState, TObs],
        n_particles: int = 500,
        resampling_scheme: ResamplingScheme = ResamplingScheme.SYSTEMATIC,
        seed: int | None = None,
    ) -> None:
        self.model = model
        self.n_particles = n_particles
        self.resampling_scheme = resampling_scheme
        self.rng = random.Random(seed)

        self.particles: list[TState] = []
        self.weights: list[float] = []
        self.log_marginal_likelihood: float = 0.0
        self.step_count: int = 0
        self.initialized: bool = False

    def initialize(self, first_observation: TObs | None = None) -> SMCFilteringResult[TState]:
        self.particles = self.model.sample_initial(self.n_particles, self.rng)
        self.step_count = 0
        self.log_marginal_likelihood = 0.0

        if first_observation is not None:
            log_weights = [
                self.model.log_observation_density(first_observation, p, 0) for p in self.particles
            ]
            self.weights, log_z = normalize_log_weights(log_weights)
            step_log_lik = log_z - math.log(self.n_particles)
            self.log_marginal_likelihood += step_log_lik
        else:
            self.weights = [1.0 / self.n_particles for _ in range(self.n_particles)]
            step_log_lik = 0.0

        self.initialized = True
        return self._build_result(resampled=False, step_log_lik=step_log_lik)

    def step(self, observation: TObs) -> SMCFilteringResult[TState]:
        """
        Executes an APF filtering step:
        1. Compute first-stage auxiliary weights nu_t^n proportional to W_{t-1}^n * g_t(y_t | mu_t(X_{t-1}^n)).
        2. Resample ancestors A_t^1, ..., A_t^N using nu_t.
        3. Propagate X_t^n ~ M_t(X_{t-1}^{A_t^n}, .).
        4. Adjust second-stage weights:
           w_t^n proportional to g_t(y_t | X_t^n) / g_t(y_t | mu_t(X_{t-1}^{A_t^n})).
        """
        if not self.initialized:
            return self.initialize(observation)

        self.step_count += 1
        t = self.step_count

        # 1. First-Stage Auxiliary Weights
        first_stage_log_w: list[float] = []
        pred_log_liks: list[float] = []
        for p, w in zip(self.particles, self.weights, strict=False):
            pred_state = self.model.predictive_state(p, t)
            target_p = pred_state if pred_state is not None else p
            pred_ll = self.model.log_observation_density(observation, target_p, t)
            pred_log_liks.append(pred_ll)
            first_stage_log_w.append(math.log(max(1e-300, w)) + pred_ll)

        aux_weights, aux_log_z = normalize_log_weights(first_stage_log_w)

        # 2. Resample Ancestors using auxiliary weights
        ancestors = ResamplingEngine.resample(aux_weights, self.resampling_scheme, self.rng)

        # 3. Propagate particles
        new_particles: list[TState] = [
            self.model.transition(self.particles[idx], t, self.rng) for idx in ancestors
        ]

        # 4. Second-Stage Correction Weights
        second_stage_log_w: list[float] = []
        for _i, (new_p, anc_idx) in enumerate(zip(new_particles, ancestors, strict=False)):
            true_ll = self.model.log_observation_density(observation, new_p, t)
            pred_ll = pred_log_liks[anc_idx]
            # Second stage weight: true_ll - pred_ll
            second_stage_log_w.append(true_ll - pred_ll)

        self.weights, _ = normalize_log_weights(second_stage_log_w)
        self.particles = new_particles

        # APF Log-marginal likelihood increment approximation
        step_log_lik = aux_log_z + log_sum_exp(second_stage_log_w) - math.log(self.n_particles)
        self.log_marginal_likelihood += step_log_lik

        return self._build_result(resampled=True, step_log_lik=step_log_lik)

    def _build_result(self, resampled: bool, step_log_lik: float) -> SMCFilteringResult[TState]:
        ess = EffectiveSampleSizeEstimator.compute_ess(self.weights)
        norm_ess = ess / float(self.n_particles)
        mean_vec, var_vec = self._compute_moments()

        return SMCFilteringResult(
            particles=list(self.particles),
            weights=list(self.weights),
            ess=ess,
            normalized_ess=norm_ess,
            resampled=resampled,
            log_marginal_likelihood=self.log_marginal_likelihood,
            step_log_marginal_likelihood=step_log_lik,
            posterior_mean=mean_vec,
            posterior_variance=var_vec,
        )

    def _compute_moments(self) -> tuple[list[float], list[float]]:
        try:
            vecs = [self.model.state_to_vector(p) for p in self.particles]
            dim = len(vecs[0])
            mean = [0.0] * dim
            for v, w in zip(vecs, self.weights, strict=False):
                for d in range(dim):
                    mean[d] += w * v[d]

            variance = [0.0] * dim
            for v, w in zip(vecs, self.weights, strict=False):
                for d in range(dim):
                    diff = v[d] - mean[d]
                    variance[d] += w * diff * diff
            return mean, variance
        except Exception:
            return [], []


# =============================================================================
# Warren Powell Epistemic Belief State Integration: ParticleBeliefState
# =============================================================================


@dataclass
class ParticleBeliefState(Generic[TState, TObs]):
    """
    Epistemic Belief State B_t encapsulated as an empirical particle distribution.
    Represents Powell's belief variable:
        B_t = { (X_t^n, W_t^n) }_{n=1}^N
    Updates sequentially via Bayesian filter transition:
        B_{t+1} = B^M(B_t, x_t, W_{t+1})
    """

    filter_engine: BootstrapParticleFilter[TState, TObs]
    particles: list[TState]
    weights: list[float]
    ess: float
    log_marginal_likelihood: float
    step: int = 0

    @classmethod
    def create(
        cls,
        model: FeynmanKacStateSpaceModel[TState, TObs],
        n_particles: int = 500,
        initial_observation: TObs | None = None,
        seed: int | None = None,
    ) -> ParticleBeliefState[TState, TObs]:
        """Factory method to construct an initial ParticleBeliefState."""
        bpf = BootstrapParticleFilter(model=model, n_particles=n_particles, seed=seed)
        res = bpf.initialize(initial_observation)
        return cls(
            filter_engine=bpf,
            particles=res.particles,
            weights=res.weights,
            ess=res.ess,
            log_marginal_likelihood=res.log_marginal_likelihood,
            step=0,
        )

    def update(self, observation: TObs) -> ParticleBeliefState[TState, TObs]:
        """
        Executes Powell's Belief Transition:
            B_{t+1} = B^M(B_t, x_t, W_{t+1})
        where W_{t+1} contains the new observation.
        """
        res = self.filter_engine.step(observation)
        return ParticleBeliefState(
            filter_engine=self.filter_engine,
            particles=res.particles,
            weights=res.weights,
            ess=res.ess,
            log_marginal_likelihood=res.log_marginal_likelihood,
            step=self.step + 1,
        )

    def point_estimate(self) -> list[float]:
        """Computes the posterior expectation E[X_t | Y_{0:t}]."""
        vecs = [self.filter_engine.model.state_to_vector(p) for p in self.particles]
        dim = len(vecs[0])
        mean = [0.0] * dim
        for v, w in zip(vecs, self.weights, strict=False):
            for d in range(dim):
                mean[d] += w * v[d]
        return mean

    def posterior_variance(self) -> list[float]:
        """Computes the posterior diagonal variance Var(X_t | Y_{0:t})."""
        vecs = [self.filter_engine.model.state_to_vector(p) for p in self.particles]
        dim = len(vecs[0])
        mean = self.point_estimate()
        variance = [0.0] * dim
        for v, w in zip(vecs, self.weights, strict=False):
            for d in range(dim):
                diff = v[d] - mean[d]
                variance[d] += w * diff * diff
        return variance

    def quantile(self, q: float, dim_index: int = 0) -> float:
        """
        Computes the empirical quantile q in [0, 1] of the marginal belief along dimension dim_index.
        Useful for Value-at-Risk (VaR) or safety stock risk calculations.
        """
        if not (0.0 <= q <= 1.0):
            raise ValueError("Quantile q must be between 0.0 and 1.0")

        vals = [self.filter_engine.model.state_to_vector(p)[dim_index] for p in self.particles]
        # Sort values and align weights
        sorted_indices = sorted(range(len(vals)), key=lambda i: vals[i])
        sorted_vals = [vals[i] for i in sorted_indices]
        sorted_weights = [self.weights[i] for i in sorted_indices]

        cum = 0.0
        for val, w in zip(sorted_vals, sorted_weights, strict=False):
            cum += w
            if cum >= q:
                return val
        return sorted_vals[-1]

    def credible_interval(self, coverage: float = 0.95, dim_index: int = 0) -> tuple[float, float]:
        """
        Computes the equal-tailed credible interval [lower, upper] for given coverage.
        """
        alpha = (1.0 - coverage) / 2.0
        lower = self.quantile(alpha, dim_index)
        upper = self.quantile(1.0 - alpha, dim_index)
        return lower, upper


# =============================================================================
# Canonical Non-Linear Benchmark State-Space Models
# =============================================================================


class NonLinearGrowthStateSpaceModel(FeynmanKacStateSpaceModel[float, float]):
    """
    Standard benchmark non-linear benchmark model (Kitagawa 1996; Chopin Section 10.2):
        X_0 ~ N(0, 5)
        X_t = 0.5 * X_{t-1} + 25 * X_{t-1} / (1 + X_{t-1}^2) + 8 * cos(1.2 * t) + V_t,   V_t ~ N(0, sigma_v^2)
        Y_t = 0.05 * X_t^2 + W_t,                                                         W_t ~ N(0, sigma_w^2)
    This non-linear model exhibits severe bimodal filtering distributions where Kalman filters fail.
    """

    def __init__(self, sigma_v: float = math.sqrt(10.0), sigma_w: float = 1.0) -> None:
        self.sigma_v = sigma_v
        self.sigma_w = sigma_w

    def sample_initial(self, n_particles: int, rng: random.Random) -> list[float]:
        return [rng.gauss(0.0, math.sqrt(5.0)) for _ in range(n_particles)]

    def transition(self, state: float, step: int, rng: random.Random) -> float:
        drift = 0.5 * state + (25.0 * state) / (1.0 + state * state) + 8.0 * math.cos(1.2 * step)
        noise = rng.gauss(0.0, self.sigma_v)
        return drift + noise

    def log_observation_density(self, observation: float, state: float, step: int) -> float:
        mu = 0.05 * state * state
        diff = observation - mu
        log_scale = math.log(self.sigma_w * math.sqrt(2.0 * math.pi))
        return -0.5 * (diff / self.sigma_w) ** 2 - log_scale

    def predictive_state(self, state: float, step: int) -> float:
        return 0.5 * state + (25.0 * state) / (1.0 + state * state) + 8.0 * math.cos(1.2 * step)


class StochasticVolatilityStateSpaceModel(FeynmanKacStateSpaceModel[float, float]):
    """
    Canonical Financial Stochastic Volatility Model (Taylor 1982; Chopin Section 10.4):
        X_t = mu + phi * (X_{t-1} - mu) + sigma * V_t,   V_t ~ N(0, 1)
        Y_t = exp(X_t / 2) * W_t,                         W_t ~ N(0, 1)
    Latent state X_t represents log-variance, and Y_t is log-returns.
    """

    def __init__(self, mu: float = -1.0, phi: float = 0.95, sigma: float = 0.2) -> None:
        self.mu = mu
        self.phi = phi
        self.sigma = sigma
        self.stationary_std = sigma / math.sqrt(max(1e-6, 1.0 - phi * phi))

    def sample_initial(self, n_particles: int, rng: random.Random) -> list[float]:
        return [rng.gauss(self.mu, self.stationary_std) for _ in range(n_particles)]

    def transition(self, state: float, step: int, rng: random.Random) -> float:
        drift = self.mu + self.phi * (state - self.mu)
        noise = rng.gauss(0.0, self.sigma)
        return drift + noise

    def log_observation_density(self, observation: float, state: float, step: int) -> float:
        # Y_t | X_t ~ N(0, exp(X_t))
        var = math.exp(state)
        scale = math.sqrt(var)
        diff = observation
        log_scale = math.log(scale * math.sqrt(2.0 * math.pi))
        return -0.5 * (diff / scale) ** 2 - log_scale

    def predictive_state(self, state: float, step: int) -> float:
        return self.mu + self.phi * (state - self.mu)
