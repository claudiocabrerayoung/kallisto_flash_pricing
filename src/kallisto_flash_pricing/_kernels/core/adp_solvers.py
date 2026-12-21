"""
Approximate Dynamic Programming (ADP) Solvers.
Extracted from Powell (2022) - Chapter 17: Forward ADP II: Policy Optimization.

Implements Value Function Approximations (VFAs) using the Post-Decision State
and Linear Basis Functions to break the curse of dimensionality.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import numpy as np
import numpy.typing as npt

from kallisto_flash_pricing._kernels.core.powell_core import (
    ActionSpace,
    ObjectiveFunction,
    PostDecisionState,
    PreDecisionState,
    TransitionModel,
    ValueFunctionApproximation,
)

T_Decision = TypeVar("T_Decision")
T_ExogenousInfo = TypeVar("T_ExogenousInfo")


class BasisFunction(Generic[T_Decision]):
    r"""
    \phi_f(S^x_t): Extracts a feature from the Post-Decision State.
    """

    def __init__(
        self, name: str, extractor_fn: Callable[[PostDecisionState[Any, Any, Any]], float]
    ):
        self.name = name
        self.extract = extractor_fn


class LinearVFA(ValueFunctionApproximation[T_Decision]):
    """
    (Powell 17.4) A Value Function Approximation using a linear architecture
    evaluated around the Post-Decision State S^x_t.
    """

    def __init__(
        self,
        basis_functions: list[BasisFunction[T_Decision]],
        transition_model: TransitionModel[T_Decision, T_ExogenousInfo],
        objective: ObjectiveFunction[T_Decision],
        action_space: ActionSpace[T_Decision],
        discount_factor: float = 0.99,
    ):
        self.basis_functions = basis_functions
        self.transition_model = transition_model
        self.objective = objective
        self.action_space = action_space
        self.gamma = discount_factor

        # \theta: The weights for the basis functions
        self.theta: npt.NDArray[np.float64] = np.zeros(len(basis_functions))

    def estimate_value(self, post_state: PostDecisionState[Any, Any, Any]) -> float:
        r"""\bar{V}(S^x_t) = \sum_f \theta_f \phi_f(S^x_t)"""
        phi = np.array([f.extract(post_state) for f in self.basis_functions])
        return float(np.dot(self.theta, phi))

    def get_action(self, state: PreDecisionState[Any, Any, Any]) -> T_Decision:
        """
        Solves the deterministic argmax using the VFA.
        x_t = argmax_{x} [ C(S_t, x) + \\gamma \bar{V}(S^{M,x}(S_t, x)) ]
        """
        feasible_actions = self.action_space.get_feasible_actions(state)

        best_action = None
        best_value = float("-inf")

        for action in feasible_actions:
            # Immediate contribution
            contribution = self.objective.evaluate(state, action)

            # Deterministic post-decision state
            post_state = self.transition_model.decision_transition(state, action)

            # Estimated future value
            future_value = self.estimate_value(post_state)

            total_value = contribution + self.gamma * future_value
            if total_value > best_value:
                best_value = total_value
                best_action = action

        if best_action is None:
            raise ValueError("No feasible actions found.")

        return best_action


class PostDecisionAVI(Generic[T_Decision, T_ExogenousInfo]):
    """
    Approximate Value Iteration using the Post-Decision State.
    (Powell 17.2.3 and 17.4)
    """

    def __init__(self, vfa: LinearVFA[T_Decision], step_size_alpha: float = 0.1) -> None:
        self.vfa = vfa
        self.alpha = step_size_alpha

    def update_vfa(
        self,
        prev_post_state: PostDecisionState[Any, Any, Any],
        current_state: PreDecisionState[Any, Any, Any],
    ) -> None:
        """
        Updates the VFA weights \theta for the PREVIOUS post-decision state
        using the observation \\hat{v}^n_t calculated at the CURRENT state.

        \bar{V}^{n}_{t-1}(S^{x,n}_{t-1}) = (1 - \alpha) \bar{V}^{n-1}_{t-1} + \alpha \\hat{v}^n_t
        """
        # \hat{v}^n_t: The optimal value at the current state given current \theta
        best_action = self.vfa.get_action(current_state)
        contribution = self.vfa.objective.evaluate(current_state, best_action)
        current_post = self.vfa.transition_model.decision_transition(current_state, best_action)
        v_hat = contribution + self.vfa.gamma * self.vfa.estimate_value(current_post)

        # Calculate the error (TD error) for the PREVIOUS post-decision state
        v_bar_prev = self.vfa.estimate_value(prev_post_state)
        error = v_hat - v_bar_prev

        # Stochastic Gradient Descent update for linear models:
        # \theta = \theta + \alpha * error * \nabla_\theta \bar{V}
        # Since \bar{V} is linear, \nabla_\theta = \phi(S^{x,n}_{t-1})
        phi_prev = np.array([f.extract(prev_post_state) for f in self.vfa.basis_functions])
        self.vfa.theta += self.alpha * error * phi_prev


@dataclass(frozen=True)
class CaveSlopeSegment:
    """Single linear piece on [u_left, u_right) of a CAVE concave piecewise-linear approximation."""

    u_left: float
    u_right: float
    slope: float


@dataclass(frozen=True)
class CaveUpdateResult:
    """Result of one Godfrey & Powell (2001/2002) CAVE concavity-preserving smoothing update."""

    state_s: float
    smoothing_interval: tuple[float, float]
    segment_count: int
    is_concave: bool


class PiecewiseLinearCaveApproximator:
    """Concave Adaptive Value Estimation (CAVE) approximator (Godfrey & Powell, 2001, 2002).

    Maintains a non-increasing sequence of segment slopes nu_0 >= nu_1 >= ... >= nu_{K-1} over
    breakpoints u_0 < u_1 < ... < u_K and updates with sample subgradients (pi^-, pi^+) over
    minimal smoothing interval [s - eps^-, s + eps^+] expanded to preserve Theorem 1.1 concavity.
    """

    def __init__(
        self,
        domain_min: float = 0.0,
        domain_max: float = 100.0,
        initial_slope: float = 0.0,
        base_value: float = 0.0,
    ) -> None:
        if domain_max <= domain_min:
            raise ValueError("domain_max must strictly exceed domain_min.")
        self.breakpoints: list[float] = [float(domain_min), float(domain_max)]
        self.slopes: list[float] = [float(initial_slope)]
        self.base_value: float = float(base_value)

    @property
    def segments(self) -> tuple[CaveSlopeSegment, ...]:
        """Returns immutable view of current piecewise-linear slope segments."""
        return tuple(
            CaveSlopeSegment(self.breakpoints[k], self.breakpoints[k + 1], self.slopes[k])
            for k in range(len(self.slopes))
        )

    def is_concave(self, tol: float = 1e-10) -> bool:
        """Verifies monotonically non-increasing segment slopes (concavity criterion)."""
        return all(self.slopes[k] >= self.slopes[k + 1] - tol for k in range(len(self.slopes) - 1))

    def evaluate(self, s: float) -> float:
        """Evaluates piecewise-linear approximation V_hat(s) on [domain_min, domain_max]."""
        s_clamped = min(max(float(s), self.breakpoints[0]), self.breakpoints[-1])
        val = self.base_value
        for k, slope in enumerate(self.slopes):
            u0, u1 = self.breakpoints[k], self.breakpoints[k + 1]
            if s_clamped <= u0:
                break
            width = min(s_clamped, u1) - u0
            val += slope * width
        return val

    def _insert_breakpoint(self, point: float, tol: float = 1e-10) -> None:
        """Inserts a breakpoint inside (u_0, u_K) while leaving function values identical."""
        if point <= self.breakpoints[0] + tol or point >= self.breakpoints[-1] - tol:
            return
        for u in self.breakpoints:
            if abs(u - point) <= tol:
                return
        for k in range(len(self.slopes)):
            if self.breakpoints[k] < point < self.breakpoints[k + 1]:
                self.breakpoints.insert(k + 1, point)
                self.slopes.insert(k + 1, self.slopes[k])
                return

    def update(
        self,
        s: float,
        pi_minus: float,
        pi_plus: float,
        alpha: float = 0.2,
        epsilon_minus: float = 1.0,
        epsilon_plus: float = 1.0,
    ) -> CaveUpdateResult:
        """Executes Godfrey & Powell (2001) Theorem 1.1 concavity-preserving CAVE update."""
        if not 0.0 < alpha <= 1.0:
            raise ValueError("Smoothing step size alpha must lie in (0, 1].")
        if pi_minus < pi_plus - 1e-12:
            raise ValueError("Concave recourse requires left sample gradient pi_minus >= pi_plus.")
        if epsilon_minus < 0.0 or epsilon_plus < 0.0:
            raise ValueError("Smoothing radii epsilon_minus and epsilon_plus must be non-negative.")

        u_min, u_max = self.breakpoints[0], self.breakpoints[-1]
        s_c = min(max(float(s), u_min), u_max)
        left_pt = max(u_min, s_c - float(epsilon_minus))
        right_pt = min(u_max, s_c + float(epsilon_plus))

        self._insert_breakpoint(left_pt)
        self._insert_breakpoint(s_c)
        self._insert_breakpoint(right_pt)

        def _find_bp(val: float) -> int:
            return min(
                range(len(self.breakpoints)), key=lambda idx: abs(self.breakpoints[idx] - val)
            )

        q = _find_bp(s_c)
        m = _find_bp(left_pt)
        n = _find_bp(right_pt)
        if m == q and m > 0:
            m -= 1
        if n == q and n < len(self.breakpoints) - 1:
            n += 1

        # Stretch Q = [u_m, u_n] outward until updated slopes remain concave at both boundaries
        while (
            m > 0 and self.slopes[m - 1] < alpha * pi_minus + (1.0 - alpha) * self.slopes[m] - 1e-12
        ):
            m -= 1
        while (
            n < len(self.slopes)
            and n > 0
            and alpha * pi_plus + (1.0 - alpha) * self.slopes[n - 1] < self.slopes[n] - 1e-12
        ):
            n += 1

        for k in range(m, q):
            self.slopes[k] = alpha * pi_minus + (1.0 - alpha) * self.slopes[k]
        for k in range(q, n):
            self.slopes[k] = alpha * pi_plus + (1.0 - alpha) * self.slopes[k]

        # Collapse adjacent segments with numerically identical slopes
        merged_bps = [self.breakpoints[0]]
        merged_slopes = [self.slopes[0]]
        for k in range(1, len(self.slopes)):
            if abs(self.slopes[k] - merged_slopes[-1]) > 1e-12:
                merged_bps.append(self.breakpoints[k])
                merged_slopes.append(self.slopes[k])
        merged_bps.append(self.breakpoints[-1])
        self.breakpoints = merged_bps
        self.slopes = merged_slopes

        return CaveUpdateResult(
            state_s=s_c,
            smoothing_interval=(
                self.breakpoints[min(m, len(self.breakpoints) - 1)],
                self.breakpoints[min(n, len(self.breakpoints) - 1)],
            ),
            segment_count=len(self.slopes),
            is_concave=self.is_concave(),
        )

    @staticmethod
    def evaluate_separable(
        location_approximators: Sequence[PiecewiseLinearCaveApproximator],
        resource_counts: Sequence[float],
    ) -> float:
        """Godfrey & Powell (2002) Eq. (21) separable resource VFA sum_{i} V_hat_i(R_i)."""
        if len(location_approximators) != len(resource_counts):
            raise ValueError("location_approximators and resource_counts must align.")
        return sum(
            approx.evaluate(val)
            for approx, val in zip(location_approximators, resource_counts, strict=True)
        )
