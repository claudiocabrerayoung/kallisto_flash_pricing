import abc
from typing import Any

from kallisto_flash_pricing._kernels.core.powell_core import (
    Policy,
    PostDecisionState,
    PreDecisionState,
    Problem,  # noqa: F401
    SystemModel,
    T_Decision,
)


# =============================================================================
# 1. Policy Function Approximations (PFA)
# =============================================================================
class PFAPolicy(Policy[T_Decision]):
    """
    Policy Function Approximation (PFA).
    An analytical function that directly maps a state to an action without solving
    an embedded optimization problem.
    Examples: Order-up-to inventory policies, Neural Network mappings, Linear rules.
    """

    @abc.abstractmethod
    def get_action(
        self,
        state: PreDecisionState[Any, Any, Any],
        feasible_actions: list[T_Decision] | None = None,
        t: int = 0,
    ) -> T_Decision:
        """Evaluate the analytical function f(S_t | \\theta)"""


# =============================================================================
# 2. Cost Function Approximations (CFA)
# =============================================================================
class CFAPolicy(Policy[T_Decision]):
    """
    Cost Function Approximation (CFA).
    Solves a deterministic optimization problem at time t, but modifies the objective
    or constraints with tunable parameters \\theta to account for uncertainty.
    Examples: Buffer stocks, schedule slack, parameterized penalties.
    """

    @abc.abstractmethod
    def modified_contribution(
        self, state: PreDecisionState[Any, Any, Any], action: T_Decision, t: int
    ) -> float:
        """C^\\pi(S_t, x_t | \\theta)"""

    def get_action(
        self,
        state: PreDecisionState[Any, Any, Any],
        feasible_actions: list[T_Decision] | None = None,
        t: int = 0,
    ) -> T_Decision:
        """x_t = argmax_{x \\in X_t} C^\\pi(S_t, x | \\theta)"""
        if not feasible_actions:
            raise ValueError("No feasible actions available.")

        # Default implementation: enumerate and maximize
        best_action = max(feasible_actions, key=lambda a: self.modified_contribution(state, a, t))
        return best_action


# =============================================================================
# 3. Value Function Approximations (VFA)
# =============================================================================
class VFAPolicy(Policy[T_Decision]):
    """
    Value Function Approximation (VFA).
    Relies on Bellman's equation, optimizing the current contribution plus the
    expected downstream value. It evaluates the Post-Decision State (S^x_t)
    to avoid computing the expectation inside the argmax.
    """

    def __init__(self, problem: Any, system_model: SystemModel) -> None:
        self.problem = problem
        self.system_model = system_model

    @abc.abstractmethod
    def approximate_value(self, post_state: PostDecisionState[Any, Any, Any], t: int) -> float:
        """\\bar{V}_{t}(S^x_t): The approximated downstream value of being in the post-decision state."""

    def get_action(
        self,
        state: PreDecisionState[Any, Any, Any],
        feasible_actions: list[T_Decision] | None = None,
        t: int = 0,
    ) -> T_Decision:
        """x_t = argmax_{x \\in X_t} [ C(S_t, x) + \\bar{V}_t(S^x_t) ]"""
        if not feasible_actions:
            raise ValueError("No feasible actions available.")

        best_action = feasible_actions[0]
        best_value = float("-inf")

        for a in feasible_actions:
            # Current reward
            current_reward = self.problem.contribution(state, a, t)
            # Transition to post-decision state
            post_state = self.system_model.decision_transition(state, a, t)  # type: ignore[attr-defined]
            # Future expected value (approximated)
            future_value = self.approximate_value(post_state, t)

            q_value = current_reward + future_value
            if q_value > best_value:
                best_value = q_value
                best_action = a

        return best_action


# =============================================================================
# 4. Direct Lookahead Approximations (DLA)
# =============================================================================
class DLAPolicy(Policy[T_Decision]):
    """
    Direct Lookahead Approximation (DLA).
    Optimizes by explicitly forecasting into the future (e.g., Model Predictive Control,
    Monte Carlo Tree Search, or Rollout algorithms).
    """

    def __init__(self, lookahead_horizon: int) -> None:
        self.lookahead_horizon = lookahead_horizon

    @abc.abstractmethod
    def solve_lookahead_model(
        self,
        state: PreDecisionState[Any, Any, Any],
        feasible_actions: list[T_Decision],
        t: int,
    ) -> T_Decision:
        """
        Formulates and solves the lookahead problem from t to t + lookahead_horizon.
        Returns the optimal immediate action x_t.
        """

    def get_action(
        self,
        state: PreDecisionState[Any, Any, Any],
        feasible_actions: list[T_Decision] | None = None,
        t: int = 0,
    ) -> T_Decision:
        """x_t = \\tilde{X}^\\pi(S_t)"""
        if not feasible_actions:
            raise ValueError("No feasible actions available.")
        return self.solve_lookahead_model(state, feasible_actions, t)
