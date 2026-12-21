"""
Powell's Universal Modeling Framework (UMF) for Sequential Decision Problems.
Extracted natively from "Reinforcement Learning and Stochastic Optimization" (2022).
Chapter 9: Modeling Dynamic Programs.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

from .bridging_framework import PolicyClass

# ---------------------------------------------------------------------------
# 1. State Variables (Powell 9.4)
# ---------------------------------------------------------------------------
# S_t = (R_t, I_t, B_t)
# R_t: Physical State (Resources)
# I_t: Information State (Perfectly known exogenous variables)
# B_t: Belief State (Probability distributions over unknown parameters)


class PhysicalState(Protocol):
    """R_t: A snapshot of physical resources."""


class InformationState(Protocol):
    """I_t: Deterministic information known perfectly."""


class BeliefState(Protocol):
    """B_t: Probability distributions describing unknown quantities."""


T_Phys = TypeVar("T_Phys", bound=PhysicalState)
T_Info = TypeVar("T_Info", bound=InformationState)
T_Belief = TypeVar("T_Belief", bound=BeliefState)


@dataclass(frozen=True, slots=True)
class PreDecisionState(Generic[T_Phys, T_Info, T_Belief]):
    """
    S_t: The state immediately before a decision is made.
    A function of history necessary and sufficient to compute the cost,
    the decision function (policy), and the transition function.
    """

    R_t: T_Phys
    I_t: T_Info
    B_t: T_Belief


@dataclass(frozen=True, slots=True)
class PostDecisionState(Generic[T_Phys, T_Info, T_Belief]):
    """
    S^x_t: The state immediately after a decision x_t is made, but BEFORE
    the new exogenous information W_{t+1} arrives. (Powell 9.4.5)
    """

    R_x_t: T_Phys
    I_x_t: T_Info
    B_x_t: T_Belief


# ---------------------------------------------------------------------------
# 2. Decision Variables (Powell 9.5)
# ---------------------------------------------------------------------------

T_Decision = TypeVar("T_Decision")
T_Decision_co = TypeVar("T_Decision_co", covariant=True)
T_Decision_contra = TypeVar("T_Decision_contra", contravariant=True)


class ActionSpace(Protocol[T_Decision_co]):
    """X_t: The feasible region of decisions given state S_t."""

    @abc.abstractmethod
    def get_feasible_actions(
        self, state: PreDecisionState[Any, Any, Any]
    ) -> Sequence[T_Decision_co]:
        pass


# ---------------------------------------------------------------------------
# 3. Exogenous Information (Powell 9.6)
# ---------------------------------------------------------------------------

T_ExogenousInfo = TypeVar("T_ExogenousInfo")
T_ExogenousInfo_co = TypeVar("T_ExogenousInfo_co", covariant=True)
T_ExogenousInfo_contra = TypeVar("T_ExogenousInfo_contra", contravariant=True)


class ExogenousProcess(Protocol[T_ExogenousInfo_co]):
    """W_{t+1}: New information arriving exogenously to the system."""

    @abc.abstractmethod
    def sample_W(self, post_state: PostDecisionState[Any, Any, Any]) -> T_ExogenousInfo_co:
        pass


# ---------------------------------------------------------------------------
# 4. Transition Function (Powell 9.7)
# ---------------------------------------------------------------------------


class TransitionModel(Protocol[T_Decision_contra, T_ExogenousInfo_contra]):
    """
    S_{t+1} = S^M(S_t, x_t, W_{t+1})
    Decomposed into Decision Transition and Information Transition.
    """

    @abc.abstractmethod
    def decision_transition(
        self, state: PreDecisionState[Any, Any, Any], decision: T_Decision_contra
    ) -> PostDecisionState[Any, Any, Any]:
        """S^x_t = S^{M,x}(S_t, x_t) -> Deterministic"""

    @abc.abstractmethod
    def information_transition(
        self, post_state: PostDecisionState[Any, Any, Any], exogenous_info: T_ExogenousInfo_contra
    ) -> PreDecisionState[Any, Any, Any]:
        """S_{t+1} = S^{M,W}(S^x_t, W_{t+1}) -> Stochastic"""

    @abc.abstractmethod
    def belief_transition(self, current_belief: Any, exogenous_info: T_ExogenousInfo_contra) -> Any:
        """S^{M,B}(B_t, W_{t+1}) -> B_{t+1}: Formal event-sourced belief state evolution."""


# ---------------------------------------------------------------------------
# 5. Objective Function & The 4 Classes of Policies (Powell 11)
# ---------------------------------------------------------------------------


class ObjectiveFunction(Protocol[T_Decision_contra]):
    """
    Computes the Contribution C(S_t, x_t) or Cost.
    """

    @abc.abstractmethod
    def evaluate(
        self, state: PreDecisionState[Any, Any, Any], decision: T_Decision_contra
    ) -> float:
        pass


class Policy(Protocol[T_Decision_co]):
    r"""
    x_t = X^\pi(S_t): A mapping from state to an action in the feasible region.
    """

    @abc.abstractmethod
    def get_action(self, state: PreDecisionState[Any, Any, Any]) -> T_Decision_co:
        pass

    @property
    @abc.abstractmethod
    def policy_class(self) -> PolicyClass:
        pass

    def __call__(self, state: PreDecisionState[Any, Any, Any]) -> T_Decision_co:
        """Fluent Python Object Emulation: allow policy(state)."""
        return self.get_action(state)


class RegisteredPolicy(Generic[T_Decision]):
    """
    Base class that utilizes Fluent Python's __init_subclass__ metaprogramming
    to automatically register any new policy built by the user into a global
    PolicyRegistry. This prevents hard-coded discovery in the Orchestrator.
    """

    _policy_registry: dict[str, type[RegisteredPolicy[Any]]] = {}  # noqa: RUF012

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        RegisteredPolicy._policy_registry[cls.__name__] = cls


# --- The 4 Meta-Classes of Policies ---


class PolicyFunctionApproximation(RegisteredPolicy[T_Decision], Policy[T_Decision]):
    """PFA: Directly maps S_t -> x_t (e.g. Neural Networks, rules)."""

    @property
    def policy_class(self) -> PolicyClass:
        return PolicyClass.PFA


class CostFunctionApproximation(RegisteredPolicy[T_Decision], Policy[T_Decision]):
    """CFA: Myopic policy modified by tunable parameters (theta)."""

    @property
    def policy_class(self) -> PolicyClass:
        return PolicyClass.CFA

    @abc.abstractmethod
    def optimize_myopic_with_modifiers(self, state: PreDecisionState[Any, Any, Any]) -> T_Decision:
        pass


class ValueFunctionApproximation(RegisteredPolicy[T_Decision], Policy[T_Decision]):
    r"""
    VFA: Based on Bellman's equation using the post-decision state.
    x_t = argmax_{x} [ C(S_t, x) + \gamma V(S^x_t) ]
    """

    @property
    def policy_class(self) -> PolicyClass:
        return PolicyClass.VFA

    @abc.abstractmethod
    def estimate_value(self, post_state: PostDecisionState[Any, Any, Any]) -> float:
        pass


class DirectLookahead(RegisteredPolicy[T_Decision], Policy[T_Decision]):
    """DLA: Optimizes a deterministic or stochastic model into the future (e.g. MPC, Tree Search)."""

    @property
    def policy_class(self) -> PolicyClass:
        return PolicyClass.DLA

    @abc.abstractmethod
    def solve_lookahead_model(self, state: PreDecisionState[Any, Any, Any]) -> T_Decision:
        pass


# ---------------------------------------------------------------------------
# 6. Descriptor Protocols for State Validation (Fluent Python Ch 23)
# ---------------------------------------------------------------------------


class ValidatedProbability:
    """
    A descriptor that guarantees a probability attribute is strictly bounded [0.0, 1.0].
    """

    def __set_name__(self, owner: type[Any], name: str) -> None:
        self.name = name

    def __get__(self, instance: Any, owner: type[Any] | None = None) -> Any:
        if instance is None:
            return self
        return instance.__dict__.get(self.name)

    def __set__(self, instance: Any, value: float) -> None:
        if not (0.0 <= float(value) <= 1.0):
            raise ValueError(f"Probability {self.name} must be between 0.0 and 1.0, got {value}")
        instance.__dict__[self.name] = float(value)


class PositiveResource:
    """
    A descriptor that guarantees a physical resource (e.g. inventory c_t) is strictly >= 0.
    """

    def __set_name__(self, owner: type[Any], name: str) -> None:
        self.name = name

    def __get__(self, instance: Any, owner: type[Any] | None = None) -> Any:
        if instance is None:
            return self
        return instance.__dict__.get(self.name)

    def __set__(self, instance: Any, value: float) -> None:
        if float(value) < 0.0:
            raise ValueError(f"Resource {self.name} cannot be negative, got {value}")
        instance.__dict__[self.name] = value


class SystemModel(Protocol):
    pass


class Problem(Generic[T_Decision]):
    model: SystemModel
