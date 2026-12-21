import abc
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

T_State = TypeVar("T_State")
T_Metrics = TypeVar("T_Metrics")


@dataclass(frozen=True)
class BlastRadius:
    """
    Defines the exact scope and boundaries of a chaos experiment.
    Essential to prevent catastrophic, widespread failure in production.
    """

    target_services: set[str]
    traffic_percentage: float
    max_duration_seconds: int


class SteadyStateMonitor(abc.ABC, Generic[T_Metrics]):
    """
    Measures the baseline "normal" behavior of the system.
    Provides the control data against which the experiment is measured.
    """

    @abc.abstractmethod
    def get_current_metrics(self) -> T_Metrics:
        """Retrieves the real-time business and system metrics."""

    @abc.abstractmethod
    def evaluate_deviation(self, control: T_Metrics, variable: T_Metrics) -> bool:
        """Returns True if the variable metrics deviate significantly from the control steady state."""


class FaultInjector(abc.ABC):
    """
    Abstract interface for introducing real-world failure variables (network latency,
    process termination, dependency failure) into the system.
    """

    @abc.abstractmethod
    def inject(self, target: str) -> None:
        """Injects the fault into the target component."""

    @abc.abstractmethod
    def halt(self, target: str) -> None:
        """Immediately stops the fault injection (Kill Switch)."""


@dataclass
class ChaosExperiment(Generic[T_Metrics]):
    """
    The formal definition of a Chaos Engineering experiment.
    """

    hypothesis: str
    blast_radius: BlastRadius
    monitor: SteadyStateMonitor[T_Metrics]
    injector: FaultInjector


class ContinuousVerification(abc.ABC):
    """
    (ChAP Architecture)
    Automated, proactive experimentation platform that continuously runs in production.
    Instead of manual game days, this runs autonomously to verify system behavior.
    """

    @abc.abstractmethod
    def select_experiment(self) -> ChaosExperiment[Any]:
        """Prioritizes and selects the next experiment to run."""

    @abc.abstractmethod
    def run_experiment(self, experiment: ChaosExperiment[Any]) -> bool:
        """
        Executes the experiment:
        1. Routes traffic to control and variable instances.
        2. Applies the FaultInjector to the variable instance.
        3. Monitors the SteadyState.
        4. If deviation > threshold, triggers Kill Switch.
        Returns True if the hypothesis holds (resilient), False otherwise.
        """
