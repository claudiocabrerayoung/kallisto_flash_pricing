"""
Google Site Reliability Engineering (SRE) Primitives.
Extracted from "Site Reliability Engineering" (2016) - Google.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

T_Event = TypeVar("T_Event")


@dataclass(slots=True)
class SLI(Generic[T_Event]):
    """
    Service Level Indicator.
    A quantitative measure of the level of service provided.
    Defined as: (Good Events / Total Valid Events).
    """

    name: str
    is_valid_event: Callable[[T_Event], bool]
    is_good_event: Callable[[T_Event], bool]

    def evaluate(self, events: list[T_Event]) -> float:
        """Calculates the SLI over a window of events."""
        valid_events = [e for e in events if self.is_valid_event(e)]
        if not valid_events:
            return 1.0  # Perfect reliability if no valid events occurred

        good_events = sum(1 for e in valid_events if self.is_good_event(e))
        return good_events / len(valid_events)


@dataclass(slots=True)
class SLO(Generic[T_Event]):
    """
    Service Level Objective.
    A target value or range of values for a service level that is measured by an SLI.
    """

    indicator: SLI[T_Event]
    target_ratio: float  # e.g., 0.999 for 99.9%
    window_seconds: int  # e.g., 2592000 for 30 days


@dataclass(slots=True)
class ErrorBudget(Generic[T_Event]):
    """
    Error Budget.
    The mathematical difference between 100% reliability and the SLO target.
    Dictates engineering velocity: if depleted <= 0, feature launches must freeze.
    """

    objective: SLO[T_Event]

    def current_budget_ratio(self, events: list[T_Event]) -> float:
        """
        Returns the remaining error budget ratio.
        If less than 0, the budget is depleted.
        """
        actual_ratio = self.objective.indicator.evaluate(events)
        # Error budget is (1.0 - target).
        # Burned budget is (1.0 - actual).
        # Remaining budget = (1.0 - target) - (1.0 - actual) = actual - target
        return actual_ratio - self.objective.target_ratio

    def is_depleted(self, events: list[T_Event]) -> bool:
        """
        If True, feature velocity must mathematically halt to focus on reliability.
        """
        return self.current_budget_ratio(events) < 0.0


class AlertSeverity(Enum):
    PAGE = "page"
    TICKET = "ticket"
    LOG = "log"


@dataclass(slots=True)
class AlertingThreshold:
    """
    Defines a multiple-window threshold for Burn Rate Alerting.
    """

    burn_rate_threshold: float
    long_window_seconds: int
    short_window_seconds: int
    severity: AlertSeverity


@dataclass(slots=True)
class BurnRateAnalyzer(Generic[T_Event]):
    """
    Burn Rate Alerting.
    Implements the mathematical multi-window alerting strategy from the SRE Workbook.
    """

    objective: SLO[T_Event]

    def calculate_burn_rate(self, events: list[T_Event], window_seconds: int) -> float:
        """
        Calculates the burn rate over the given time window.
        Burn Rate = (Current Error Rate) / (Allowed Error Rate)
        """
        # In a real system, we'd filter events by timestamp >= now - window_seconds.
        # For structural modeling, we assume `events` is already windowed correctly.
        actual_ratio = self.objective.indicator.evaluate(events)
        current_error_rate = 1.0 - actual_ratio
        allowed_error_rate = 1.0 - self.objective.target_ratio

        if allowed_error_rate == 0:
            return 0.0

        return current_error_rate / allowed_error_rate

    def evaluate_threshold(
        self,
        long_window_events: list[T_Event],
        short_window_events: list[T_Event],
        threshold: AlertingThreshold,
    ) -> bool:
        """
        Evaluates a dual-window threshold to prevent alert fatigue.
        Both the long window and the short window must exceed the burn rate threshold.
        """
        long_burn_rate = self.calculate_burn_rate(long_window_events, threshold.long_window_seconds)
        short_burn_rate = self.calculate_burn_rate(
            short_window_events, threshold.short_window_seconds
        )

        return (
            long_burn_rate > threshold.burn_rate_threshold
            and short_burn_rate > threshold.burn_rate_threshold
        )
