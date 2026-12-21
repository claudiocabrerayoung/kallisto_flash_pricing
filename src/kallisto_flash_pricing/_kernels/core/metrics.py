"""
Powell's Universal Performance Metrics Framework.
Extracted from "Bridging Decision Problems. Volume I" (2026), Chapter 3.
"""

from collections.abc import Callable
from enum import Enum
from typing import Any, Protocol


class MetricCategory(Enum):
    FINANCIAL = "financial"
    PRODUCTIVITY = "productivity"
    EFFECTIVENESS = "effectiveness"
    SERVICE = "service"
    EXTERNAL_RATING = "external_rating"
    BEHAVIOR = "behavior"
    ESTIMATION = "estimation"


class ObjectiveType(Enum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"
    TARGET = "target"
    LIMIT = "limit"


class PerformanceMetric(Protocol):
    name: str
    category: MetricCategory
    objective_type: ObjectiveType
    weight: float

    def evaluate(self, state: Any, action: Any, exogenous: Any) -> float:
        """Evaluates the metric given the S_t, x_t, and W_{t+1}."""
        ...


class MetricPyramid:
    """
    Hierarchical structure of metrics governing a sequential decision problem.
    The top metric is given a weight of 1.0, and lower metrics are scaled.
    """

    def __init__(self, top_metric: PerformanceMetric):
        self.top_metric = top_metric
        self.top_metric.weight = 1.0
        self.operational_metrics: list[PerformanceMetric] = []

    def add_metric(self, metric: PerformanceMetric, normalized_weight: float) -> None:
        metric.weight = normalized_weight
        self.operational_metrics.append(metric)

    def compute_utility(self, state: Any, action: Any, exogenous: Any) -> float:
        """Computes the weighted scalar utility function."""
        base = self.top_metric.evaluate(state, action, exogenous) * self.top_metric.weight
        for m in self.operational_metrics:
            base += m.evaluate(state, action, exogenous) * m.weight
        return base


class RiskFormulation:
    """
    Captures low-probability, high-impact events not represented by the base average.
    """

    def __init__(self, risk_event_condition: Callable[..., bool], risk_penalty: float):
        self.risk_event_condition = risk_event_condition
        self.risk_penalty = risk_penalty

    def apply_risk(self, state: Any, action: Any, exogenous: Any, base_utility: float) -> float:
        if self.risk_event_condition(state, action, exogenous):
            return base_utility - self.risk_penalty
        return base_utility
