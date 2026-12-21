from dataclasses import dataclass
from enum import Enum, auto

# =============================================================================
# 1. Performance Metrics (Chapter 3)
# =============================================================================


class MetricCategory(Enum):
    FINANCIAL = auto()
    PRODUCTIVITY = auto()
    EFFECTIVENESS = auto()
    SERVICE_PERFORMANCE = auto()
    EXTERNAL_RATING = auto()
    BEHAVIOR = auto()
    ESTIMATION = auto()


class MetricEvaluationMode(Enum):
    AVERAGE_PERFORMANCE = auto()
    RISK_METRIC = auto()


class MetricObjectiveType(Enum):
    MAXIMIZE = auto()
    MINIMIZE = auto()
    TARGET = auto()
    UPPER_LIMIT = auto()
    LOWER_LIMIT = auto()


@dataclass
class MetricNode:
    """Represents a node in the Metric Pyramid."""

    name: str
    category: MetricCategory
    mode: MetricEvaluationMode
    objective_type: MetricObjectiveType
    weight: float = 1.0  # Top metric normalized to 1.0
    sub_metrics: list["MetricNode"] | None = None


# =============================================================================
# 2. The 12 Classes of Uncertainty (Chapter 5)
# =============================================================================


class UncertaintyClass(Enum):
    OBSERVATIONAL = "Errors in observing state S_t"
    EXOGENOUS = "New information W_{t+1} arriving after x_t"
    PROGNOSTIC = "Errors in forecasting future exogenous info"
    INFERENTIAL = "Errors in estimating belief parameters"
    EXPERIMENTAL = "Variability in observing experiment results"
    MODEL = "Uncertainty in structural form of S^M or C(S,x)"
    TRANSITIONAL = "Exogenous noise impacting system evolution"
    IMPLEMENTATION = "Divergence between prescribed and actual decision"
    COMMUNICATION = "Delays or losses in distributed messaging"
    ALGORITHMIC = "Instability or randomness in the solver"
    GOAL = "Shifts in the objective function or metric weights"
    ENVIRONMENTAL = "Macroscopic regime changes"


# =============================================================================
# 3. Policy Classes (Chapter 4)
# =============================================================================


class PolicyClass(Enum):
    PFA = "Policy Function Approximation"
    CFA = "Cost Function Approximation"
    VFA = "Value Function Approximation"
    DLA = "Direct Lookahead Approximation"
    HYBRID = "Hybrid Policy"
