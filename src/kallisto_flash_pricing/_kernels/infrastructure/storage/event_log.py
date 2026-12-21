"""
Event Sourcing and Immutable Logs.
Extracted from Martin Kleppmann, "Designing Data-Intensive Applications" (2018).
Chapter 11: Stream Processing
"""

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(slots=True)
class ImmutableEvent:
    timestamp: float
    event_type: str
    payload: dict[str, Any]


class AppendOnlyLog(Protocol):
    """
    Guarantees that Exogenous Information (W_{t+1}) and Decisions (x_t)
    are stored as an immutable sequence of events (Event Sourcing),
    preventing state-overwrite anomalies in Sequential Decision Analytics.
    """

    def append(self, event: ImmutableEvent) -> None: ...

    def replay(self, start_time: float, end_time: float) -> list[ImmutableEvent]:
        """Reconstructs the State (S_t) by replaying the log."""
        ...
