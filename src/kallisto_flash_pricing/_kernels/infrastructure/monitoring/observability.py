"""
Observability and Telemetry.
Extracted from Charity Majors, "Observability Engineering" (2022).
"""

import json
import time
import uuid
from typing import Any


class StructuredEvent:
    """
    Represents an arbitrarily wide structured event for a single unit of work (e.g., a request or state transition).
    Enforces high-cardinality and high-dimensionality tracing over unstructured text logging.
    """

    __slots__ = ("event_id", "fields", "timestamp_start", "trace_id")

    def __init__(self, trace_id: str | None = None) -> None:
        self.event_id: str = str(uuid.uuid4())
        self.trace_id: str = trace_id or str(uuid.uuid4())
        self.timestamp_start: float = time.time()
        self.fields: dict[str, Any] = {
            "event_id": self.event_id,
            "trace_id": self.trace_id,
        }

    def add_field(self, key: str, value: Any) -> None:
        """Adds a high-dimensionality or high-cardinality data point to the event."""
        self.fields[key] = value

    def add_fields(self, **kwargs: Any) -> None:
        """Adds multiple fields at once."""
        self.fields.update(kwargs)

    def emit(self) -> None:
        """
        Emits the structured event as a JSON-parsable payload, completely replacing multi-line unstructured logging.
        """
        self.fields["duration_ms"] = (time.time() - self.timestamp_start) * 1000
        # Serialize as single-line JSON for stdout log collectors.
        print(json.dumps(self.fields))
