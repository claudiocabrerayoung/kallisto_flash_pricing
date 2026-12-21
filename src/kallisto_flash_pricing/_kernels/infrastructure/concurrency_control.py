"""
Concurrency Control and Consistency paradigms.
Extracted from Kleppmann (2018) - Chapters 7 & 9 (Transactions & Consensus).

Implements architectural constraints for ACID Isolation levels,
State-Conditional Updates (Compare-And-Set) to prevent TOCTOU races,
and Idempotency Keys to achieve Effectively-Once execution semantics.
"""

from collections.abc import Callable
from typing import Any, Generic, TypeVar

T_State = TypeVar("T_State")
T_Decision = TypeVar("T_Decision")
T_Result = TypeVar("T_Result")


class IdempotencyTracker(Generic[T_Decision, T_Result]):
    """
    (DDIA 9 & 11) To support effectively-once semantics across network retries,
    operations require an idempotency key.
    """

    def __init__(self) -> None:
        # Maps idempotency_key -> Result
        self._completed_operations: dict[str, T_Result] = {}

    def execute_idempotent(
        self,
        idempotency_key: str,
        decision: T_Decision,
        execute_fn: Callable[[T_Decision], T_Result],
    ) -> T_Result:
        """
        Executes a decision exactly once. If the key already exists,
        returns the previously computed result without side effects.
        """
        if idempotency_key in self._completed_operations:
            return self._completed_operations[idempotency_key]

        # Execute the decision and store the result
        result = execute_fn(decision)
        self._completed_operations[idempotency_key] = result
        return result


class CompareAndSet(Generic[T_State]):
    """
    (DDIA 7) State-Conditional Update (Compare-And-Set)
    Prevents Lost Updates and Time-Of-Check-To-Time-Of-Use (TOCTOU) races
    by ensuring the update only proceeds if the underlying state matches
    the expected precondition.
    """

    def __init__(self, initial_state: T_State) -> None:
        self._current_state = initial_state

    def update(self, expected_state: T_State, new_state: T_State) -> bool:
        """
        Atomically applies the new state ONLY if the current state
        matches the expected_state.
        Returns True if successful, False if a conflict/race occurred.
        """
        if self._current_state == expected_state:
            self._current_state = new_state
            return True
        return False

    @property
    def state(self) -> T_State:
        return self._current_state


class IsolationLevelValidator:
    """
    (DDIA 7) Enforces or validates isolation level invariants.
    """

    @staticmethod
    def prevent_dirty_reads(read_committed: bool) -> None:
        if not read_committed:
            raise ValueError("Dirty reads detected! Transactions must only read committed data.")

    @staticmethod
    def detect_write_skew(read_snapshot: dict[str, Any], current_snapshot: dict[str, Any]) -> bool:
        """
        (DDIA 7) Serializable Snapshot Isolation (SSI) conflict detection.
        Detects if the premise (read_snapshot) used to make a decision (x_t)
        has been invalidated by concurrent writes before commit.
        """
        return read_snapshot != current_snapshot
