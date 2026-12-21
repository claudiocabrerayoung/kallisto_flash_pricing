from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass
class Event:
    """
    (Kleppmann Chapter 11 - Event Sourcing)
    Represents an immutable fact. Maps to Powell's Exogenous Information (W_t+1)
    or a Decision (x_t) that is appended to the streaming log.
    """

    event_id: str
    entity_key: str
    payload: dict[str, Any]
    timestamp: float


class ConsistentHashPartitioner:
    """
    (Kleppmann Chapter 6 - Partitioning by Hash of Key)
    Distributes Powell's State Variables (S_t) evenly across a distributed cluster,
    avoiding hot spots.
    """

    def __init__(self, num_partitions: int) -> None:
        self.num_partitions = num_partitions

    def get_partition(self, key: str) -> int:
        """
        Uses a hash function to evenly distribute keys across partitions.
        """
        # A simple MD5 hash for partitioning purposes (not cryptographic)
        hash_bytes = hashlib.md5(key.encode("utf-8")).digest()
        # Convert first 4 bytes to an integer
        hash_int = int.from_bytes(hash_bytes[:4], byteorder="big")
        return hash_int % self.num_partitions


class StreamTableJoiner:
    """
    (Kleppmann Chapter 11 - Stream-Table Join)
    Maps to Powell's Transition Function (S^M).
    Enriches incoming streaming events (W_t+1 or x_t) with the current materialized
    State (S_t) stored in a local partition, emitting the post-decision state (S^x_t)
    or next pre-decision state (S_{t+1}).
    """

    def __init__(self) -> None:
        # Local materialized view of the state table for this partition
        self.local_state_table: dict[str, Any] = {}

    def process_transition(self, event: Event) -> dict[str, Any]:
        """
        Joins the Event Stream with the State Table.
        """
        # Look up current state (S_t)
        current_state = self.local_state_table.get(event.entity_key, {})

        # Compute transition S_{t+1} = S^M(S_t, Event)
        # (This is a simplified dummy transition)
        new_state = {**current_state, **event.payload, "last_updated": event.timestamp}

        # Materialize new state
        self.local_state_table[event.entity_key] = new_state

        return new_state


class Vote(Enum):
    YES = "YES"
    NO = "NO"


class TransactionParticipant:
    def prepare(self, transaction_id: str) -> Vote:
        """Phase 1: Lock resources and vote."""
        raise NotImplementedError()

    def commit(self, transaction_id: str) -> None:
        """Phase 2: Apply the state transition permanently."""

    def abort(self, transaction_id: str) -> None:
        """Phase 2: Rollback and release locks."""


class TwoPhaseCommitCoordinator:
    """
    (Kleppmann Chapter 9 - Distributed Transactions / 2PC)
    Ensures that when an RL Agent's action (x_t) modifies multiple partitions
    of the State Space (S_t), the transition is absolutely atomic.
    """

    def execute_distributed_transaction(
        self, transaction_id: str, participants: list[TransactionParticipant]
    ) -> bool:
        """
        Executes the Two-Phase Commit protocol.
        """
        # Phase 1: Prepare
        for participant in participants:
            try:
                vote = participant.prepare(transaction_id)
                if vote == Vote.NO:
                    self._abort_all(transaction_id, participants)
                    return False
            except Exception:
                # Node failure or network timeout during prepare implies abort
                self._abort_all(transaction_id, participants)
                return False

        # Phase 2: Commit
        # All participants voted YES. The transaction is guaranteed to commit.
        for participant in participants:
            participant.commit(transaction_id)

        return True

    def _abort_all(self, transaction_id: str, participants: list[TransactionParticipant]) -> None:
        for participant in participants:
            # In a real system, the coordinator would retry until acknowledged
            with contextlib.suppress(Exception):
                participant.abort(transaction_id)


class ReplicaRole(Enum):
    LEADER = "LEADER"
    FOLLOWER = "FOLLOWER"


class StateReplicationManager:
    """
    (Kleppmann Chapter 5 - Single-Leader Replication & WAL)
    Manages the replication of the Value Function Approximation (VFA) and
    Event Sourced Exogenous Information (W_t+1) across the inference fleet.
    """

    def __init__(self, role: ReplicaRole) -> None:
        self.role = role
        # The append-only sequence of bytes / logical log
        self.write_ahead_log: list[Event] = []
        # The materialized VFA parameters
        self.vfa_state: dict[str, float] = {}

    def handle_vfa_update(self, update_event: Event) -> None:
        """
        Only the LEADER can accept writes to the Value Function Approximation.
        """
        if self.role == ReplicaRole.FOLLOWER:
            raise Exception("Followers cannot accept direct writes. Send to Leader.")

        # 1. Append to Write-Ahead Log (WAL)
        self.write_ahead_log.append(update_event)

        # 2. Materialize the update locally
        self._apply_logical_update(update_event)

        # 3. (In a real system) Broadcast WAL to Followers

    def consume_replication_stream(self, update_event: Event) -> None:
        """
        Followers continuously consume the WAL from the Leader to keep their
        inference VFA perfectly synchronized without split-brain divergence.
        """
        if self.role == ReplicaRole.LEADER:
            raise Exception("Leader does not consume replication streams from others.")

        self.write_ahead_log.append(update_event)
        self._apply_logical_update(update_event)

    def _apply_logical_update(self, event: Event) -> None:
        """
        Logical (Row-based) application of the VFA update.
        """
        for param_key, delta in event.payload.items():
            current_val = self.vfa_state.get(param_key, 0.0)
            self.vfa_state[param_key] = current_val + delta


@dataclass(frozen=True)
class TimestampLinkCertificate:
    """Haber & Stornetta (1991) Section 5.1 certificate C_n = (n, t_n, ID_n, y_n, L_n)."""

    sequence_number: int
    timestamp: float
    client_id: str
    payload_hash: str
    prev_timestamp: float
    prev_client_id: str
    prev_payload_hash: str
    prev_link_hash: str
    link_hash: str


class HaberStornettaHashChainLedger:
    """Tamper-evident sequential hash-linking time-stamping ledger (Haber & Stornetta, 1991)."""

    def __init__(self) -> None:
        self.certificates: list[TimestampLinkCertificate] = []

    @staticmethod
    def _sha256_hex(raw: str) -> str:
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def _compute_link_hash(
        cls,
        sequence_number: int,
        timestamp: float,
        client_id: str,
        payload_hash: str,
        prev_timestamp: float,
        prev_client_id: str,
        prev_payload_hash: str,
        prev_link_hash: str,
    ) -> str:
        """Bind both the current record (n, t_n, ID_n, y_n) and predecessor link L_{n-1}."""
        link_payload = json.dumps(
            [
                sequence_number,
                float(timestamp),
                client_id,
                payload_hash,
                float(prev_timestamp),
                prev_client_id,
                prev_payload_hash,
                prev_link_hash,
            ],
            separators=(",", ":"),
        )
        return cls._sha256_hex(link_payload)

    def append_record(
        self, client_id: str, document_payload: dict[str, Any], timestamp: float
    ) -> TimestampLinkCertificate:
        """Appends an immutable record linked cryptographically to its payload and the previous certificate."""
        doc_canonical = json.dumps(document_payload, sort_keys=True, separators=(",", ":"))
        y_n = self._sha256_hex(doc_canonical)
        seq = len(self.certificates) + 1
        ts_val = float(timestamp)
        if not self.certificates:
            prev_ts, prev_id, prev_y, prev_lh = 0.0, "GENESIS", "0" * 64, "0" * 64
        else:
            last = self.certificates[-1]
            prev_ts, prev_id, prev_y, prev_lh = (
                last.timestamp,
                last.client_id,
                last.payload_hash,
                last.link_hash,
            )
        link_hash = self._compute_link_hash(
            seq, ts_val, client_id, y_n, prev_ts, prev_id, prev_y, prev_lh
        )
        cert = TimestampLinkCertificate(
            sequence_number=seq,
            timestamp=ts_val,
            client_id=client_id,
            payload_hash=y_n,
            prev_timestamp=prev_ts,
            prev_client_id=prev_id,
            prev_payload_hash=prev_y,
            prev_link_hash=prev_lh,
            link_hash=link_hash,
        )
        self.certificates.append(cert)
        return cert

    def verify_chain(self) -> tuple[bool, int | None]:
        """Verifies tip-bound hash-link continuity across every certificate; returns (is_valid, first_bad_seq)."""
        prev_ts, prev_id, prev_y, prev_lh = 0.0, "GENESIS", "0" * 64, "0" * 64
        for expected_seq, cert in enumerate(self.certificates, start=1):
            expected_lh = self._compute_link_hash(
                expected_seq,
                cert.timestamp,
                cert.client_id,
                cert.payload_hash,
                prev_ts,
                prev_id,
                prev_y,
                prev_lh,
            )
            if (
                cert.sequence_number != expected_seq
                or cert.prev_timestamp != prev_ts
                or cert.prev_client_id != prev_id
                or cert.prev_payload_hash != prev_y
                or cert.prev_link_hash != prev_lh
                or cert.link_hash != expected_lh
                or cert.timestamp < prev_ts
            ):
                return False, expected_seq
            prev_ts, prev_id, prev_y, prev_lh = (
                cert.timestamp,
                cert.client_id,
                cert.payload_hash,
                cert.link_hash,
            )
        return True, None


@dataclass(frozen=True)
class FencedWriteResult:
    """Result of a fenced & idempotent storage write (Kleppmann & Riccomini, 2026, Ch. 8-9)."""

    accepted: bool
    deduplicated: bool
    reason: str
    highest_seen_token: int


@dataclass(frozen=True)
class OutboxRecord:
    """Transactional outbox message atomically written alongside business state mutation."""

    outbox_id: str
    aggregate_key: str
    payload: dict[str, Any]
    published: bool = False


class FencedTransactionalOutboxCoordinator:
    """Combines monotonic fencing tokens, idempotency deduplication, and atomic outbox relay."""

    def __init__(self) -> None:
        self.highest_token_by_key: dict[str, int] = {}
        self.processed_idempotency_keys: set[str] = set()
        self.state_store: dict[str, dict[str, Any]] = {}
        self.outbox: list[OutboxRecord] = []

    def fenced_idempotent_write(
        self,
        resource_key: str,
        fencing_token: int,
        idempotency_key: str,
        new_state: dict[str, Any],
        outbox_payload: dict[str, Any],
    ) -> FencedWriteResult:
        """Rejects stale zombie-leader fencing tokens and deduplicates retried idempotency keys."""
        if idempotency_key in self.processed_idempotency_keys:
            high = self.highest_token_by_key.get(resource_key, 0)
            return FencedWriteResult(
                accepted=True,
                deduplicated=True,
                reason="Idempotent retry deduplicated without re-applying state or duplicating outbox event.",
                highest_seen_token=high,
            )

        current_high = self.highest_token_by_key.get(resource_key, 0)
        if fencing_token < current_high:
            return FencedWriteResult(
                accepted=False,
                deduplicated=False,
                reason=f"Stale fencing token {fencing_token} < highest seen {current_high} (zombie rejected).",
                highest_seen_token=current_high,
            )

        self.highest_token_by_key[resource_key] = fencing_token
        self.processed_idempotency_keys.add(idempotency_key)
        self.state_store[resource_key] = dict(new_state)
        self.outbox.append(
            OutboxRecord(
                outbox_id=idempotency_key, aggregate_key=resource_key, payload=dict(outbox_payload)
            )
        )
        return FencedWriteResult(
            accepted=True,
            deduplicated=False,
            reason="Committed state and transactional outbox record.",
            highest_seen_token=fencing_token,
        )

    def drain_unpublished_outbox(self) -> list[OutboxRecord]:
        """Marks pending outbox entries published and returns newly drained records."""
        drained: list[OutboxRecord] = []
        updated: list[OutboxRecord] = []
        for rec in self.outbox:
            if not rec.published:
                pub = OutboxRecord(
                    outbox_id=rec.outbox_id,
                    aggregate_key=rec.aggregate_key,
                    payload=rec.payload,
                    published=True,
                )
                drained.append(pub)
                updated.append(pub)
            else:
                updated.append(rec)
        self.outbox = updated
        return drained


class SelectionVectorBatchOperator:
    """DuckDB-style vectorized selection-vector filter & column projection (Raasveldt & Mühleisen, 2019)."""

    STANDARD_VECTOR_SIZE: int = 1024

    @staticmethod
    def filter_lt_indices(column: ArrayLike, threshold: float) -> NDArray[np.int64]:
        """Produces a compact selection vector of matching indices without materializing filtered rows."""
        col = np.asarray(column, dtype=np.float64)
        return np.flatnonzero(col < threshold).astype(np.int64)

    @staticmethod
    def project_and_sum(column: ArrayLike, selection_vector: NDArray[np.int64]) -> float:
        """Evaluates columnar sum directly over a selection index vector."""
        col = np.asarray(column, dtype=np.float64)
        if len(selection_vector) == 0:
            return 0.0
        return float(np.sum(col[selection_vector]))

    @classmethod
    def batched_filtered_sum(
        cls, key_column: ArrayLike, val_column: ArrayLike, threshold: float
    ) -> float:
        """Processes chunks via selection vectors, avoiding full tuple materialization."""
        keys = np.asarray(key_column, dtype=np.float64)
        vals = np.asarray(val_column, dtype=np.float64)
        if keys.shape != vals.shape:
            raise ValueError("key_column and val_column must share identical shape.")
        total = 0.0
        for start in range(0, len(keys), cls.STANDARD_VECTOR_SIZE):
            end = start + cls.STANDARD_VECTOR_SIZE
            sel = cls.filter_lt_indices(keys[start:end], threshold)
            total += cls.project_and_sum(vals[start:end], sel)
        return total
