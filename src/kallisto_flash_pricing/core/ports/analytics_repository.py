"""Hexagonal boundary port for high-performance OLAP analytics storage.

Strictly isolated from external database drivers (e.g. DuckDB, SQLite).
All methods accept pure domain entities or immutable value objects.
Governing standards:
- Invariant 12/20: Cryptographic SHA-256 Event-Sourced Scenario Audit Trail
- Invariant 13: Strict Hexagonal Cloud-Agnostic Core Isolation
- Martin Kleppmann (2017) & Alex Petrov (2019) Append-Only Event Sourcing
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from kallisto_flash_pricing.core.domain.allotment_domain import AllotmentRebalancePlan
from kallisto_flash_pricing.core.domain.order import FlashSaleOrder
from kallisto_flash_pricing.core.domain.pricing_domain import MarkdownLadderCommitment

GENESIS_LEDGER_HASH: str = "0" * 64


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is reused with a differing request SHA-256 digest (409)."""


@dataclasses.dataclass(frozen=True, slots=True)
class TableStatistics:
    """Metadata representing OLAP table storage statistics."""

    table_name: str
    row_count: int
    column_count: int
    column_names: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class DatabaseIntegrityReport:
    """Integrity audit result for ingested analytical datasets."""

    is_valid: bool
    total_tables: int
    total_rows: int
    table_counts: dict[str, int]
    null_counts: dict[str, dict[str, int]]
    errors: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class LedgerChainEntry:
    """Immutable SHA-256 hash-chained scenario audit ledger record (Invariant 12/20).

    Computes monotonic cryptographic digest:
        h_k = SHA256(h_{k-1} || sequence_id || event_type || campaign_id || actor || payload_json)
    """

    sequence_id: int
    timestamp_utc: str
    event_type: str
    campaign_id: str
    actor: str
    payload_json: str
    previous_hash: str
    event_hash: str

    @staticmethod
    def compute_digest(
        *,
        previous_hash: str,
        sequence_id: int,
        event_type: str,
        campaign_id: str,
        actor: str,
        payload_json: str,
    ) -> str:
        """Compute deterministic SHA-256 cryptographic chain hash."""
        canonical_blob = (
            f"{previous_hash}|{sequence_id}|{event_type}|{campaign_id}|{actor}|{payload_json}"
        )
        return hashlib.sha256(canonical_blob.encode("utf-8")).hexdigest()

    @classmethod
    def create(
        cls,
        *,
        sequence_id: int,
        event_type: str,
        campaign_id: str,
        actor: str,
        payload: Mapping[str, Any],
        previous_hash: str,
        timestamp_utc: str | None = None,
    ) -> LedgerChainEntry:
        """Factory creating and cryptographically signing a new ledger chain entry."""
        if timestamp_utc is None:
            timestamp_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
        payload_json = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"))
        digest = cls.compute_digest(
            previous_hash=previous_hash,
            sequence_id=sequence_id,
            event_type=event_type,
            campaign_id=campaign_id,
            actor=actor,
            payload_json=payload_json,
        )
        return cls(
            sequence_id=sequence_id,
            timestamp_utc=timestamp_utc,
            event_type=event_type,
            campaign_id=campaign_id,
            actor=actor,
            payload_json=payload_json,
            previous_hash=previous_hash,
            event_hash=digest,
        )


@runtime_checkable
class KallistoAnalyticsRepositoryPort(Protocol):
    """Port defining OLAP persistence and query contracts for Project Kallisto."""

    def initialize_schema(self) -> None:
        """Create all analytical tables and indexes if they do not exist."""
        ...

    def persist_orders(self, orders: Sequence[FlashSaleOrder]) -> int:
        """Batch-insert validated flash orders into OLAP storage."""
        ...

    def persist_markdown_commitments(self, commitments: Sequence[MarkdownLadderCommitment]) -> int:
        """Batch-insert hourly markdown commitments."""
        ...

    def persist_rebalance_plans(self, plans: Sequence[AllotmentRebalancePlan]) -> int:
        """Batch-insert macro allotment rebalance plans."""
        ...

    def append_ledger_entry(
        self,
        event_type: str,
        campaign_id: str,
        actor: str,
        payload: Mapping[str, Any],
    ) -> LedgerChainEntry:
        """Append an event to the cryptographic SHA-256 event-sourcing ledger."""
        ...

    def get_latest_ledger_hash(self) -> str:
        """Retrieve the tip hash of the cryptographic event ledger."""
        ...

    def verify_ledger_chain(self) -> tuple[bool, int, str]:
        """Verify the complete SHA-256 hash chain from genesis to tip."""
        ...

    def get_table_statistics(self, table_name: str) -> TableStatistics:
        """Retrieve storage row counts and schema metadata for an analytical table."""
        ...

    def audit_database_integrity(self) -> DatabaseIntegrityReport:
        """Execute comprehensive integrity audit across all analytical relations."""
        ...
