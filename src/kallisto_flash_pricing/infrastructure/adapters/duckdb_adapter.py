"""Vectorized DuckDB OLAP repository and cryptographic event ledger adapter.

Implements KallistoAnalyticsRepositoryPort, ColumnarStorageEngine, AppendOnlyLog,
and DrivenAdapter. Enforces:
- Reconciles ALL_ANALYTICAL_TABLES to 44 analytical/operational tables (45 incl. schema_migrations).
- Eliminates SQL injection in load_parquet_partition & get_table_statistics via table whitelist
  and parameterized read_parquet(?) queries.
- Fails closed if SQL migrations are missing (removes partial 4-table fallback).
- Adds SHA-256 idempotency-key conflict detection (409), transactional outbox persistence,
  and signed policy release persistence.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from kallisto_flash_pricing._kernels.infrastructure.hexagonal_architecture import DrivenAdapter
from kallisto_flash_pricing._kernels.infrastructure.storage.event_log import (
    AppendOnlyLog,
    ImmutableEvent,
)
from kallisto_flash_pricing._kernels.infrastructure.storage.olap_engine import (
    ColumnarStorageEngine,
)
from kallisto_flash_pricing.core.domain.allotment_domain import AllotmentRebalancePlan
from kallisto_flash_pricing.core.domain.order import FlashSaleOrder
from kallisto_flash_pricing.core.domain.pricing_domain import MarkdownLadderCommitment
from kallisto_flash_pricing.core.ports.analytics_repository import (
    GENESIS_LEDGER_HASH,
    DatabaseIntegrityReport,
    IdempotencyConflictError,
    KallistoAnalyticsRepositoryPort,
    LedgerChainEntry,
    TableStatistics,
)
from kallisto_flash_pricing.infrastructure.database.migration_runner import (
    DuckDBMigrationRunner,
    MigrationError,
)

_UNSAFE_PATH_TOKENS = ("'", '"', ";", "\x00", "--", "/*", "*/", "\r", "\n")

ALL_ANALYTICAL_TABLES: tuple[str, ...] = (
    # Group 1: Raw Empirical Streams (5)
    "raw_flash_campaigns",
    "raw_hourly_sku_prices",
    "raw_flash_checkouts",
    "raw_zone_warehouses",
    "raw_competitor_scrapes",
    # Group 2: Econometric & Spatial Calibration (13)
    "spatial_zone_clusters",
    "covariance_pca_components",
    "cross_sku_elasticity_matrix",
    "state_space_dfm_factors",
    "spatiotemporal_var_diffusion",
    "mint_hierarchical_reconciliation",
    "sampling_weights_master",
    "combined_design_effects",
    "zone_sku_flash_demand_moments",
    "hero_sku_price_elasticity_profiles",
    "flash_allotment_topology",
    "stochastic_outliers_macro_hours",
    "stochastic_outliers_micro_checkouts",
    # Group 3: Powell 5-Tuple & GAAP State (5)
    "gaap_objective_master_reports",
    "gaap_objective_micro_checkouts",
    "state_vector_snapshots",
    "state_vector_smc_particles",
    "state_vector_wtp_beliefs",
    # Group 4: Distributed State Integrity & Sagas (4)
    "kallisto_event_ledger",
    "saga_execution_journal",
    "soft_hold_allocations",
    "observability_telemetry_events",
    # Group 5: Algorithmic Grand Tournament (1)
    "grand_tournament_results",
    # Operational Tables (3)
    "flash_sale_orders",
    "hourly_markdown_commitments",
    "allotment_rebalance_plans",
    # Migration 002: Hardened Idempotency, Fenced Outbox, Releases, Switchback/OPE (4)
    "acl_idempotency_keys",
    "integration_outbox",
    "policy_model_releases",
    "switchback_ope_evaluations",
    # Migration 003: Empirical Bronze Staging & Provenance Runs (9)
    "bronze_jd_network",
    "bronze_jd_skus",
    "bronze_jd_orders",
    "bronze_jd_deliveries",
    "bronze_jd_inventory",
    "bronze_jd_users",
    "bronze_jd_daily_sku_prices",
    "bronze_frn50k_hourly_summary",
    "empirical_ingestion_runs",
)

_ALLOWED_TABLES_SET: frozenset[str] = frozenset(ALL_ANALYTICAL_TABLES)


def _validate_table_name(table_name: str) -> str:
    if table_name not in _ALLOWED_TABLES_SET:
        raise ValueError(f"Disallowed or unknown analytical table name: {table_name!r}")
    return table_name


class DuckDBAnalyticsAdapter(
    KallistoAnalyticsRepositoryPort,
    ColumnarStorageEngine,
    AppendOnlyLog,
    DrivenAdapter,
):
    """Vectorized DuckDB OLAP repository, SHA-256 event ledger, and storage engine."""

    DEFAULT_DB_PATH = Path(__file__).resolve().parents[4] / "data" / "kallisto_analytics.duckdb"

    def __init__(self, database_path: str = ":memory:") -> None:
        self.database_path = database_path
        if database_path != ":memory:":
            db_file = Path(database_path)
            db_file.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(self.database_path)
        self.initialize_schema()

    def initialize_schema(self) -> None:
        """Run versioned migrations fail-closed to guarantee all 44 analytical tables exist."""
        runner = DuckDBMigrationRunner(connection=self.conn)
        available = runner.discover_migrations()
        if not available:
            raise MigrationError(
                f"No SQL migration files found under {runner.migrations_dir}; refusing partial DDL"
            )
        runner.run_migrations()

    # --------------------------------------------------------------------------
    # ColumnarStorageEngine (Vendored OLAP Protocol)
    # --------------------------------------------------------------------------
    def execute_vectorized_query(self, query: str) -> Any:
        """Execute a vectorized analytical query against DuckDB and return fetched results."""
        return self.conn.execute(query).fetchall()

    def load_parquet_partition(
        self,
        file_path: str,
        table_name: str = "raw_flash_checkouts",
    ) -> None:
        """Safely load a Parquet partition into a whitelisted table via parameterized query."""
        safe_table = _validate_table_name(table_name)
        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("Parquet file_path must be a non-empty string")
        if any(tok in file_path for tok in _UNSAFE_PATH_TOKENS):
            raise ValueError(f"Unsafe parquet file path rejected: {file_path!r}")
        resolved = Path(file_path).expanduser().resolve()
        if any(tok in str(resolved) for tok in _UNSAFE_PATH_TOKENS):
            raise ValueError(f"Unsafe resolved parquet path rejected: {resolved!s}")
        self.conn.execute(
            f"INSERT INTO {safe_table} SELECT * FROM read_parquet(?)",
            [str(resolved)],
        )

    # --------------------------------------------------------------------------
    # Idempotency Keys, Outbox & Signed Releases (Migration 002)
    # --------------------------------------------------------------------------
    def check_or_record_idempotency(
        self,
        idempotency_key: str,
        request_sha256: str,
        response_json: str,
        status_code: int = 200,
    ) -> tuple[bool, str]:
        """Enforce idempotency-first SHA-256 conflict detection (HTTP 409)."""
        existing = self.conn.execute(
            """
            SELECT request_sha256, response_json
            FROM acl_idempotency_keys
            WHERE idempotency_key = ?
            """,
            [idempotency_key],
        ).fetchone()
        if existing is not None:
            stored_sha = str(existing[0])
            if stored_sha != request_sha256:
                raise IdempotencyConflictError(
                    f"Idempotency key '{idempotency_key}' reused with mismatched request digest"
                )
            return True, str(existing[1])

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT INTO acl_idempotency_keys (
                idempotency_key, request_sha256, response_json, status_code, created_at_utc
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [idempotency_key, request_sha256, response_json, status_code, now_iso],
        )
        return False, response_json

    def persist_outbox_record(
        self,
        *,
        outbox_id: str,
        resource_key: str,
        fencing_token: int,
        idempotency_key: str,
        event_type: str,
        payload: Mapping[str, Any],
        status: str = "PENDING",
        attempts: int = 0,
    ) -> None:
        """Persist a fenced transactional outbox event."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        payload_json = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"))
        self.conn.execute(
            """
            INSERT INTO integration_outbox (
                outbox_id, resource_key, fencing_token, idempotency_key,
                event_type, payload_json, status, attempts, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                outbox_id,
                resource_key,
                fencing_token,
                idempotency_key,
                event_type,
                payload_json,
                status,
                attempts,
                now_iso,
            ],
        )

    def persist_model_release(
        self,
        *,
        release_id: str,
        model_name: str,
        model_version: str,
        policy_version: str,
        feature_schema_version: str,
        configuration_version: str,
        artifact_sha256: str,
        status: str,
        approved_by: str,
        approved_at_utc: str,
    ) -> None:
        """Persist a SHA-256-signed policy release metadata record."""
        self.conn.execute(
            """
            INSERT OR REPLACE INTO policy_model_releases (
                release_id, model_name, model_version, policy_version,
                feature_schema_version, configuration_version, artifact_sha256,
                status, approved_by, approved_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                release_id,
                model_name,
                model_version,
                policy_version,
                feature_schema_version,
                configuration_version,
                artifact_sha256,
                status,
                approved_by,
                approved_at_utc,
            ],
        )

    # --------------------------------------------------------------------------
    # AppendOnlyLog (Vendored Event Sourcing Protocol)
    # --------------------------------------------------------------------------
    def append(self, event: ImmutableEvent) -> None:
        """Append an ImmutableEvent into the cryptographic event log."""
        self.append_ledger_entry(
            event_type=event.event_type,
            campaign_id=str(event.payload.get("campaign_id", "DEFAULT_CAMPAIGN")),
            actor=str(event.payload.get("actor", "System")),
            payload=event.payload,
        )

    def replay(self, start_time: float, end_time: float) -> list[ImmutableEvent]:
        """Reconstruct domain events between start_time and end_time timestamps."""
        start_iso = datetime.datetime.fromtimestamp(
            start_time, tz=datetime.timezone.utc
        ).isoformat()
        end_iso = datetime.datetime.fromtimestamp(end_time, tz=datetime.timezone.utc).isoformat()
        rows = self.conn.execute(
            """
            SELECT timestamp_utc, event_type, payload_json
            FROM kallisto_event_ledger
            WHERE timestamp_utc >= ? AND timestamp_utc <= ?
            ORDER BY sequence_id ASC
            """,
            [start_iso, end_iso],
        ).fetchall()

        events: list[ImmutableEvent] = []
        for r in rows:
            ts_dt = datetime.datetime.fromisoformat(str(r[0]))
            payload = json.loads(str(r[2]))
            events.append(
                ImmutableEvent(
                    timestamp=ts_dt.timestamp(),
                    event_type=str(r[1]),
                    payload=payload,
                )
            )
        return events

    # --------------------------------------------------------------------------
    # Cryptographic SHA-256 Event Sourcing (INV-12)
    # --------------------------------------------------------------------------
    def append_ledger_entry(
        self,
        event_type: str,
        campaign_id: str,
        actor: str,
        payload: Mapping[str, Any],
    ) -> LedgerChainEntry:
        """Append an event to the monotonic cryptographic SHA-256 hash chain."""
        prev_res = self.conn.execute(
            """
            SELECT sequence_id, event_hash
            FROM kallisto_event_ledger
            ORDER BY sequence_id DESC
            LIMIT 1
            """
        ).fetchone()

        if prev_res is None:
            sequence_id = 1
            previous_hash = GENESIS_LEDGER_HASH
        else:
            sequence_id = int(prev_res[0]) + 1
            previous_hash = str(prev_res[1])

        entry = LedgerChainEntry.create(
            sequence_id=sequence_id,
            event_type=event_type,
            campaign_id=campaign_id,
            actor=actor,
            payload=payload,
            previous_hash=previous_hash,
        )

        self.conn.execute(
            """
            INSERT INTO kallisto_event_ledger (
                sequence_id, timestamp_utc, event_type, campaign_id, actor,
                payload_json, previous_hash, event_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                entry.sequence_id,
                entry.timestamp_utc,
                entry.event_type,
                entry.campaign_id,
                entry.actor,
                entry.payload_json,
                entry.previous_hash,
                entry.event_hash,
            ],
        )
        return entry

    def get_latest_ledger_hash(self) -> str:
        """Return the tip hash of the cryptographic event ledger."""
        res = self.conn.execute(
            "SELECT event_hash FROM kallisto_event_ledger ORDER BY sequence_id DESC LIMIT 1"
        ).fetchone()
        return str(res[0]) if res else GENESIS_LEDGER_HASH

    def verify_ledger_chain(self) -> tuple[bool, int, str]:
        """Verify the cryptographic SHA-256 hash chain from genesis to tip."""
        rows = self.conn.execute(
            """
            SELECT sequence_id, timestamp_utc, event_type, campaign_id, actor,
                   payload_json, previous_hash, event_hash
            FROM kallisto_event_ledger
            ORDER BY sequence_id ASC
            """
        ).fetchall()

        if not rows:
            return True, 0, GENESIS_LEDGER_HASH

        expected_prev = GENESIS_LEDGER_HASH
        for idx, r in enumerate(rows, start=1):
            seq = int(r[0])
            _ts = str(r[1])
            ev_type = str(r[2])
            camp = str(r[3])
            act = str(r[4])
            pj = str(r[5])
            prev_h = str(r[6])
            ev_h = str(r[7])

            if seq != idx:
                return False, idx - 1, f"Sequence gap at row {idx}, got {seq}"
            if prev_h != expected_prev:
                return (
                    False,
                    idx - 1,
                    (
                        f"Hash break at row {idx}: "
                        f"previous_hash '{prev_h}' != expected '{expected_prev}'"
                    ),
                )

            computed = LedgerChainEntry.compute_digest(
                previous_hash=prev_h,
                sequence_id=seq,
                event_type=ev_type,
                campaign_id=camp,
                actor=act,
                payload_json=pj,
            )
            if ev_h != computed:
                return (
                    False,
                    idx - 1,
                    f"Tampered digest at sequence {seq}: stored '{ev_h}' != computed '{computed}'",
                )
            expected_prev = ev_h

        return True, len(rows), expected_prev

    # --------------------------------------------------------------------------
    # KallistoAnalyticsRepositoryPort Operations
    # --------------------------------------------------------------------------
    def persist_orders(self, orders: Sequence[FlashSaleOrder]) -> int:
        """Vectorized batch insertion of validated flash orders."""
        if not orders:
            return 0
        records = [
            (
                o.order_id,
                o.customer_id,
                o.campaign_id,
                o.macro_hour,
                o.micro_step,
                o.sku_id,
                o.category_id,
                o.zone_id,
                o.quantity,
                o.listed_base_price,
                o.applied_markdown,
                o.effective_unit_price,
                o.customer_lat,
                o.customer_lng,
                o.postal_prefix,
                o.accepts_pool_fallback_hint,
            )
            for o in orders
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO flash_sale_orders
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        return len(records)

    def persist_markdown_commitments(self, commitments: Sequence[MarkdownLadderCommitment]) -> int:
        """Vectorized batch insertion of hourly markdown commitments."""
        if not commitments:
            return 0
        records = [
            (
                c.macro_hour,
                c.sku_id,
                c.previous_markdown,
                c.committed_markdown,
                c.effective_price,
                c.base_price,
            )
            for c in commitments
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO hourly_markdown_commitments
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        return len(records)

    def persist_rebalance_plans(self, plans: Sequence[AllotmentRebalancePlan]) -> int:
        """Vectorized batch insertion of macro allotment rebalance plans."""
        if not plans:
            return 0
        records = [
            (
                p.macro_hour,
                p.sku_id,
                p.pool_stock_before,
                p.requested_allocations[0],
                p.requested_allocations[1],
                p.requested_allocations[2],
                p.requested_allocations[3],
                p.requested_allocations[4],
                p.rationed_allocations[0],
                p.rationed_allocations[1],
                p.rationed_allocations[2],
                p.rationed_allocations[3],
                p.rationed_allocations[4],
                p.pool_stock_after,
            )
            for p in plans
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO allotment_rebalance_plans
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        return len(records)

    def get_table_statistics(self, table_name: str) -> TableStatistics:
        """Query row count and column metadata for a whitelisted analytical table."""
        safe_table = _validate_table_name(table_name)
        count_res = self.conn.execute(f"SELECT COUNT(*) FROM {safe_table}").fetchone()
        row_count = int(count_res[0]) if count_res else 0
        col_res = self.conn.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = ?
            ORDER BY ordinal_position ASC
            """,
            [safe_table],
        ).fetchall()
        column_names = tuple(str(row[0]) for row in col_res)
        return TableStatistics(
            table_name=safe_table,
            row_count=row_count,
            column_count=len(column_names),
            column_names=column_names,
        )

    def audit_database_integrity(self) -> DatabaseIntegrityReport:
        """Audit all 44 analytical/operational tables for row counts, nulls, and schema health."""
        table_counts: dict[str, int] = {}
        null_counts: dict[str, dict[str, int]] = {}
        total_rows = 0
        errors: list[str] = []

        for tbl in ALL_ANALYTICAL_TABLES:
            try:
                stats = self.get_table_statistics(tbl)
                table_counts[tbl] = stats.row_count
                total_rows += stats.row_count
                tbl_nulls: dict[str, int] = {}
                for col in stats.column_names:
                    nc = self.conn.execute(
                        f'SELECT COUNT(*) FROM "{tbl}" WHERE "{col}" IS NULL'
                    ).fetchone()
                    tbl_nulls[col] = int(nc[0]) if nc else 0
                null_counts[tbl] = tbl_nulls
            except Exception as exc:
                errors.append(f"Failed to audit table {tbl}: {exc}")

        return DatabaseIntegrityReport(
            is_valid=len(errors) == 0,
            total_tables=len(table_counts),
            total_rows=total_rows,
            table_counts=table_counts,
            null_counts=null_counts,
            errors=tuple(errors),
        )

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        self.conn.close()
