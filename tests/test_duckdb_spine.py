"""Hermetic test suite for DuckDB Analytical Spine, Migration Runner, and SHA-256 Event Ledger.

Verifies DuckDB spine (Migrations 001-003) deliverables:
1. Transactional DDL for all 44 analytical/operational relations (45 incl. schema_migrations).
2. DuckDBMigrationRunner forward execution, idempotency, and checksum drift detection.
3. ColumnarStorageEngine vectorized analytical query execution & SQLi-safe load_parquet_partition.
4. AppendOnlyLog event append and windowed replay.
5. INV-12 SHA-256 cryptographic hash-chain integrity and tamper detection.
6. Migration 002 CHECK constraints and idempotency-first 409 conflict detection.
"""

from __future__ import annotations

import datetime
from collections.abc import Iterator
from pathlib import Path

import pytest

from kallisto_flash_pricing._kernels.infrastructure.storage.event_log import ImmutableEvent
from kallisto_flash_pricing.core.ports.analytics_repository import (
    GENESIS_LEDGER_HASH,
    IdempotencyConflictError,
    LedgerChainEntry,
)
from kallisto_flash_pricing.infrastructure.adapters.duckdb_adapter import (
    ALL_ANALYTICAL_TABLES,
    DuckDBAnalyticsAdapter,
)
from kallisto_flash_pricing.infrastructure.database.migration_runner import (
    DuckDBMigrationRunner,
    MigrationError,
)


class TestDuckDBMigrationRunner:
    """Rigorous verification of DuckDBMigrationRunner transactional mechanics."""

    def test_migration_discovery(self) -> None:
        """Verify discovery of numbered .sql migration files."""
        runner = DuckDBMigrationRunner()
        migrations = runner.discover_migrations()
        assert len(migrations) >= 1
        version, name, path = migrations[0]
        assert version == 1
        assert name == "initial_schema"
        assert path.exists()

    def test_run_migrations_in_memory_and_idempotency(self) -> None:
        """Verify forward execution and idempotency of migrations."""
        import duckdb

        conn = duckdb.connect(":memory:")
        try:
            runner = DuckDBMigrationRunner(connection=conn)
            report = runner.run_migrations()
            assert report.success is True
            assert report.applied_count >= 1
            assert report.current_version >= 1

            # Re-running must be a no-op
            second_report = runner.run_migrations()
            assert second_report.success is True
            assert second_report.applied_count == 0
            assert second_report.current_version == report.current_version
        finally:
            conn.close()

    def test_checksum_drift_detection(self, tmp_path: Path) -> None:
        """Verify that altering an already-applied migration raises MigrationError."""
        mig_dir = tmp_path / "migrations"
        mig_dir.mkdir()
        mig_file = mig_dir / "001_test.sql"
        mig_file.write_text("CREATE TABLE test_tbl (id INT);", encoding="utf-8")

        db_path = str(tmp_path / "test.duckdb")
        runner = DuckDBMigrationRunner(db_path=db_path, migrations_dir=mig_dir)
        report = runner.run_migrations()
        assert report.success is True

        # Tamper with file
        mig_file.write_text("CREATE TABLE test_tbl (id INT, tampered INT);", encoding="utf-8")
        with pytest.raises(MigrationError, match="Schema drift detected"):
            runner.run_migrations()


class TestDuckDBAnalyticalSpineAdapter:
    """Verification of DuckDBAnalyticsAdapter protocols, schema, and cryptographic ledger."""

    @pytest.fixture
    def adapter(self) -> Iterator[DuckDBAnalyticsAdapter]:
        inst = DuckDBAnalyticsAdapter(database_path=":memory:")
        yield inst
        inst.close()

    def test_all_analytical_tables_exist_and_healthy(self, adapter: DuckDBAnalyticsAdapter) -> None:
        """Verify that all 44 analytical/operational relations (45 total) exist and are clean."""
        report = adapter.audit_database_integrity()
        assert report.is_valid is True, f"Integrity errors: {report.errors}"
        assert len(ALL_ANALYTICAL_TABLES) == 44
        assert report.total_tables == 44

        for tbl in ALL_ANALYTICAL_TABLES:
            assert tbl in report.table_counts, f"Missing analytical table: {tbl}"
            stats = adapter.get_table_statistics(tbl)
            assert stats.column_count > 0

    def test_load_parquet_partition_rejects_sqli_and_bad_tables(
        self, adapter: DuckDBAnalyticsAdapter
    ) -> None:
        """Verify SQLi path & table whitelist enforcement."""
        with pytest.raises(ValueError, match="Unsafe parquet file path"):
            adapter.load_parquet_partition("x.parquet' ; SELECT 1; --")
        with pytest.raises(ValueError, match="Disallowed or unknown analytical table"):
            adapter.load_parquet_partition("valid.parquet", table_name="raw_flash_checkouts; DROP")
        with pytest.raises(ValueError, match="Disallowed or unknown analytical table"):
            adapter.get_table_statistics("nonexistent_table")

    def test_migration_002_idempotency_conflict_and_check_constraints(
        self, adapter: DuckDBAnalyticsAdapter
    ) -> None:
        """Verify Migration 002 SHA-256 idempotency 409 conflict & SQL CHECK constraints."""
        sha_a = "a" * 64
        sha_b = "b" * 64
        replayed, body = adapter.check_or_record_idempotency("KEY-1", sha_a, '{"ok":true}', 200)
        assert replayed is False
        assert body == '{"ok":true}'

        replayed_2, body_2 = adapter.check_or_record_idempotency(
            "KEY-1", sha_a, '{"ok":false}', 200
        )
        assert replayed_2 is True
        assert body_2 == '{"ok":true}'

        with pytest.raises(IdempotencyConflictError):
            adapter.check_or_record_idempotency("KEY-1", sha_b, '{"ok":true}', 200)

        with pytest.raises(Exception, match="CHECK constraint"):
            adapter.conn.execute(
                """
                INSERT INTO switchback_ope_evaluations VALUES (
                    'EV-1', 'SW', 24, 2, 1.0, 1.0, 10.0, 5.0, 1.0, TRUE, '2026-12-14T00:00:00Z'
                )
                """
            )

    def test_columnar_storage_engine_protocol(self, adapter: DuckDBAnalyticsAdapter) -> None:
        """Verify ColumnarStorageEngine vectorized execution."""
        res = adapter.execute_vectorized_query("SELECT count(*) FROM raw_zone_warehouses")
        assert len(res) == 1
        assert res[0][0] == 0

    def test_append_only_log_protocol(self, adapter: DuckDBAnalyticsAdapter) -> None:
        """Verify AppendOnlyLog protocol append and replay."""
        now = datetime.datetime.now(datetime.timezone.utc).timestamp()
        event1 = ImmutableEvent(
            timestamp=now - 10,
            event_type="DISPATCH_TEST_1",
            payload={"campaign_id": "CAMP-01", "order_id": "ORD-001"},
        )
        event2 = ImmutableEvent(
            timestamp=now,
            event_type="DISPATCH_TEST_2",
            payload={"campaign_id": "CAMP-01", "order_id": "ORD-002"},
        )

        adapter.append(event1)
        adapter.append(event2)

        replayed = adapter.replay(start_time=now - 20, end_time=now + 5)
        assert len(replayed) == 2
        assert replayed[0].event_type == "DISPATCH_TEST_1"
        assert replayed[1].event_type == "DISPATCH_TEST_2"

    def test_cryptographic_sha256_hash_chain_and_tamper_detection(
        self, adapter: DuckDBAnalyticsAdapter
    ) -> None:
        """Verify Invariant 12/20 SHA-256 hash chaining and tamper detection."""
        # 1. Initial state
        is_valid, length, tip = adapter.verify_ledger_chain()
        assert is_valid is True
        assert length == 0
        assert tip == GENESIS_LEDGER_HASH

        # 2. Append entries
        entry1 = adapter.append_ledger_entry(
            event_type="FLASH_SALE_OPENED",
            campaign_id="CAMP-2026-01",
            actor="Scheduler",
            payload={"start_hour": 10, "end_hour": 14},
        )
        assert entry1.sequence_id == 1
        assert entry1.previous_hash == GENESIS_LEDGER_HASH

        entry2 = adapter.append_ledger_entry(
            event_type="HOURLY_PRICE_COMMITTED",
            campaign_id="CAMP-2026-01",
            actor="PFA_Policy",
            payload={"sku_id": "SKU_01", "markdown": 0.20},
        )
        assert entry2.sequence_id == 2
        assert entry2.previous_hash == entry1.event_hash

        # 3. Verify valid chain
        is_valid, length, tip = adapter.verify_ledger_chain()
        assert is_valid is True
        assert length == 2
        assert tip == entry2.event_hash

        # 4. Inject malicious tampering into SQLite/DuckDB storage
        adapter.conn.execute(
            """
            UPDATE kallisto_event_ledger
            SET payload_json = '{"sku_id":"SKU_01","markdown":0.40}'
            WHERE sequence_id = 2
            """
        )

        # 5. Verify tamper detection
        is_tampered_valid, broken_idx, err_msg = adapter.verify_ledger_chain()
        assert is_tampered_valid is False
        assert broken_idx == 1
        assert "Tampered digest at sequence 2" in err_msg


class TestLedgerChainEntryDigestCalculations:
    """Unit tests for LedgerChainEntry cryptographic calculations."""

    def test_deterministic_sha256_digest(self) -> None:
        """Verify that identical fields yield identical hashes."""
        entry_a = LedgerChainEntry.create(
            sequence_id=1,
            event_type="ORDER_RECEIVED",
            campaign_id="CAMP-01",
            actor="CustomerAPI",
            payload={"order_id": "ORD-123", "qty": 2},
            previous_hash=GENESIS_LEDGER_HASH,
            timestamp_utc="2026-11-03T21:00:00Z",
        )
        entry_b = LedgerChainEntry.create(
            sequence_id=1,
            event_type="ORDER_RECEIVED",
            campaign_id="CAMP-01",
            actor="CustomerAPI",
            payload={"order_id": "ORD-123", "qty": 2},
            previous_hash=GENESIS_LEDGER_HASH,
            timestamp_utc="2026-11-03T21:00:00Z",
        )
        assert entry_a.event_hash == entry_b.event_hash
        assert len(entry_a.event_hash) == 64
