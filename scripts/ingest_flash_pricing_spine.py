#!/usr/bin/env python3
"""Project Kallisto: Analytical Spine Migration and Pre-Flight Ingestion Initializer.

Initializes `data/kallisto_analytics.duckdb` with all 44 analytical/operational tables
(45 total including `schema_migrations`), composite indexes, and SHA-256 cryptographic
event sourcing ledger.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kallisto_flash_pricing.infrastructure.adapters.duckdb_adapter import (  # noqa: E402
    ALL_ANALYTICAL_TABLES,
    DuckDBAnalyticsAdapter,
)
from kallisto_flash_pricing.infrastructure.database.migration_runner import (  # noqa: E402
    DuckDBMigrationRunner,
)


def main() -> int:
    """Run automated schema migrations and verify analytical spine integrity."""
    db_path = REPO_ROOT / "data" / "kallisto_analytics.duckdb"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    print("======================================================================")
    print("Project Kallisto: DuckDB Analytical Spine Initialization")
    print(f"Target Database: {db_path}")
    print("======================================================================")

    # 1. Run migrations
    print("\n--- 1. Executing Transactional Migrations ---")
    runner = DuckDBMigrationRunner(str(db_path))
    report = runner.run_migrations()
    if not report.success:
        print(f"[ERROR] Migration failed: {report.error_message}")
        return 1

    print(
        f"[SUCCESS] Applied {report.applied_count} migrations. "
        f"Current Version: {report.current_version}"
    )
    for m in report.applied_migrations:
        print(f"  - Version {m.version:03d} ({m.name}) | SHA256: {m.checksum_sha256[:12]}...")

    # 2. Connect adapter and verify schema
    print(f"\n--- 2. Verifying All {len(ALL_ANALYTICAL_TABLES)} Analytical Relations & Indexes ---")
    adapter = DuckDBAnalyticsAdapter(str(db_path))
    try:
        integrity = adapter.audit_database_integrity()
        if not integrity.is_valid:
            print("[ERROR] Database integrity audit failed:")
            for err in integrity.errors:
                print(f"  - {err}")
            return 1

        print(f"[SUCCESS] All {integrity.total_tables} analytical relations verified healthy.")
        print(f"  - Total Analytical Tables Audited: {len(ALL_ANALYTICAL_TABLES)}")
        print(f"  - Total Rows: {integrity.total_rows}")

        # 3. Append initialization event to SHA-256 cryptographic event ledger
        print("\n--- 3. Recording Initialization Event in SHA-256 Event Ledger ---")
        entry = adapter.append_ledger_entry(
            event_type="ANALYTICAL_SPINE_INITIALIZED",
            campaign_id="SYSTEM_BOOTSTRAP",
            actor="DuckDBMigrationRunner",
            payload={
                "db_path": str(db_path),
                "total_tables": len(ALL_ANALYTICAL_TABLES),
                "migration_version": report.current_version,
            },
        )
        print(f"  - Sequence ID:   {entry.sequence_id}")
        print(f"  - Previous Hash: {entry.previous_hash[:16]}...")
        print(f"  - Event Hash:    {entry.event_hash[:16]}...")

        # 4. Verify cryptographic chain
        is_valid, length, tip = adapter.verify_ledger_chain()
        if not is_valid:
            print(f"[ERROR] Cryptographic ledger chain broken: {tip}")
            return 1
        print(
            f"[SUCCESS] Cryptographic SHA-256 event ledger chain valid "
            f"(Length: {length}, Tip: {tip[:16]}...)"
        )

        print("\n======================================================================")
        print("[SPINE READY] Kallisto DuckDB Analytical Spine is Fully Operational.")
        print("======================================================================")
        return 0
    finally:
        adapter.close()


if __name__ == "__main__":
    sys.exit(main())
