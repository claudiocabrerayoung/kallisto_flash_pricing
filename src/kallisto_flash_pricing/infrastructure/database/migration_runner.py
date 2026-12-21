"""Automated DuckDB Schema Migration Harness for Project Kallisto.

Executes versioned SQL migrations with transactional safety, SHA-256 checksum verification,
and schema drift detection.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
from pathlib import Path
from typing import Any

import duckdb


@dataclasses.dataclass(frozen=True, slots=True)
class MigrationRecord:
    """Immutable record of an applied database migration."""

    version: int
    name: str
    applied_at_utc: str
    checksum_sha256: str


@dataclasses.dataclass(frozen=True, slots=True)
class MigrationReport:
    """Comprehensive summary of migration execution."""

    success: bool
    current_version: int
    applied_count: int
    applied_migrations: tuple[MigrationRecord, ...]
    error_message: str | None = None


class MigrationError(Exception):
    """Raised when migration fails or schema checksum drift is detected."""


class DuckDBMigrationRunner:
    """Manages transactional forward migrations, checksum audits, and schema state."""

    DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parents[4] / "scripts" / "migrations"

    def __init__(
        self,
        db_path: str = ":memory:",
        migrations_dir: str | Path | None = None,
        connection: duckdb.DuckDBPyConnection | None = None,
    ) -> None:
        self.db_path = db_path
        self._external_conn = connection
        if migrations_dir is None:
            self.migrations_dir = self.DEFAULT_MIGRATIONS_DIR
        else:
            self.migrations_dir = Path(migrations_dir)

        if self._external_conn is None and self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    def _get_connection(self) -> tuple[duckdb.DuckDBPyConnection, bool]:
        """Return a connection and a boolean indicating whether it should be closed."""
        if self._external_conn is not None:
            return self._external_conn, False
        return duckdb.connect(self.db_path), True

    @staticmethod
    def compute_checksum(content: str) -> str:
        """Calculate SHA-256 hexadecimal digest for migration file contents."""
        return hashlib.sha256(content.strip().encode("utf-8")).hexdigest()

    def discover_migrations(self) -> list[tuple[int, str, Path]]:
        """Discover and sort available .sql migration files (e.g. 001_initial_schema.sql)."""
        if not self.migrations_dir.exists():
            return []

        migrations: list[tuple[int, str, Path]] = []
        for file_path in sorted(self.migrations_dir.glob("*.sql")):
            filename = file_path.name
            parts = filename.split("_", 1)
            if len(parts) == 2 and parts[0].isdigit():
                version = int(parts[0])
                name = parts[1].replace(".sql", "")
                migrations.append((version, name, file_path))

        migrations.sort(key=lambda m: m[0])
        return migrations

    def get_applied_migrations(self, conn: duckdb.DuckDBPyConnection) -> dict[int, MigrationRecord]:
        """Fetch all previously applied migrations from the metadata table."""
        conn.execute("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name VARCHAR NOT NULL,
                applied_at_utc VARCHAR NOT NULL,
                checksum_sha256 VARCHAR NOT NULL
            );
        """)

        records: dict[int, MigrationRecord] = {}
        rows: list[Any] = conn.execute("""
            SELECT version, name, applied_at_utc, checksum_sha256
            FROM schema_migrations
            ORDER BY version ASC
        """).fetchall()

        for row in rows:
            rec = MigrationRecord(
                version=int(row[0]),
                name=str(row[1]),
                applied_at_utc=str(row[2]),
                checksum_sha256=str(row[3]),
            )
            records[rec.version] = rec

        return records

    def run_migrations(self) -> MigrationReport:
        """Run all pending migrations in ascending version sequence with transactional atomicity."""
        conn, should_close = self._get_connection()
        try:
            applied = self.get_applied_migrations(conn)
            available = self.discover_migrations()

            # 1. Audit already-applied migrations for checksum drift
            for version, _name, path in available:
                if version in applied:
                    content = path.read_text(encoding="utf-8")
                    checksum = self.compute_checksum(content)
                    if checksum != applied[version].checksum_sha256:
                        raise MigrationError(
                            f"Schema drift detected in migration {version}_{_name}! "
                            f"Recorded checksum={applied[version].checksum_sha256}, "
                            f"current file checksum={checksum}"
                        )

            # 2. Execute pending migrations
            newly_applied: list[MigrationRecord] = []
            for version, name, path in available:
                if version not in applied:
                    content = path.read_text(encoding="utf-8")
                    checksum = self.compute_checksum(content)
                    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

                    # Execute SQL migration in transaction
                    conn.execute("BEGIN TRANSACTION;")
                    try:
                        conn.execute(content)
                        conn.execute(
                            """
                            INSERT INTO schema_migrations (
                                version, name, applied_at_utc, checksum_sha256
                            ) VALUES (?, ?, ?, ?)
                            """,
                            [version, name, now_iso, checksum],
                        )
                        conn.execute("COMMIT;")
                    except Exception as exc:
                        conn.execute("ROLLBACK;")
                        raise MigrationError(
                            f"Migration {version}_{name} failed to apply: {exc}"
                        ) from exc

                    rec = MigrationRecord(
                        version=version,
                        name=name,
                        applied_at_utc=now_iso,
                        checksum_sha256=checksum,
                    )
                    newly_applied.append(rec)
                    applied[version] = rec

            current_ver = max(applied.keys()) if applied else 0
            return MigrationReport(
                success=True,
                current_version=current_ver,
                applied_count=len(newly_applied),
                applied_migrations=tuple(newly_applied),
            )
        finally:
            if should_close:
                conn.close()
