#!/usr/bin/env python3
"""Bronze -> Silver -> Gold Empirical Calibration ETL Driver (`make ingest-empirical`).

Reads SHA-256-verified raw files from Git-ignored ``data/raw/``, populates all
44 DuckDB analytical/operational tables (Migrations 001+002+003), appends an immutable
``EMPIRICAL_CORPUS_INGESTED`` SHA-256 ledger entry, and exports the compact Git-tracked
fixture ``data/fixtures/empirical_calibration_profile_v1.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kallisto_flash_pricing.infrastructure.adapters.duckdb_adapter import (  # noqa: E402
    DuckDBAnalyticsAdapter,
)
from kallisto_flash_pricing.infrastructure.adapters.empirical_etl_adapter import (  # noqa: E402
    KallistoEmpiricalETLAdapter,
)


def main(argv: list[str] | None = None) -> int:
    """Execute end-to-end empirical Bronze -> Silver -> Gold ingestion & calibration."""
    parser = argparse.ArgumentParser(
        description="Ingest JD.com MSOM 2020 + FreshRetailNet-50K into Kallisto DuckDB spine"
    )
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=REPO_ROOT / "data" / "kallisto_analytics.duckdb",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=REPO_ROOT / "data" / "fixtures" / "empirical_ingestion_manifest_v1.json",
    )
    parser.add_argument(
        "--profile-out",
        type=Path,
        default=REPO_ROOT / "data" / "fixtures" / "empirical_calibration_profile_v1.json",
    )
    parser.add_argument("--hero-skus", type=int, default=20)
    args = parser.parse_args(argv)

    manifest_sha = ""
    if args.manifest_path.exists():
        manifest = json.loads(args.manifest_path.read_text(encoding="utf-8"))
        manifest_sha = str(manifest.get("manifest_sha256", ""))

    raw_jd = args.raw_dir / "jd_msom_2020"
    raw_frn = args.raw_dir / "freshretailnet_50k"

    print("======================================================================")
    print("Project Kallisto: Empirical Bronze -> Silver -> Gold Calibration ETL")
    print(f"DuckDB Spine: {args.db_path}")
    print(f"Manifest SHA: {manifest_sha[:16]}...")
    print("======================================================================")

    db = DuckDBAnalyticsAdapter(str(args.db_path))
    try:
        etl = KallistoEmpiricalETLAdapter(db)

        print("\n--- 1. Loading Bronze JD.com MSOM 2020 CSVs ---")
        jd_counts = etl.load_bronze_jd_csvs(raw_jd)
        for tbl, cnt in jd_counts.items():
            print(f"  {tbl:<28}: {cnt:>10,} rows")

        print("\n--- 2. Aggregating FreshRetailNet-50K Parquet (Vectorized UNNEST) ---")
        frn_cnt = etl.aggregate_bronze_frn50k_parquet(raw_frn, include_train=True)
        print(f"  bronze_frn50k_hourly_summary : {frn_cnt:>10,} rows")

        print("\n--- 3. Running Silver Perimeter Projection & Gold Calibration ---")
        profile = etl.run_silver_and_gold_pipeline(
            raw_frn_dir=raw_frn,
            manifest_sha256=manifest_sha,
            hero_sku_count=args.hero_skus,
        )

        args.profile_out.parent.mkdir(parents=True, exist_ok=True)
        args.profile_out.write_text(
            json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8"
        )

        is_valid, length, tip = db.verify_ledger_chain()
        if not is_valid:
            print(f"[ERROR] Cryptographic ledger invalid: {tip}")
            return 1

        print(f"\n[SUCCESS] Empirical calibration profile saved to {args.profile_out}")
        print(f"  Hero SKUs selected         : {len(profile.sku_ids)}")
        print(
            f"  JD raw / 1P clean / quar.  : {profile.jd_orders_raw:,} / "
            f"{profile.jd_orders_principal_clean:,} / {profile.jd_orders_quarantined:,}"
        )
        print(f"  JD campaign days           : {profile.jd_campaign_days}")
        print(
            f"  Empirical fallback ratio   : {profile.empirical_fallback_rate:.4f} "
            f"-> Beta({profile.fallback_beta_alpha:.2f}, {profile.fallback_beta_beta:.2f})"
        )
        print(f"  ASC 606 dispatch rate      : {profile.asc606_dispatch_rate:.4%}")
        print(f"  FRN-50K stockout rate      : {profile.empirical_stockout_rate:.4%}")
        print(f"  Tobit EM uplift (Gauss)    : {profile.tobit_uncensored_uplift_ratio:.4f}x")
        print(f"  Tobit EM uplift (log1p LN) : {profile.tobit_lognormal_uplift_ratio:.4f}x")
        print(f"  SHA-256 Ledger Verified    : {is_valid} (len={length}, tip={tip[:16]}...)")
        print("======================================================================")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
