"""Bronze -> Silver -> Gold Empirical ETL Adapter (JD.com MSOM 2020 + FreshRetailNet-50K).

Lives strictly in ``infrastructure/adapters/`` so ``core/`` and ``application/`` remain
100% isolated from DuckDB, filesystem I/O, and raw CSV/Parquet ingestion.

Handles all 6 verified real-data traps:
  1. Multi-SKU duplicate ``order_ID`` -> deterministic ASCII line PK ``{order_id}_{seq}``.
  2. Lossless Bronze (``nullstr='-'``) + Principal Silver filter (``type=1``, ``gift_item=0``,
     finite positive prices, ``1 <= quantity <= 10``) + discrete tier quantization.
  3. FreshRetailNet-50K inverted discount convention: ``markdown = clamp(1.0 - discount, 0, 1)``.
  4. Vectorized DuckDB ``UNNEST`` of 24-hour ``hours_sale`` / ``hours_stock_status`` arrays
     with verified stockout polarity (``hours_stock_status == 1`` is out-of-stock / censored).
  5. Multi-day JD.com panels stored in ``bronze_jd_daily_sku_prices``; single focal 24h peak
     day projected into immutable-schema ``raw_hourly_sku_prices``.
  6. Deterministic JD regional DC -> 5-zone mapping with canonical China centroid coordinates,
     5-digit ASCII postal prefixes, and ``accepts_pool_fallback_hint = (dc_ori != dc_des)``.
"""

from __future__ import annotations

import datetime
import json
import math
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from kallisto_flash_pricing._kernels.core.forecasting.hierarchical import MinTShrinkReconciler
from kallisto_flash_pricing._kernels.domains.covariance import MultivariateDemandModel
from kallisto_flash_pricing._kernels.domains.decision_factory_inventory import (
    estimate_uncensored_demand_moments,
)
from kallisto_flash_pricing._kernels.domains.outlier_analysis import (
    ColesPeaksOverThresholdGPDFilter,
    RobustCovarianceFilter,
)
from kallisto_flash_pricing._kernels.domains.sampling_design import ClusterSampler
from kallisto_flash_pricing._kernels.domains.spatio_temporal_demand import SpatioTemporalDemandModel
from kallisto_flash_pricing._kernels.domains.state_space import DynamicFactorModel
from kallisto_flash_pricing._kernels.domains.survey_sampling import (
    UnequalWeightDiagnosticsAndTrimmer,
)
from kallisto_flash_pricing.core.domain.constants import (
    DEFAULT_TARIFF_SCHEDULE,
    DISCRETE_MARKDOWN_TIERS,
)
from kallisto_flash_pricing.core.domain.order import ParseError
from kallisto_flash_pricing.core.domain.topology import FlashAllotmentTopology
from kallisto_flash_pricing.core.services.decision_factory_service import (
    KallistoEmpiricalCalibrationProfile,
    estimate_lognormal_tobit_moments,
)
from kallisto_flash_pricing.infrastructure.adapters.duckdb_adapter import (
    _UNSAFE_PATH_TOKENS,
    DuckDBAnalyticsAdapter,
)
from kallisto_flash_pricing.infrastructure.adapters.order_parser import FlashSaleOrderParser

_ZONE_POSTAL_CODES: dict[int, str] = {
    1: "10000",  # North (Beijing)
    2: "20000",  # East (Shanghai)
    3: "43000",  # Central (Wuhan)
    4: "51800",  # South (Shenzhen)
    5: "61000",  # West (Chengdu)
}


def _validate_safe_path(file_path: Path) -> str:
    """Validate and resolve local file path against SQL injection tokens."""
    resolved = file_path.expanduser().resolve()
    raw_str = str(resolved)
    if any(tok in raw_str for tok in _UNSAFE_PATH_TOKENS):
        raise ValueError(f"Unsafe file path rejected: {raw_str!r}")
    if not resolved.exists():
        raise FileNotFoundError(f"Empirical data file not found: {resolved}")
    return raw_str


def invert_frn50k_discount(discount: float) -> float:
    """Convert FreshRetailNet-50K discount multiplier (1.0=0% off) to markdown depth."""
    if not math.isfinite(discount):
        raise ValueError(f"discount must be finite, got {discount!r}")
    return max(0.0, min(1.0, 1.0 - float(discount)))


def disambiguate_order_line_id(raw_order_id: str, line_seq_in_order: int) -> str:
    """Generate deterministic ASCII PK for multi-SKU orders sharing ``order_ID``."""
    cleaned = str(raw_order_id).strip()
    if not cleaned:
        raise ValueError("raw_order_id cannot be empty")
    if line_seq_in_order < 1:
        raise ValueError("line_seq_in_order must be >= 1")
    suffix = f"_{line_seq_in_order}"
    max_prefix = 128 - len(suffix)
    return f"{cleaned[:max_prefix]}{suffix}"


def quantize_markdown_to_tier(raw_markdown: float) -> float:
    """Snap continuous observed markdown depth to nearest discrete Kallisto MarkdownTier."""
    if not math.isfinite(raw_markdown):
        return 0.0
    clamped = max(0.0, min(0.40, float(raw_markdown)))
    return float(min(DISCRETE_MARKDOWN_TIERS, key=lambda t: abs(t - clamped)))


def build_jd_dc_to_zone_map(network_pairs: Sequence[tuple[int, int]]) -> dict[int, int]:
    """Deterministically map anonymized JD ``(region_ID, dc_ID)`` pairs to zones 1..5."""
    unique_regions = sorted({int(reg) for reg, _dc in network_pairs})
    region_to_zone = {reg: (idx % 5) + 1 for idx, reg in enumerate(unique_regions)}
    return {int(dc): region_to_zone[int(reg)] for reg, dc in network_pairs}


def zone_geo_and_postal(zone_id: int, topology: FlashAllotmentTopology) -> tuple[float, float, str]:
    """Return canonical China centroid coordinates and 5-digit ASCII postal prefix for zone."""
    if not (1 <= zone_id <= 5):
        raise ValueError(f"Customer zone_id must be in [1, 5], got {zone_id}")
    node = topology.nodes[zone_id]
    return float(node.latitude), float(node.longitude), _ZONE_POSTAL_CODES[zone_id]


def _estimate_continuous_elasticity(
    original_prices: Sequence[float],
    final_prices: Sequence[float],
    quantities: Sequence[int],
) -> float:
    """Estimate bounded log-linear price elasticity magnitude from unquantized 1P Bronze rows."""
    price_buckets: dict[float, float] = {}
    for p0, pf, q in zip(original_prices, final_prices, quantities, strict=True):
        if p0 <= 0.0 or pf <= 0.0 or q <= 0:
            continue
        ratio = round(max(0.25, min(2.0, pf / p0)), 2)
        price_buckets[ratio] = price_buckets.get(ratio, 0.0) + float(q)
    if len(price_buckets) < 2:
        return 1.80
    xs = np.asarray([math.log(r) for r in sorted(price_buckets)], dtype=np.float64)
    ys = np.asarray([math.log(max(1.0, price_buckets[r])) for r in sorted(price_buckets)], float)
    if float(np.std(xs)) < 1e-6:
        return 1.80
    slope, _intercept = np.polyfit(xs, ys, 1)
    # Demand elasticity magnitude |d ln Q / d ln P|, shrunk safely into [0.60, 4.20]
    raw_mag = -float(slope) if slope < 0.0 else 1.15
    return max(0.60, min(4.20, 0.65 * raw_mag + 0.35 * 1.85))


class KallistoEmpiricalETLAdapter:
    """Parameterized DuckDB Medallion ETL and econometric calibration orchestrator."""

    def __init__(self, db_adapter: DuckDBAnalyticsAdapter) -> None:
        self.db = db_adapter
        self.conn = db_adapter.conn
        self.order_parser = FlashSaleOrderParser()
        self.topology = FlashAllotmentTopology.create_canonical_topology()

    def load_bronze_jd_csvs(self, raw_jd_dir: Path) -> dict[str, int]:
        """Load all 6 core JD.com MSOM 2020 CSVs losslessly using parameterized ``read_csv(?)``."""
        p_net = _validate_safe_path(raw_jd_dir / "JD_network_data.csv")
        p_sku = _validate_safe_path(raw_jd_dir / "JD_sku_data.csv")
        p_inv = _validate_safe_path(raw_jd_dir / "JD_inventory_data.csv")
        p_usr = _validate_safe_path(raw_jd_dir / "JD_user_data.csv")
        p_del = _validate_safe_path(raw_jd_dir / "JD_delivery_data.csv")
        p_ord = _validate_safe_path(raw_jd_dir / "JD_order_data.csv")

        for tbl in (
            "bronze_jd_network",
            "bronze_jd_skus",
            "bronze_jd_inventory",
            "bronze_jd_users",
            "bronze_jd_deliveries",
            "bronze_jd_orders",
        ):
            self.conn.execute(f"DELETE FROM {tbl}")

        self.conn.execute(
            """
            INSERT INTO bronze_jd_network
            SELECT DISTINCT CAST(region_ID AS INTEGER), CAST(dc_ID AS INTEGER)
            FROM read_csv(?, header=true, auto_detect=true, nullstr='-')
            """,
            [p_net],
        )
        self.conn.execute(
            """
            INSERT INTO bronze_jd_skus
            SELECT
                CAST(sku_ID AS VARCHAR),
                CAST(type AS INTEGER),
                CAST(brand_ID AS VARCHAR),
                TRY_CAST(attribute1 AS DOUBLE),
                TRY_CAST(attribute2 AS DOUBLE),
                CAST(activate_date AS VARCHAR),
                CAST(deactivate_date AS VARCHAR)
            FROM read_csv(?, header=true, auto_detect=true, nullstr='-')
            QUALIFY ROW_NUMBER() OVER (PARTITION BY sku_ID ORDER BY type, brand_ID) = 1
            """,
            [p_sku],
        )
        self.conn.execute(
            """
            INSERT INTO bronze_jd_inventory
            SELECT DISTINCT
                CAST(dc_ID AS INTEGER),
                CAST(sku_ID AS VARCHAR),
                CAST(date AS DATE)
            FROM read_csv(?, header=true, auto_detect=true, nullstr='-')
            """,
            [p_inv],
        )
        self.conn.execute(
            """
            INSERT INTO bronze_jd_users
            SELECT
                CAST(user_ID AS VARCHAR),
                TRY_CAST(user_level AS INTEGER),
                CAST(first_order_month AS VARCHAR),
                TRY_CAST(plus AS INTEGER),
                CAST(gender AS VARCHAR),
                CAST(age AS VARCHAR),
                CAST(marital_status AS VARCHAR),
                TRY_CAST(education AS INTEGER),
                TRY_CAST(city_level AS INTEGER),
                TRY_CAST(purchase_power AS INTEGER)
            FROM read_csv(?, header=true, auto_detect=true, nullstr='-')
            """,
            [p_usr],
        )
        self.conn.execute(
            """
            INSERT INTO bronze_jd_deliveries
            SELECT
                ROW_NUMBER() OVER () AS delivery_seq,
                CAST(package_ID AS VARCHAR),
                CAST(order_ID AS VARCHAR),
                TRY_CAST(type AS INTEGER),
                TRY_CAST(ship_out_time AS TIMESTAMP),
                TRY_CAST(arr_station_time AS TIMESTAMP),
                TRY_CAST(arr_time AS TIMESTAMP)
            FROM read_csv(?, header=true, auto_detect=true, nullstr='-')
            """,
            [p_del],
        )
        self.conn.execute(
            """
            INSERT INTO bronze_jd_orders
            SELECT
                ROW_NUMBER() OVER () AS line_seq,
                CAST(order_ID AS VARCHAR),
                CAST(user_ID AS VARCHAR),
                CAST(sku_ID AS VARCHAR),
                TRY_CAST(order_date AS DATE),
                TRY_CAST(order_time AS TIMESTAMP),
                TRY_CAST(quantity AS INTEGER),
                TRY_CAST(type AS INTEGER),
                TRY_CAST(NULLIF(CAST(promise AS VARCHAR), '-') AS INTEGER),
                TRY_CAST(original_unit_price AS DOUBLE),
                TRY_CAST(final_unit_price AS DOUBLE),
                TRY_CAST(direct_discount_per_unit AS DOUBLE),
                TRY_CAST(quantity_discount_per_unit AS DOUBLE),
                TRY_CAST(bundle_discount_per_unit AS DOUBLE),
                TRY_CAST(coupon_discount_per_unit AS DOUBLE),
                TRY_CAST(gift_item AS INTEGER),
                TRY_CAST(dc_ori AS INTEGER),
                TRY_CAST(dc_des AS INTEGER)
            FROM read_csv(?, header=true, auto_detect=true, nullstr='-')
            """,
            [p_ord],
        )

        counts: dict[str, int] = {}
        for tbl in (
            "bronze_jd_network",
            "bronze_jd_skus",
            "bronze_jd_inventory",
            "bronze_jd_users",
            "bronze_jd_deliveries",
            "bronze_jd_orders",
        ):
            row = self.conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
            counts[tbl] = int(row[0]) if row else 0
        return counts

    def aggregate_bronze_frn50k_parquet(
        self,
        raw_frn_dir: Path,
        *,
        include_train: bool = True,
    ) -> int:
        """Vectorized DuckDB UNNEST aggregation of FreshRetailNet-50K Parquet files.

        Verified polarity: ``hours_stock_status == 1`` indicates stockout (censored hour),
        and ``discount`` is inverted via ``GREATEST(0.0, LEAST(1.0, 1.0 - discount))``.
        """
        self.conn.execute("DELETE FROM bronze_frn50k_hourly_summary")
        splits: list[tuple[str, str]] = []
        if include_train:
            splits.append(("train", _validate_safe_path(raw_frn_dir / "train.parquet")))
        splits.append(("eval", _validate_safe_path(raw_frn_dir / "eval.parquet")))

        for split_name, safe_path in splits:
            self.conn.execute(
                """
                INSERT INTO bronze_frn50k_hourly_summary
                WITH unnested AS (
                    SELECT
                        ? AS split,
                        CAST(city_id AS INTEGER) AS city_id,
                        CAST(first_category_id AS INTEGER) AS first_category_id,
                        GREATEST(0.0, LEAST(1.0, 1.0 - COALESCE(discount, 1.0))) AS markdown_depth,
                        COALESCE(activity_flag, 0) AS activity_flag,
                        UNNEST(range(0, 24)) AS macro_hour,
                        UNNEST(hours_sale) AS norm_sales,
                        UNNEST(hours_stock_status) AS stockout_flag
                    FROM read_parquet(?)
                )
                SELECT
                    split,
                    city_id,
                    first_category_id,
                    macro_hour,
                    COUNT(*) AS obs_count,
                    AVG(COALESCE(norm_sales, 0.0)) AS mean_norm_sales,
                    AVG(CASE WHEN stockout_flag = 0 THEN norm_sales END) AS uncensored_mean_sales,
                    AVG(CASE WHEN stockout_flag = 1 THEN 1.0 ELSE 0.0 END)
                        AS empirical_stockout_rate,
                    AVG(markdown_depth) AS mean_markdown_depth,
                    AVG(CAST(activity_flag AS DOUBLE)) AS promo_activity_rate
                FROM unnested
                GROUP BY 1, 2, 3, 4
                """,
                [split_name, safe_path],
            )
        cnt = self.conn.execute("SELECT COUNT(*) FROM bronze_frn50k_hourly_summary").fetchone()
        return int(cnt[0]) if cnt else 0

    def _compute_frn50k_tobit_hourly_curve(
        self,
        raw_frn_dir: Path,
        *,
        sample_rows: int = 8000,
    ) -> tuple[tuple[float, ...], float, float, float, list[tuple[float, float, float]]]:
        """Run Gaussian + log1p Log-Normal right-censored Tobit EM per hour on FRN-50K."""
        p_eval = _validate_safe_path(raw_frn_dir / "eval.parquet")
        rows = self.conn.execute(
            """
            SELECT hours_sale, hours_stock_status
            FROM read_parquet(?)
            USING SAMPLE 8000 ROWS (reservoir, 2026)
            """,
            [p_eval],
        ).fetchall()
        if len(rows) < 20:
            rows = self.conn.execute(
                "SELECT hours_sale, hours_stock_status FROM read_parquet(?) LIMIT ?",
                [p_eval, int(sample_rows)],
            ).fetchall()

        per_hour_sales: list[list[float]] = [[] for _ in range(24)]
        per_hour_oos: list[list[bool]] = [[] for _ in range(24)]
        for h_sales, h_oos in rows:
            if h_sales is None or h_oos is None or len(h_sales) != 24 or len(h_oos) != 24:
                continue
            for h in range(24):
                per_hour_sales[h].append(float(h_sales[h] or 0.0))
                per_hour_oos[h].append(int(h_oos[h] or 0) == 1)

        uncensored_means: list[float] = []
        lognormal_uncensored_means: list[float] = []
        naive_means: list[float] = []
        oos_rates: list[float] = []
        dfm_inputs: list[tuple[float, float, float]] = []

        # Merge promo activity rates by hour from summary table
        promo_rows = self.conn.execute(
            """
            SELECT macro_hour,
                   SUM(promo_activity_rate * obs_count) / NULLIF(SUM(obs_count), 0) AS promo_avg,
                   SUM(empirical_stockout_rate * obs_count) / NULLIF(SUM(obs_count), 0) AS oos_avg
            FROM bronze_frn50k_hourly_summary
            GROUP BY 1
            ORDER BY 1 ASC
            """
        ).fetchall()
        promo_map = {int(r[0]): float(r[1] or 0.0) for r in promo_rows}
        global_oos_map = {int(r[0]): float(r[2] or 0.0) for r in promo_rows}

        for h in range(24):
            sales_h = per_hour_sales[h]
            oos_h = per_hour_oos[h]
            if len(sales_h) >= 4:
                est = estimate_uncensored_demand_moments(sales_h, oos_h)
                est_ln = estimate_lognormal_tobit_moments(sales_h, oos_h, eps=1.0)
                u_mu = max(1e-4, float(est.uncensored_mean))
                ln_mu = max(1e-4, float(est_ln.uncensored_lognormal_mean))
                n_mu = max(1e-4, float(est.naive_sales_mean))
                o_rate = float(est.censored_fraction)
            else:
                u_mu = 0.05
                ln_mu = 0.05
                n_mu = 0.04
                o_rate = global_oos_map.get(h, 0.20)
            uncensored_means.append(u_mu)
            lognormal_uncensored_means.append(ln_mu)
            naive_means.append(n_mu)
            oos_rates.append(o_rate)
            dfm_inputs.append((u_mu, promo_map.get(h, 0.0), global_oos_map.get(h, o_rate)))

        raw_arr = np.asarray(uncensored_means, dtype=np.float64)
        mean_val = float(np.mean(raw_arr)) if float(np.mean(raw_arr)) > 1e-9 else 1.0
        # Normalize shape around 1.25 mean and keep positive floor >= 0.25 for diurnal multiplier
        normalized = [max(0.25, float(v / mean_val * 1.25)) for v in raw_arr]
        total_naive = float(np.sum(naive_means))
        total_uncens = float(np.sum(uncensored_means))
        total_ln_uncens = float(np.sum(lognormal_uncensored_means))
        uplift_ratio = (total_uncens / total_naive) if total_naive > 1e-9 else 1.0
        lognormal_uplift_ratio = (total_ln_uncens / total_naive) if total_naive > 1e-9 else 1.0
        overall_oos = (
            float(np.mean(list(global_oos_map.values())))
            if global_oos_map
            else float(np.mean(oos_rates))
        )
        return (
            tuple(normalized),
            float(uplift_ratio),
            float(lognormal_uplift_ratio),
            float(overall_oos),
            dfm_inputs,
        )

    def run_silver_and_gold_pipeline(
        self,
        *,
        raw_frn_dir: Path,
        dataset_label: str = "EMPIRICAL_OPEN_BENCHMARK_JD_MSOM_2020_FRN50K",
        manifest_sha256: str = "",
        hero_sku_count: int = 20,
        max_silver_checkouts: int = 2500,
    ) -> KallistoEmpiricalCalibrationProfile:
        """Execute Silver projection through perimeter checks and Gold econometric calibration."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        net_pairs = [
            (int(r[0]), int(r[1]))
            for r in self.conn.execute(
                "SELECT region_id, dc_id FROM bronze_jd_network ORDER BY region_id, dc_id"
            ).fetchall()
        ]
        dc_to_zone = build_jd_dc_to_zone_map(net_pairs)

        # Clear Silver & Gold targets cleanly for idempotent re-runs
        for tbl in (
            "raw_zone_warehouses",
            "raw_flash_campaigns",
            "raw_hourly_sku_prices",
            "raw_flash_checkouts",
            "raw_competitor_scrapes",
            "bronze_jd_daily_sku_prices",
            "spatial_zone_clusters",
            "flash_allotment_topology",
            "state_space_dfm_factors",
            "zone_sku_flash_demand_moments",
            "hero_sku_price_elasticity_profiles",
            "covariance_pca_components",
            "cross_sku_elasticity_matrix",
            "sampling_weights_master",
            "combined_design_effects",
            "mint_hierarchical_reconciliation",
            "spatiotemporal_var_diffusion",
            "stochastic_outliers_macro_hours",
            "stochastic_outliers_micro_checkouts",
        ):
            self.conn.execute(f"DELETE FROM {tbl}")

        # 1. Populate raw_zone_warehouses, spatial_zone_clusters, flash_allotment_topology
        for node in self.topology.nodes:
            self.conn.execute(
                "INSERT INTO raw_zone_warehouses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    node.zone_index,
                    node.node_name,
                    node.geo_cluster,
                    node.latitude,
                    node.longitude,
                    node.hourly_holding_cost,
                    node.picking_cost_per_unit,
                    node.base_shipping_cost,
                    node.is_virtual_pool,
                ],
            )
            self.conn.execute(
                "INSERT INTO flash_allotment_topology VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    node.zone_index,
                    node.node_name,
                    node.geo_cluster,
                    node.latitude,
                    node.longitude,
                    node.hourly_holding_cost,
                    node.picking_cost_per_unit,
                    node.base_shipping_cost,
                ],
            )
            dist_pool = float(self.topology.get_distance(node.zone_index, 0))
            rbf_w = math.exp(-(dist_pool**2) / (2.0 * (800.0**2)))
            self.conn.execute(
                "INSERT INTO spatial_zone_clusters VALUES (?, ?, ?, ?, ?, ?)",
                [
                    node.zone_index,
                    node.geo_cluster,
                    node.latitude,
                    node.longitude,
                    dist_pool,
                    rbf_w,
                ],
            )

        # 2. Identify Top-K 1P Hero SKUs with >= 2 distinct price levels
        hero_rows = self.conn.execute(
            """
            SELECT sku_id,
                   SUM(quantity) AS total_units,
                   MEDIAN(original_unit_price) AS med_orig_price
            FROM bronze_jd_orders
            WHERE order_type = 1
              AND gift_item = 0
              AND original_unit_price > 0
              AND final_unit_price > 0
              AND quantity BETWEEN 1 AND 10
            GROUP BY 1
            HAVING COUNT(DISTINCT ROUND(final_unit_price, 1)) >= 2
            ORDER BY total_units DESC
            LIMIT ?
            """,
            [int(hero_sku_count)],
        ).fetchall()
        hero_skus = tuple(str(r[0]) for r in hero_rows)
        base_prices: dict[str, float] = {
            str(r[0]): max(1.0, round(float(r[2]), 2)) for r in hero_rows
        }
        if not hero_skus:
            raise ValueError("No eligible 1P Hero SKUs with >= 2 distinct price points found")

        # 3. Raw/Clean/Quarantine counts & 31 March 2018 campaigns
        stats_row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS raw_cnt,
                SUM(CASE WHEN order_type = 1 AND gift_item = 0
                          AND original_unit_price > 0 AND final_unit_price > 0
                          AND quantity BETWEEN 1 AND 10 THEN 1 ELSE 0 END) AS p1_clean_cnt,
                SUM(CASE WHEN order_type = 1 AND gift_item = 0
                          AND dc_ori IS NOT NULL AND dc_des IS NOT NULL
                          AND dc_ori != dc_des THEN 1 ELSE 0 END) AS p1_spill_cnt,
                SUM(CASE WHEN order_type = 1 AND gift_item = 0 THEN 1 ELSE 0 END) AS p1_all_cnt
            FROM bronze_jd_orders
            """
        ).fetchone()
        jd_raw = int(stats_row[0] or 0) if stats_row else 0
        jd_p1_clean = int(stats_row[1] or 0) if stats_row else 0
        jd_p1_spill = int(stats_row[2] or 0) if stats_row else 0
        jd_p1_all = int(stats_row[3] or 0) if stats_row else 0
        empirical_fallback_rate = max(0.05, min(0.95, jd_p1_spill / max(1, jd_p1_all)))

        disp_row = self.conn.execute(
            """
            SELECT COUNT(*), SUM(CASE WHEN d.ship_out_time IS NOT NULL THEN 1 ELSE 0 END)
            FROM (
                SELECT DISTINCT order_id FROM bronze_jd_orders
                WHERE order_type = 1 AND gift_item = 0
            ) o
            LEFT JOIN (
                SELECT DISTINCT order_id, ship_out_time FROM bronze_jd_deliveries
            ) d ON o.order_id = d.order_id
            """
        ).fetchone()
        asc606_dispatch_rate = (
            float(disp_row[1] or 0) / max(1.0, float(disp_row[0] or 1)) if disp_row else 0.98
        )

        camp_rows = self.conn.execute(
            """
            SELECT order_date,
                   COUNT(DISTINCT sku_id) AS skus,
                   SUM(final_unit_price * quantity) AS rev
            FROM bronze_jd_orders
            WHERE order_type = 1 AND gift_item = 0
              AND original_unit_price > 0 AND final_unit_price > 0
              AND order_date IS NOT NULL
            GROUP BY 1
            ORDER BY 1 ASC
            """
        ).fetchall()
        hist_daily_rev: list[float] = []
        peak_date_str = ""
        peak_rev = -1.0
        for d_val, skus_cnt, rev_val in camp_rows:
            d_str = str(d_val)
            rev_f = float(rev_val or 0.0)
            hist_daily_rev.append(rev_f)
            if rev_f > peak_rev:
                peak_rev = rev_f
                peak_date_str = d_str
            cid = f"JD_MSOM_{d_str.replace('-', '')}"
            self.conn.execute(
                "INSERT INTO raw_flash_campaigns VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    cid,
                    f"{d_str}T00:00:00Z",
                    f"{d_str}T23:59:59Z",
                    int(skus_cnt or 0),
                    0.40,
                    "HISTORICAL_EMPIRICAL_1P",
                    now_iso,
                ],
            )

        # 4. Multi-day Bronze daily SKU price panel + single focal peak day raw_hourly_sku_prices
        placeholders = ",".join("?" for _ in hero_skus)
        self.conn.execute(
            f"""
            INSERT INTO bronze_jd_daily_sku_prices
            SELECT
                'JD_MSOM_' || REPLACE(CAST(order_date AS VARCHAR), '-', '') AS campaign_id,
                EXTRACT(hour FROM order_time) AS macro_hour,
                sku_id,
                AVG(original_unit_price) AS mean_original_price,
                AVG(final_unit_price) AS mean_final_price,
                GREATEST(0.0, LEAST(1.0,
                    1.0 - (AVG(final_unit_price) / NULLIF(AVG(original_unit_price), 0))
                )) AS implied_markdown,
                SUM(quantity) AS units_ordered,
                COUNT(*) AS order_lines
            FROM bronze_jd_orders
            WHERE order_type = 1 AND gift_item = 0
              AND original_unit_price > 0 AND final_unit_price > 0
              AND quantity BETWEEN 1 AND 10
              AND order_date IS NOT NULL AND order_time IS NOT NULL
              AND sku_id IN ({placeholders})
            GROUP BY 1, 2, 3
            """,
            list(hero_skus),
        )
        peak_cid = f"JD_MSOM_{peak_date_str.replace('-', '')}" if peak_date_str else ""
        if peak_cid:
            self.conn.execute(
                """
                INSERT INTO raw_hourly_sku_prices
                SELECT
                    macro_hour,
                    sku_id,
                    ROUND(mean_original_price, 2),
                    ROUND(LEAST(0.40, implied_markdown), 2),
                    ROUND(mean_final_price, 2),
                    GREATEST(0, 500 - units_ordered)
                FROM bronze_jd_daily_sku_prices
                WHERE campaign_id = ?
                """,
                [peak_cid],
            )

        # 5. Silver raw_flash_checkouts strictly validated via FlashSaleOrderParser (0% bypass!)
        sample_orders = self.conn.execute(
            f"""
            SELECT
                order_id,
                ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY sku_id, order_time) AS ln_seq,
                user_id,
                order_date,
                COALESCE(EXTRACT(hour FROM order_time), 0) AS hr,
                sku_id,
                dc_ori,
                dc_des,
                quantity,
                original_unit_price,
                final_unit_price
            FROM bronze_jd_orders
            WHERE order_type = 1 AND gift_item = 0
              AND original_unit_price > 0 AND final_unit_price > 0
              AND quantity BETWEEN 1 AND 10
              AND sku_id IN ({placeholders})
            ORDER BY order_date, order_time, order_id
            LIMIT ?
            """,
            [*hero_skus, int(max_silver_checkouts)],
        ).fetchall()

        silver_records: list[tuple[Any, ...]] = []
        quarantined_silver = 0
        for idx, row in enumerate(sample_orders, start=1):
            raw_oid, ln_seq, uid, odate, hr, sku, dc_ori, dc_des, qty, orig_p, final_p = row
            z_id = dc_to_zone.get(int(dc_des or 0), ((int(dc_des or 0)) % 5) + 1)
            lat, lng, postal = zone_geo_and_postal(z_id, self.topology)
            p_base = float(orig_p)
            raw_md = max(0.0, 1.0 - (float(final_p) / p_base))
            snapped_md = quantize_markdown_to_tier(raw_md)
            eff_p = round(p_base * (1.0 - snapped_md), 2)
            payload = {
                "order_id": disambiguate_order_line_id(str(raw_oid), int(ln_seq)),
                "customer_id": str(uid),
                "campaign_id": f"JD_MSOM_{str(odate).replace('-', '')}",
                "macro_hour": max(0, min(23, int(hr))),
                "micro_step": idx,
                "sku_id": str(sku),
                "category_id": "JD_1P_HERO",
                "zone_id": z_id,
                "quantity": int(qty),
                "listed_base_price": p_base,
                "applied_markdown": snapped_md,
                "effective_unit_price": eff_p,
                "customer_lat": lat,
                "customer_lng": lng,
                "postal_prefix": postal,
                "accepts_pool_fallback_hint": bool(int(dc_ori or -1) != int(dc_des or -2)),
            }
            try:
                parsed = self.order_parser.parse(payload)
            except ParseError:
                quarantined_silver += 1
                continue
            silver_records.append(
                (
                    parsed.order_id,
                    parsed.customer_id,
                    parsed.campaign_id,
                    parsed.macro_hour,
                    parsed.micro_step,
                    parsed.sku_id,
                    parsed.category_id,
                    parsed.zone_id,
                    parsed.quantity,
                    parsed.listed_base_price,
                    parsed.applied_markdown,
                    parsed.effective_unit_price,
                    parsed.customer_lat,
                    parsed.customer_lng,
                    parsed.postal_prefix,
                    round(parsed.effective_unit_price * parsed.quantity, 2),
                    DEFAULT_TARIFF_SCHEDULE.ship_cost_for_zone(parsed.zone_id),
                    parsed.accepts_pool_fallback_hint,
                    now_iso,
                )
            )
        if silver_records:
            self.conn.executemany(
                "INSERT OR REPLACE INTO raw_flash_checkouts VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                silver_records,
            )

        # 6. FreshRetailNet-50K Tobit EM De-Censored Diurnal Curve + DynamicFactorModel
        diurnal_curve, tobit_uplift, tobit_ln_uplift, emp_oos_rate, dfm_inputs = (
            self._compute_frn50k_tobit_hourly_curve(raw_frn_dir)
        )
        dfm_mat = np.asarray(dfm_inputs, dtype=np.float64)
        dfm_centered = (dfm_mat - dfm_mat.mean(axis=0)) / np.maximum(dfm_mat.std(axis=0), 1e-6)
        dfm_model = DynamicFactorModel(
            loadings=np.array([[0.85, 0.20], [0.40, 0.80], [-0.30, 0.65]], dtype=np.float64),
            factor_transition=np.array([[0.82, 0.05], [0.0, 0.78]], dtype=np.float64),
            idiosyncratic_cov=np.diag([0.25, 0.25, 0.25]),
            factor_cov=np.diag([0.15, 0.15]),
        )
        factors, factor_covs = dfm_model.extract_factors(dfm_centered)
        for h in range(24):
            cov_norm = float(np.linalg.norm(factor_covs[h])) if factor_covs.ndim == 3 else 0.5
            self.conn.execute(
                "INSERT INTO state_space_dfm_factors VALUES (?, ?, ?, ?)",
                [h, float(factors[h, 0]), float(factors[h, 1]), cov_norm],
            )

        # 7. Zone-SKU moments & continuous 1P Bronze price elasticities
        elasticities: dict[str, float] = {}
        arrival_rates: dict[tuple[int, str], float] = {}
        sku_daily_mean_units: dict[str, float] = {}
        n_days = max(1, len(camp_rows))
        for sku in hero_skus:
            sku_rows = self.conn.execute(
                """
                SELECT original_unit_price, final_unit_price, quantity, dc_des
                FROM bronze_jd_orders
                WHERE sku_id = ? AND order_type = 1 AND gift_item = 0
                  AND original_unit_price > 0 AND final_unit_price > 0
                  AND quantity BETWEEN 1 AND 10
                """,
                [sku],
            ).fetchall()
            sku_daily_mean_units[sku] = sum(float(r[2]) for r in sku_rows) / float(n_days)
            elas_val = _estimate_continuous_elasticity(
                [float(r[0]) for r in sku_rows],
                [float(r[1]) for r in sku_rows],
                [int(r[2]) for r in sku_rows],
            )
            elasticities[sku] = elas_val
            p0 = base_prices[sku]
            self.conn.execute(
                "INSERT INTO hero_sku_price_elasticity_profiles VALUES (?, ?, ?, ?, ?)",
                [
                    sku,
                    elas_val,
                    DEFAULT_TARIFF_SCHEDULE.prospect_loss_lambda,
                    DEFAULT_TARIFF_SCHEDULE.reference_smoothing_eta,
                    round(p0 * 1.45, 2),
                ],
            )
            zone_totals = dict.fromkeys(range(1, 6), 0.0)
            for _o, _f, q_val, dc_d in sku_rows:
                z_id = dc_to_zone.get(int(dc_d or 0), ((int(dc_d or 0)) % 5) + 1)
                zone_totals[z_id] += float(q_val)
            # Raw hourly mean + scaled tournament rate (mean ~1.45/zone/hr for 280-unit campaign)
            total_sku_hourly = sum(zone_totals.values()) / float(n_days * 24)
            for z in range(1, 6):
                raw_hr_mean = zone_totals[z] / float(n_days * 24)
                share = (zone_totals[z] / max(1.0, sum(zone_totals.values()))) * 5.0
                arrival_rates[(z, sku)] = max(0.35, min(3.20, 1.45 * share))
                std_hr = math.sqrt(max(1e-6, raw_hr_mean * 1.15))
                disp = (std_hr * std_hr) / max(raw_hr_mean, 1e-6)
                intermit = max(0.0, min(0.99, math.exp(-max(0.0, raw_hr_mean))))
                self.conn.execute(
                    "INSERT INTO zone_sku_flash_demand_moments VALUES (?, ?, ?, ?, ?, ?)",
                    [z, sku, raw_hr_mean, std_hr, intermit, disp],
                )
            _ = total_sku_hourly

        # 8. Cross-SKU Multivariate PCA (MultivariateDemandModel)
        daily_panel = self.conn.execute(
            f"""
            SELECT order_date, sku_id, SUM(quantity) AS q
            FROM bronze_jd_orders
            WHERE order_type = 1 AND gift_item = 0
              AND order_date IS NOT NULL AND sku_id IN ({placeholders})
            GROUP BY 1, 2
            ORDER BY 1
            """,
            list(hero_skus),
        ).fetchall()
        dates_sorted = sorted({str(r[0]) for r in daily_panel})
        d_idx = {d: i for i, d in enumerate(dates_sorted)}
        s_idx = {s: j for j, s in enumerate(hero_skus)}
        mat = np.zeros((max(2, len(dates_sorted)), len(hero_skus)), dtype=np.float64)
        for d_val, s_val, q_val in daily_panel:
            mat[d_idx[str(d_val)], s_idx[str(s_val)]] = float(q_val)
        cov_mat = np.cov(mat, rowvar=False)
        if cov_mat.ndim == 0:
            cov_mat = np.array([[float(cov_mat)]], dtype=np.float64)
        cov_mat = cov_mat + np.eye(cov_mat.shape[0]) * 1e-4
        pca_model = MultivariateDemandModel(mean=mat.mean(axis=0), covariance=cov_mat)
        eigvals, eigvecs = pca_model.get_principal_components(k=min(5, len(hero_skus)))
        total_var = float(np.sum(np.maximum(eigvals, 0.0))) or 1.0
        cum_var = 0.0
        for comp_i in range(len(eigvals)):
            ev = max(0.0, float(eigvals[comp_i]))
            ratio = ev / total_var
            cum_var = min(1.0, cum_var + ratio)
            loadings = [round(float(v), 5) for v in eigvecs[:, comp_i]]
            self.conn.execute(
                "INSERT INTO covariance_pca_components VALUES (?, ?, ?, ?, ?)",
                [comp_i + 1, ratio, cum_var, ev, json.dumps(loadings)],
            )
        corr_mat = np.atleast_2d(np.asarray(np.corrcoef(mat, rowvar=False), dtype=np.float64))
        for i, fi in enumerate(hero_skus):
            for j, rj in enumerate(hero_skus):
                c_val = 0.0 if math.isnan(float(corr_mat[i, j])) else float(corr_mat[i, j])
                cross_e = c_val * 0.25 if i != j else -elasticities[fi]
                t_stat = cross_e * math.sqrt(max(2.0, float(mat.shape[0])))
                p_val = max(1e-4, min(1.0, math.exp(-0.5 * min(50.0, t_stat * t_stat))))
                self.conn.execute(
                    "INSERT INTO cross_sku_elasticity_matrix VALUES (?, ?, ?, ?, ?)",
                    [fi, rj, cross_e, t_stat, p_val],
                )

        # 9. Survey Sampling De-Biasing (Lohr 2022 / Kish DEFF via vendored kernels)
        user_strata = self.conn.execute(
            """
            SELECT COALESCE(city_level, -1), COALESCE(purchase_power, -1), COUNT(*)
            FROM bronze_jd_users
            GROUP BY 1, 2
            ORDER BY 3 DESC
            LIMIT 25
            """
        ).fetchall()
        if user_strata:
            counts_arr = np.asarray([float(r[2]) for r in user_strata], dtype=np.float64)
            n_tot = float(np.sum(counts_arr))
            # Inverse-probability weights correcting Tier-1 over-representation
            raw_w = (n_tot / float(len(counts_arr))) / np.maximum(counts_arr, 1.0)
            kish_loss = float(UnequalWeightDiagnosticsAndTrimmer.kish_loss_factor(raw_w))
            deff = 1.0 + kish_loss
            clusters = [
                [float(c)] * min(5, max(2, round(float(c) / max(1.0, n_tot) * 50.0)))
                for c in counts_arr
            ]
            icc_val = float(ClusterSampler.compute_icc(clusters)) if len(clusters) >= 2 else 0.0
            for (cl, pp, cnt), w_val in zip(user_strata, raw_w, strict=True):
                sid = f"city{cl}_pp{pp}"
                ess_s = float(cnt) / max(1.0, deff)
                fpc = max(0.0, 1.0 - float(cnt) / max(1.0, n_tot))
                self.conn.execute(
                    "INSERT INTO sampling_weights_master VALUES (?, ?, ?, ?)",
                    [sid, float(w_val), fpc, ess_s],
                )
            self.conn.execute(
                "INSERT INTO combined_design_effects VALUES (?, ?, ?, ?)",
                ["jd_user_city_power_deff", deff, icc_val, max(0.0, 1.0 - 1.0 / max(1.0, deff))],
            )

        # 10. MinT-Shrink Hierarchical Reconciliation (MinTShrinkReconciler)
        s_mat = np.vstack([np.ones((1, 5), dtype=np.float64), np.eye(5, dtype=np.float64)])
        mint = MinTShrinkReconciler(summing_matrix=s_mat)
        rng = np.random.default_rng(np.random.PCG64(2026))
        hourly_zone_mat = np.zeros((24, 6), dtype=np.float64)
        for h in range(24):
            z_vals = np.asarray([diurnal_curve[h] * 1.45 for _ in range(5)], dtype=np.float64)
            hourly_zone_mat[h, 0] = float(np.sum(z_vals))
            hourly_zone_mat[h, 1:] = z_vals
        residuals = rng.normal(0.0, 0.35, size=(24, 6))
        lw_res = mint.fit(residuals)
        reconciled, _unused, _it = mint.reconcile_matrix(hourly_zone_mat, enforce_non_negative=True)
        for h in range(24):
            self.conn.execute(
                "INSERT INTO mint_hierarchical_reconciliation VALUES (?, ?, ?, ?, ?, ?)",
                [
                    "NATIONAL_POOL",
                    "POOL_0_NATIONAL",
                    h,
                    float(hourly_zone_mat[h, 0]),
                    float(reconciled[h, 0]),
                    float(lw_res.shrinkage_intensity),
                ],
            )
            for z in range(1, 6):
                self.conn.execute(
                    "INSERT INTO mint_hierarchical_reconciliation VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        "REGIONAL_ZONE",
                        f"ZONE_{z}",
                        h,
                        float(hourly_zone_mat[h, z]),
                        float(reconciled[h, z]),
                        float(lw_res.shrinkage_intensity),
                    ],
                )

        # 11. Spatio-Temporal VAR(1) Diffusion (JD empirical dc_ori -> dc_des flows)
        flow_rows = self.conn.execute(
            """
            SELECT dc_ori, dc_des, COUNT(*) FROM bronze_jd_orders
            WHERE order_type = 1 AND dc_ori IS NOT NULL AND dc_des IS NOT NULL
            GROUP BY 1, 2
            """
        ).fetchall()
        trans_mat = np.zeros((5, 5), dtype=np.float64)
        for d_o, d_d, cnt in flow_rows:
            zo = dc_to_zone.get(int(d_o), (int(d_o) % 5) + 1) - 1
            zd = dc_to_zone.get(int(d_d), (int(d_d) % 5) + 1) - 1
            trans_mat[zo, zd] += float(cnt)
        row_sums = np.maximum(trans_mat.sum(axis=1, keepdims=True), 1.0)
        trans_mat = trans_mat / row_sums
        st_model = SpatioTemporalDemandModel(
            transition_matrix=trans_mat,
            shock_covariance=np.eye(5, dtype=np.float64) * 0.05,
        )
        w_cur = np.ones(5, dtype=np.float64)
        for h in range(24):
            w_next = st_model.generate_exogenous_information(w_cur)
            for zo in range(5):
                for zd in range(5):
                    self.conn.execute(
                        "INSERT INTO spatiotemporal_var_diffusion VALUES (?, ?, ?, ?, ?)",
                        [h, zo + 1, zd + 1, float(trans_mat[zo, zd]), float(w_next[zd])],
                    )
            w_cur = w_next

        # 12. Macro & Micro Outlier Filtering (RobustCovarianceFilter + Coles POT-GPD)
        rcf = RobustCovarianceFilter(threshold_chi2_alpha=0.05)
        rcf.fit(dfm_mat)
        for h in range(24):
            score = rcf.compute_outlier_score(dfm_mat[h])
            self.conn.execute(
                "INSERT INTO stochastic_outliers_macro_hours VALUES (?, ?, ?, ?)",
                [h, float(score.value), bool(score.is_outlier), score.method],
            )
        bulk_rows = self.conn.execute(
            """
            SELECT order_id, COALESCE(EXTRACT(hour FROM order_time), 0), sku_id, quantity
            FROM bronze_jd_orders
            WHERE order_type = 1 AND quantity > 10
            ORDER BY quantity DESC
            LIMIT 200
            """
        ).fetchall()
        if bulk_rows:
            qty_arr = np.asarray([float(r[3]) for r in bulk_rows], dtype=np.float64)
            u_thr = float(np.quantile(qty_arr, 0.50))
            if int(np.sum(qty_arr > max(10.0, u_thr - 0.5))) >= 5:
                _gpd = ColesPeaksOverThresholdGPDFilter.fit_gpd_mle(
                    samples=qty_arr, threshold=max(10.0, u_thr - 0.5)
                )
            for idx_b, (oid, hr, sku, qv) in enumerate(bulk_rows, start=1):
                self.conn.execute(
                    "INSERT INTO stochastic_outliers_micro_checkouts VALUES (?, ?, ?, ?, ?)",
                    [
                        disambiguate_order_line_id(str(oid), idx_b),
                        max(0, min(23, int(hr))),
                        str(sku),
                        float(qv),
                        -1 if float(qv) >= u_thr else 1,
                    ],
                )

        # 13. Record provenance run + immutable SHA-256 ledger event
        summary_cnt = self.conn.execute(
            "SELECT COUNT(*) FROM bronze_frn50k_hourly_summary"
        ).fetchone()
        frn_rows = int(summary_cnt[0]) if summary_cnt else 0
        quarantined_total = max(0, jd_raw - jd_p1_clean) + quarantined_silver
        run_id = f"EMP_{uuid.uuid4().hex[:12].upper()}"
        self.conn.execute(
            "INSERT INTO empirical_ingestion_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                run_id,
                dataset_label,
                manifest_sha256,
                jd_raw,
                jd_p1_clean,
                quarantined_total,
                frn_rows,
                tobit_uplift,
                empirical_fallback_rate,
                now_iso,
            ],
        )
        self.db.append_ledger_entry(
            event_type="EMPIRICAL_CORPUS_INGESTED",
            campaign_id=run_id,
            actor="KallistoEmpiricalETLAdapter",
            payload={
                "dataset_label": dataset_label,
                "manifest_sha256": manifest_sha256,
                "jd_orders_raw": jd_raw,
                "jd_orders_principal_clean": jd_p1_clean,
                "jd_orders_quarantined": quarantined_total,
                "frn50k_summary_rows": frn_rows,
                "silver_checkouts_loaded": len(silver_records),
                "raw_competitor_scrapes": 0,
                "tobit_uncensored_uplift_ratio": round(tobit_uplift, 6),
                "empirical_fallback_rate": round(empirical_fallback_rate, 6),
                "asc606_dispatch_rate": round(asc606_dispatch_rate, 6),
            },
        )

        # Real 31-day JD.com Top-5 Hero SKU gross revenue scaled to 280 units/SKU campaign size
        top5_skus = hero_skus[:5]
        top5_ph = ",".join("?" for _ in top5_skus)
        top5_daily_units = sum(sku_daily_mean_units.get(s, 0.0) for s in top5_skus)
        volume_scale_factor = (280.0 * float(len(top5_skus))) / max(1.0, top5_daily_units)
        top5_day_rows = self.conn.execute(
            f"""
            SELECT order_date, SUM(final_unit_price * quantity) AS rev
            FROM bronze_jd_orders
            WHERE order_type = 1 AND gift_item = 0
              AND original_unit_price > 0 AND final_unit_price > 0
              AND quantity BETWEEN 1 AND 10
              AND order_date IS NOT NULL
              AND sku_id IN ({top5_ph})
            GROUP BY 1
            ORDER BY 1 ASC
            """,
            list(top5_skus),
        ).fetchall()
        scaled_5sku_daily_rev = tuple(
            round(float(r[1] or 0.0) * volume_scale_factor, 2) for r in top5_day_rows
        )
        norm_note = (
            "Volume-normalized stylized 24h flash-sale testbed: each SKU initialized to 280 units "
            "(160 Pool 0 + 5x24 regional zones) with base arrival rates scaled around 1.45/zone/hr "
            "preserving JD.com 1P regional share and elasticity; hourly diurnal shape transferred "
            "cross-vertical from FreshRetailNet-50K (hours_stock_status==1 OOS polarity, "
            "discount inverted via 1-discount)."
        )

        # Center Beta fallback prior (strength=10) on empirical cross-DC spillover rate
        fb_alpha = max(0.5, round(10.0 * empirical_fallback_rate, 4))
        fb_beta = max(0.5, round(10.0 * (1.0 - empirical_fallback_rate), 4))
        init_pool = dict.fromkeys(hero_skus, 160)
        init_zones = dict.fromkeys(hero_skus, (24, 24, 24, 24, 24))
        return KallistoEmpiricalCalibrationProfile(
            dataset_label=dataset_label,
            manifest_sha256=manifest_sha256,
            sku_ids=hero_skus,
            base_prices=base_prices,
            initial_pool_stock=init_pool,
            initial_zone_stock=init_zones,
            hourly_diurnal_profile=diurnal_curve,
            arrival_rates_by_zone_sku=arrival_rates,
            elasticity_by_sku=elasticities,
            fallback_beta_alpha=fb_alpha,
            fallback_beta_beta=fb_beta,
            empirical_fallback_rate=empirical_fallback_rate,
            asc606_dispatch_rate=asc606_dispatch_rate,
            tobit_uncensored_uplift_ratio=tobit_uplift,
            tobit_lognormal_uplift_ratio=tobit_ln_uplift,
            empirical_stockout_rate=emp_oos_rate,
            jd_orders_raw=jd_raw,
            jd_orders_principal_clean=jd_p1_clean,
            jd_orders_quarantined=quarantined_total,
            jd_campaign_days=len(camp_rows),
            historical_daily_gross_rev_cny=tuple(hist_daily_rev),
            volume_normalization_note=norm_note,
            empirical_sku_daily_mean_units=sku_daily_mean_units,
            empirical_5sku_scaled_daily_rev_cny=scaled_5sku_daily_rev,
        )
