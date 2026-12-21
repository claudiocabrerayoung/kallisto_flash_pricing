"""Hermetic inline-fixture tests verifying all 6 real-data traps in Empirical ETL."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from kallisto_flash_pricing.core.domain.topology import FlashAllotmentTopology
from kallisto_flash_pricing.infrastructure.adapters.duckdb_adapter import DuckDBAnalyticsAdapter
from kallisto_flash_pricing.infrastructure.adapters.empirical_etl_adapter import (
    KallistoEmpiricalETLAdapter,
    build_jd_dc_to_zone_map,
    disambiguate_order_line_id,
    invert_frn50k_discount,
    quantize_markdown_to_tier,
    zone_geo_and_postal,
)


def test_trap3_frn50k_discount_inversion() -> None:
    assert invert_frn50k_discount(1.0) == pytest.approx(0.0)
    assert invert_frn50k_discount(0.9) == pytest.approx(0.1)
    assert invert_frn50k_discount(0.6) == pytest.approx(0.4)
    assert invert_frn50k_discount(1.2) == pytest.approx(0.0)
    assert invert_frn50k_discount(-0.1) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="finite"):
        invert_frn50k_discount(float("nan"))


def test_trap1_and_trap2_pk_disambiguation_and_tier_quantization() -> None:
    pk1 = disambiguate_order_line_id("ORD_SHARED", 1)
    pk2 = disambiguate_order_line_id("ORD_SHARED", 2)
    assert pk1 == "ORD_SHARED_1"
    assert pk2 == "ORD_SHARED_2"
    assert pk1 != pk2
    assert len(disambiguate_order_line_id("A" * 200, 12)) == 128

    assert quantize_markdown_to_tier(0.03) == pytest.approx(0.0)
    assert quantize_markdown_to_tier(0.14) == pytest.approx(0.10)
    assert quantize_markdown_to_tier(0.26) == pytest.approx(0.30)
    assert quantize_markdown_to_tier(0.75) == pytest.approx(0.40)


def test_trap6_dc_to_zone_geo_and_postal() -> None:
    topo = FlashAllotmentTopology.create_canonical_topology()
    mapping = build_jd_dc_to_zone_map([(2, 2), (3, 3), (4, 4), (5, 5), (7, 7), (9, 9)])
    assert set(mapping.values()).issubset({1, 2, 3, 4, 5})
    for z in range(1, 6):
        lat, lng, postal = zone_geo_and_postal(z, topo)
        assert 15.0 <= lat <= 55.0
        assert 70.0 <= lng <= 140.0
        assert len(postal) == 5 and postal.isdigit()


def test_hermetic_end_to_end_bronze_silver_gold_all_six_traps(tmp_path: Path) -> None:
    raw_jd = tmp_path / "jd"
    raw_frn = tmp_path / "frn"
    raw_jd.mkdir()
    raw_frn.mkdir()

    # Tiny inline JD.com CSV fixtures exercising traps 1, 2, 5, and 6
    (raw_jd / "JD_network_data.csv").write_text(
        "region_ID,dc_ID\n2,2\n3,3\n4,4\n5,5\n7,7\n",
        encoding="utf-8",
    )
    (raw_jd / "JD_sku_data.csv").write_text(
        "sku_ID,type,brand_ID,attribute1,attribute2,activate_date,deactivate_date\n"
        "SKU_A,1,B1,1,2,2018-01-01,-\n"
        "SKU_B,1,B2,2,3,2018-01-01,-\n",
        encoding="utf-8",
    )
    (raw_jd / "JD_inventory_data.csv").write_text(
        "dc_ID,sku_ID,date\n2,SKU_A,2018-03-01\n3,SKU_B,2018-03-02\n",
        encoding="utf-8",
    )
    (raw_jd / "JD_user_data.csv").write_text(
        "user_ID,user_level,first_order_month,plus,gender,age,marital_status,education,city_level,purchase_power\n"
        "U1,3,2017-01,1,F,26-35,M,3,1,4\n"
        "U2,2,2017-05,0,M,36-45,S,2,3,2\n"
        "U3,1,2018-01,0,F,18-25,S,2,4,1\n",
        encoding="utf-8",
    )
    (raw_jd / "JD_delivery_data.csv").write_text(
        "package_ID,order_ID,type,ship_out_time,arr_station_time,arr_time\n"
        "P1,O_DUP,1,2018-03-01 11:00:00,2018-03-02 08:00:00,2018-03-02 15:00:00\n"
        "P2,O_DAY2,1,2018-03-02 12:00:00,2018-03-03 08:00:00,2018-03-03 16:00:00\n",
        encoding="utf-8",
    )
    # Includes: shared order_ID (Trap 1), promise='-', type=2 (3P), gift=1, qty=15 (Trap 2),
    # 2 distinct campaign days (Trap 5), dc_ori != dc_des spillover (Trap 6)
    (raw_jd / "JD_order_data.csv").write_text(
        "order_ID,user_ID,sku_ID,order_date,order_time,quantity,type,promise,"
        "original_unit_price,final_unit_price,direct_discount_per_unit,"
        "quantity_discount_per_unit,bundle_discount_per_unit,coupon_discount_per_unit,"
        "gift_item,dc_ori,dc_des\n"
        "O_DUP,U1,SKU_A,2018-03-01,2018-03-01 10:05:00,1,1,-,100.0,100.0,0,0,0,0,0,2,3\n"
        "O_DUP,U1,SKU_B,2018-03-01,2018-03-01 10:05:00,2,1,1,80.0,64.0,16,0,0,0,0,2,2\n"
        "O_DAY2,U2,SKU_A,2018-03-02,2018-03-02 11:10:00,2,1,2,100.0,80.0,20,0,0,0,0,4,5\n"
        "O_DAY2B,U3,SKU_B,2018-03-02,2018-03-02 15:20:00,1,1,1,80.0,56.0,24,0,0,0,0,3,3\n"
        "O_3P,U2,SKU_A,2018-03-01,2018-03-01 12:00:00,1,2,1,100.0,90.0,10,0,0,0,0,2,2\n"
        "O_GIFT,U2,SKU_A,2018-03-01,2018-03-01 12:01:00,1,1,1,100.0,0.0,100,0,0,0,1,2,2\n"
        "O_BULK,U3,SKU_A,2018-03-02,2018-03-02 16:00:00,15,1,1,100.0,80.0,20,0,0,0,0,2,3\n"
        "O_BULK2,U3,SKU_B,2018-03-02,2018-03-02 16:05:00,25,1,1,80.0,60.0,20,0,0,0,0,2,3\n",
        encoding="utf-8",
    )

    # Tiny inline FreshRetailNet-50K Parquet fixture (Trap 3 & Trap 4)
    con = duckdb.connect()
    sales_list = "[" + ",".join(str(0.1 if i % 2 == 0 else 0.0) for i in range(24)) + "]"
    oos_list = "[" + ",".join(str(0 if i % 2 == 0 else 1) for i in range(24)) + "]"
    con.execute(
        f"""
        COPY (
            SELECT 1 AS city_id, 10 AS first_category_id, 0.9 AS discount, 1 AS activity_flag,
                   {sales_list}::DOUBLE[] AS hours_sale,
                   {oos_list}::BIGINT[] AS hours_stock_status
            UNION ALL
            SELECT 1 AS city_id, 10 AS first_category_id, 0.8 AS discount, 0 AS activity_flag,
                   {sales_list}::DOUBLE[] AS hours_sale,
                   {oos_list}::BIGINT[] AS hours_stock_status
        ) TO '{(raw_frn / "eval.parquet").as_posix()}' (FORMAT PARQUET)
        """
    )
    con.close()

    db = DuckDBAnalyticsAdapter(":memory:")
    try:
        etl = KallistoEmpiricalETLAdapter(db)
        jd_counts = etl.load_bronze_jd_csvs(raw_jd)
        assert jd_counts["bronze_jd_orders"] == 8  # Lossless Bronze!

        frn_rows = etl.aggregate_bronze_frn50k_parquet(raw_frn, include_train=False)
        assert frn_rows == 24
        chk = db.conn.execute(
            "SELECT mean_markdown_depth, empirical_stockout_rate "
            "FROM bronze_frn50k_hourly_summary WHERE macro_hour = 0"
        ).fetchone()
        assert chk is not None
        assert float(chk[0]) == pytest.approx(0.15)  # avg(1-0.9, 1-0.8)
        assert float(chk[1]) == pytest.approx(0.0)  # hour 0 has stockout_flag=0

        profile = etl.run_silver_and_gold_pipeline(
            raw_frn_dir=raw_frn,
            manifest_sha256="deadbeef" * 8,
            hero_sku_count=2,
            max_silver_checkouts=100,
        )
        assert profile.jd_orders_raw == 8
        assert profile.jd_orders_principal_clean == 4  # Excludes 3P, gift, bulk > 10
        assert profile.jd_campaign_days == 2
        assert len(profile.sku_ids) == 2

        silver_cnt = db.conn.execute("SELECT COUNT(*) FROM raw_flash_checkouts").fetchone()
        assert silver_cnt is not None and int(silver_cnt[0]) == 4
        comp_cnt = db.conn.execute("SELECT COUNT(*) FROM raw_competitor_scrapes").fetchone()
        assert comp_cnt is not None and int(comp_cnt[0]) == 0
        panel_cnt = db.conn.execute("SELECT COUNT(*) FROM bronze_jd_daily_sku_prices").fetchone()
        assert panel_cnt is not None and int(panel_cnt[0]) == 4

        ok, length, _tip = db.verify_ledger_chain()
        assert ok is True and length == 1
    finally:
        db.close()
