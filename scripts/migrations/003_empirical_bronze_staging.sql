-- ==============================================================================
-- Project Kallisto: Multi-Echelon Flash-Sale Pricing & Allotment Orchestrator
-- Migration 003: Empirical Bronze Staging & Provenance Runs (JD.com + FRN-50K)
-- Governing Standards:
--   - Lossless Medallion Staging (immutable 001 & 002 left untouched)
--   - Adam DeJans Jr. (2026) De-Censored Demand & Provenance Tracking
--   - FASB ASC 606 Principal (type = 1) vs Agent (type = 2) Isolation
-- ==============================================================================

-- ------------------------------------------------------------------------------
-- Bronze JD.com MSOM 2020 Raw Staging Tables (6 Core Files)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS bronze_jd_network (
    region_id INTEGER NOT NULL,
    dc_id INTEGER NOT NULL,
    PRIMARY KEY (region_id, dc_id)
);

CREATE TABLE IF NOT EXISTS bronze_jd_skus (
    sku_id VARCHAR PRIMARY KEY,
    sku_type INTEGER,
    brand_id VARCHAR,
    attribute1 DOUBLE,
    attribute2 DOUBLE,
    activate_date VARCHAR,
    deactivate_date VARCHAR
);

CREATE TABLE IF NOT EXISTS bronze_jd_orders (
    line_seq BIGINT PRIMARY KEY,
    order_id VARCHAR NOT NULL,
    user_id VARCHAR NOT NULL,
    sku_id VARCHAR NOT NULL,
    order_date DATE,
    order_time TIMESTAMP,
    quantity INTEGER,
    order_type INTEGER,
    promise_days INTEGER,
    original_unit_price DOUBLE,
    final_unit_price DOUBLE,
    direct_discount_per_unit DOUBLE,
    quantity_discount_per_unit DOUBLE,
    bundle_discount_per_unit DOUBLE,
    coupon_discount_per_unit DOUBLE,
    gift_item INTEGER,
    dc_ori INTEGER,
    dc_des INTEGER
);

CREATE TABLE IF NOT EXISTS bronze_jd_deliveries (
    delivery_seq BIGINT PRIMARY KEY,
    package_id VARCHAR,
    order_id VARCHAR,
    fulfillment_type INTEGER,
    ship_out_time TIMESTAMP,
    arr_station_time TIMESTAMP,
    arr_time TIMESTAMP
);

CREATE TABLE IF NOT EXISTS bronze_jd_inventory (
    dc_id INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    inv_date DATE NOT NULL,
    PRIMARY KEY (dc_id, sku_id, inv_date)
);

CREATE TABLE IF NOT EXISTS bronze_jd_users (
    user_id VARCHAR PRIMARY KEY,
    user_level INTEGER,
    first_order_month VARCHAR,
    plus_member INTEGER,
    gender VARCHAR,
    age VARCHAR,
    marital_status VARCHAR,
    education INTEGER,
    city_level INTEGER,
    purchase_power INTEGER
);

-- ------------------------------------------------------------------------------
-- Multi-Day Empirical Campaign Panel & Compact FreshRetailNet-50K Hourly Summary
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS bronze_jd_daily_sku_prices (
    campaign_id VARCHAR NOT NULL,
    macro_hour INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    mean_original_price DOUBLE NOT NULL,
    mean_final_price DOUBLE NOT NULL,
    implied_markdown DOUBLE NOT NULL,
    units_ordered INTEGER NOT NULL,
    order_lines INTEGER NOT NULL,
    PRIMARY KEY (campaign_id, macro_hour, sku_id)
);

CREATE TABLE IF NOT EXISTS bronze_frn50k_hourly_summary (
    split VARCHAR NOT NULL,
    city_id INTEGER NOT NULL,
    first_category_id INTEGER NOT NULL,
    macro_hour INTEGER NOT NULL,
    obs_count BIGINT NOT NULL,
    mean_norm_sales DOUBLE NOT NULL,
    uncensored_mean_sales DOUBLE,
    empirical_stockout_rate DOUBLE NOT NULL,
    mean_markdown_depth DOUBLE NOT NULL,
    promo_activity_rate DOUBLE NOT NULL,
    PRIMARY KEY (split, city_id, first_category_id, macro_hour)
);

-- ------------------------------------------------------------------------------
-- Empirical Ingestion Provenance Audit Table
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS empirical_ingestion_runs (
    run_id VARCHAR PRIMARY KEY,
    dataset_label VARCHAR NOT NULL,
    manifest_sha256 VARCHAR NOT NULL,
    jd_orders_raw BIGINT NOT NULL,
    jd_orders_principal_clean BIGINT NOT NULL,
    jd_orders_quarantined BIGINT NOT NULL,
    frn50k_summary_rows BIGINT NOT NULL,
    tobit_uncensored_uplift_ratio DOUBLE NOT NULL,
    empirical_fallback_rate DOUBLE NOT NULL,
    ingested_at_utc VARCHAR NOT NULL
);

-- ------------------------------------------------------------------------------
-- Analytical Indexes
-- ------------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_bronze_jd_orders_date_type_sku
    ON bronze_jd_orders (order_date, order_type, sku_id);

CREATE INDEX IF NOT EXISTS idx_bronze_jd_deliveries_order_id
    ON bronze_jd_deliveries (order_id);
