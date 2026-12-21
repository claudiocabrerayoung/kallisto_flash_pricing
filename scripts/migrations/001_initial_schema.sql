-- ==============================================================================
-- Project Kallisto: Multi-Echelon Flash-Sale Pricing & Allotment Orchestrator
-- Migration 001: Initial Relational Star-Schema & Cryptographic Event Ledger
-- Governing Standards:
--   - Warren B. Powell (2022) Universal Five-Element Framework
--   - Martin Kleppmann (2017) Append-Only Event Sourcing & Stream Processing
--   - Hector Garcia-Molina & Kenneth Salem (1987) Sagas & Backward Recovery
--   - FASB ASC 606 / IFRS 15 Revenue Recognition & Activity-Based Costing (ABC)
-- ==============================================================================

-- ------------------------------------------------------------------------------
-- Schema Migration Metadata Table
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name VARCHAR NOT NULL,
    applied_at_utc VARCHAR NOT NULL,
    checksum_sha256 VARCHAR NOT NULL
);

-- ------------------------------------------------------------------------------
-- Group 1: Raw Empirical Stream Tables (Phase 2 Ingestion)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS raw_flash_campaigns (
    campaign_id VARCHAR PRIMARY KEY,
    start_time_iso VARCHAR NOT NULL,
    end_time_iso VARCHAR NOT NULL,
    total_skus INTEGER NOT NULL,
    discount_ceiling DOUBLE NOT NULL,
    status VARCHAR NOT NULL,
    created_at_utc VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_hourly_sku_prices (
    macro_hour INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    listed_base_price DOUBLE NOT NULL,
    committed_markdown DOUBLE NOT NULL,
    effective_price DOUBLE NOT NULL,
    inventory_remaining INTEGER NOT NULL,
    PRIMARY KEY (macro_hour, sku_id)
);

CREATE TABLE IF NOT EXISTS raw_flash_checkouts (
    order_id VARCHAR PRIMARY KEY,
    customer_id VARCHAR NOT NULL,
    campaign_id VARCHAR NOT NULL,
    macro_hour INTEGER NOT NULL,
    micro_step INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    category_id VARCHAR NOT NULL,
    zone_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    listed_base_price DOUBLE NOT NULL,
    applied_markdown DOUBLE NOT NULL,
    effective_unit_price DOUBLE NOT NULL,
    customer_lat DOUBLE NOT NULL,
    customer_lng DOUBLE NOT NULL,
    postal_prefix VARCHAR NOT NULL,
    payment_authorized DOUBLE NOT NULL,
    shipping_fee DOUBLE NOT NULL,
    accepts_pool_fallback_hint BOOLEAN NOT NULL,
    ingested_at_utc VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_zone_warehouses (
    zone_id INTEGER PRIMARY KEY,
    zone_name VARCHAR NOT NULL,
    hub_centroid_idx INTEGER NOT NULL,
    latitude DOUBLE NOT NULL,
    longitude DOUBLE NOT NULL,
    hourly_holding_cost DOUBLE NOT NULL,
    picking_cost_per_unit DOUBLE NOT NULL,
    base_shipping_cost DOUBLE NOT NULL,
    is_national_pool BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_competitor_scrapes (
    scrape_id VARCHAR PRIMARY KEY,
    sku_id VARCHAR NOT NULL,
    competitor_id VARCHAR NOT NULL,
    macro_hour INTEGER NOT NULL,
    micro_second INTEGER NOT NULL,
    competitor_price DOUBLE NOT NULL,
    confidence_score DOUBLE NOT NULL,
    ingested_at_utc VARCHAR NOT NULL
);

-- ------------------------------------------------------------------------------
-- Group 2: Spatial & Econometric Calibration Tables (Phase 2 Cascade)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS spatial_zone_clusters (
    zone_id INTEGER NOT NULL,
    cluster_idx INTEGER NOT NULL,
    centroid_lat DOUBLE NOT NULL,
    centroid_lng DOUBLE NOT NULL,
    haversine_to_pool_km DOUBLE NOT NULL,
    rbf_kernel_weight DOUBLE NOT NULL,
    PRIMARY KEY (zone_id, cluster_idx)
);

CREATE TABLE IF NOT EXISTS covariance_pca_components (
    component_id INTEGER PRIMARY KEY,
    variance_explained_ratio DOUBLE NOT NULL,
    cumulative_variance_ratio DOUBLE NOT NULL,
    eigenvalue DOUBLE NOT NULL,
    loadings_vector_json VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS cross_sku_elasticity_matrix (
    focal_sku_id VARCHAR NOT NULL,
    rival_sku_id VARCHAR NOT NULL,
    cross_elasticity DOUBLE NOT NULL,
    t_stat DOUBLE NOT NULL,
    p_value DOUBLE NOT NULL,
    PRIMARY KEY (focal_sku_id, rival_sku_id)
);

CREATE TABLE IF NOT EXISTS state_space_dfm_factors (
    macro_hour INTEGER PRIMARY KEY,
    factor_1_diurnal DOUBLE NOT NULL,
    factor_2_urgency DOUBLE NOT NULL,
    state_covariance_norm DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS spatiotemporal_var_diffusion (
    macro_hour INTEGER NOT NULL,
    origin_zone INTEGER NOT NULL,
    destination_zone INTEGER NOT NULL,
    transition_probability DOUBLE NOT NULL,
    shock_magnitude DOUBLE NOT NULL,
    PRIMARY KEY (macro_hour, origin_zone, destination_zone)
);

CREATE TABLE IF NOT EXISTS mint_hierarchical_reconciliation (
    hierarchy_level VARCHAR NOT NULL,
    node_id VARCHAR NOT NULL,
    macro_hour INTEGER NOT NULL,
    unreconciled_forecast DOUBLE NOT NULL,
    reconciled_forecast DOUBLE NOT NULL,
    shrinkage_intensity DOUBLE NOT NULL,
    PRIMARY KEY (hierarchy_level, node_id, macro_hour)
);

CREATE TABLE IF NOT EXISTS sampling_weights_master (
    customer_stratum_id VARCHAR PRIMARY KEY,
    sampling_weight DOUBLE NOT NULL,
    finite_pop_correction DOUBLE NOT NULL,
    effective_sample_size DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS combined_design_effects (
    metric_name VARCHAR PRIMARY KEY,
    deff_factor DOUBLE NOT NULL,
    icc_clustering DOUBLE NOT NULL,
    strata_variance_reduction DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS zone_sku_flash_demand_moments (
    zone_id INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    mean_hourly_demand DOUBLE NOT NULL,
    std_hourly_demand DOUBLE NOT NULL,
    intermittency_zero_proportion DOUBLE NOT NULL,
    dispersion_index DOUBLE NOT NULL,
    PRIMARY KEY (zone_id, sku_id)
);

CREATE TABLE IF NOT EXISTS hero_sku_price_elasticity_profiles (
    sku_id VARCHAR PRIMARY KEY,
    base_elasticity DOUBLE NOT NULL,
    loss_aversion_lambda DOUBLE NOT NULL,
    reference_price_smoothing_eta DOUBLE NOT NULL,
    choke_price DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS flash_allotment_topology (
    zone_index INTEGER PRIMARY KEY,
    zone_name VARCHAR NOT NULL,
    geo_cluster INTEGER NOT NULL,
    latitude DOUBLE NOT NULL,
    longitude DOUBLE NOT NULL,
    hourly_holding_cost DOUBLE NOT NULL,
    picking_cost_per_unit DOUBLE NOT NULL,
    base_shipping_cost DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS stochastic_outliers_macro_hours (
    macro_hour INTEGER PRIMARY KEY,
    mahalanobis_distance DOUBLE NOT NULL,
    is_outlier BOOLEAN NOT NULL,
    flag_reason VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS stochastic_outliers_micro_checkouts (
    order_id VARCHAR PRIMARY KEY,
    macro_hour INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    anomaly_score DOUBLE NOT NULL,
    isolation_forest_label INTEGER NOT NULL
);

-- ------------------------------------------------------------------------------
-- Group 3: Powell 5-Tuple Mathematical Physics & GAAP State (Phase 3)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS gaap_objective_master_reports (
    macro_hour INTEGER PRIMARY KEY,
    recognized_revenue DOUBLE NOT NULL,
    cogs_total DOUBLE NOT NULL,
    picking_costs_total DOUBLE NOT NULL,
    shipping_costs_total DOUBLE NOT NULL,
    holding_costs_total DOUBLE NOT NULL,
    stockout_penalties_total DOUBLE NOT NULL,
    net_gaap_income DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS gaap_objective_micro_checkouts (
    order_id VARCHAR PRIMARY KEY,
    macro_hour INTEGER NOT NULL,
    micro_step INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    zone_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price DOUBLE NOT NULL,
    cogs DOUBLE NOT NULL,
    is_carrier_dispatched_asc606 BOOLEAN NOT NULL,
    net_contribution DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS state_vector_snapshots (
    macro_hour INTEGER NOT NULL,
    micro_step INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    pool_stock_on_hand INTEGER NOT NULL,
    pool_stock_allocated INTEGER NOT NULL,
    reference_price DOUBLE NOT NULL,
    rival_min_price DOUBLE NOT NULL,
    PRIMARY KEY (macro_hour, micro_step, sku_id)
);

CREATE TABLE IF NOT EXISTS state_vector_smc_particles (
    macro_hour INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    particle_id INTEGER NOT NULL,
    latent_demand_rate DOUBLE NOT NULL,
    particle_weight DOUBLE NOT NULL,
    PRIMARY KEY (macro_hour, sku_id, particle_id)
);

CREATE TABLE IF NOT EXISTS state_vector_wtp_beliefs (
    sku_id VARCHAR NOT NULL,
    macro_hour INTEGER NOT NULL,
    alpha_shape DOUBLE NOT NULL,
    beta_rate DOUBLE NOT NULL,
    mean_wtp DOUBLE NOT NULL,
    PRIMARY KEY (sku_id, macro_hour)
);

-- ------------------------------------------------------------------------------
-- Group 4: Distributed State Integrity, Sagas & Telemetry (Phase 4)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kallisto_event_ledger (
    sequence_id BIGINT PRIMARY KEY,
    timestamp_utc VARCHAR NOT NULL,
    event_type VARCHAR NOT NULL,
    campaign_id VARCHAR NOT NULL,
    actor VARCHAR NOT NULL,
    payload_json VARCHAR NOT NULL,
    previous_hash VARCHAR NOT NULL,
    event_hash VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS saga_execution_journal (
    saga_id VARCHAR PRIMARY KEY,
    order_id VARCHAR NOT NULL,
    step_number INTEGER NOT NULL,
    step_name VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    compensation_step VARCHAR NOT NULL,
    error_message VARCHAR,
    executed_at_utc VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS soft_hold_allocations (
    hold_id VARCHAR PRIMARY KEY,
    order_id VARCHAR NOT NULL,
    zone_id INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    allocated_qty INTEGER NOT NULL,
    lease_expiry_utc VARCHAR NOT NULL,
    is_committed BOOLEAN NOT NULL,
    is_rolled_back BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS observability_telemetry_events (
    event_id VARCHAR PRIMARY KEY,
    timestamp_epoch_ms BIGINT NOT NULL,
    trace_id VARCHAR NOT NULL,
    span_id VARCHAR NOT NULL,
    component VARCHAR NOT NULL,
    event_name VARCHAR NOT NULL,
    metric_duration_ms DOUBLE NOT NULL,
    attributes_json VARCHAR NOT NULL
);

-- ------------------------------------------------------------------------------
-- Group 5: Algorithmic Grand Tournament & Benchmark (Phase 5)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS grand_tournament_results (
    evaluation_id VARCHAR PRIMARY KEY,
    policy_class VARCHAR NOT NULL,
    policy_name VARCHAR NOT NULL,
    total_orders_processed INTEGER NOT NULL,
    total_gaap_revenue DOUBLE NOT NULL,
    total_gaap_profit DOUBLE NOT NULL,
    stockout_rate DOUBLE NOT NULL,
    pseudo_regret DOUBLE NOT NULL,
    run_duration_seconds DOUBLE NOT NULL,
    evaluated_at_utc VARCHAR NOT NULL
);

-- ------------------------------------------------------------------------------
-- Operational Tables (From Initial Scaffolding)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS flash_sale_orders (
    order_id VARCHAR PRIMARY KEY,
    customer_id VARCHAR NOT NULL,
    campaign_id VARCHAR NOT NULL,
    macro_hour INTEGER NOT NULL,
    micro_step INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    category_id VARCHAR NOT NULL,
    zone_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    listed_base_price DOUBLE NOT NULL,
    applied_markdown DOUBLE NOT NULL,
    effective_unit_price DOUBLE NOT NULL,
    customer_lat DOUBLE NOT NULL,
    customer_lng DOUBLE NOT NULL,
    postal_prefix VARCHAR NOT NULL,
    accepts_pool_fallback_hint BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS hourly_markdown_commitments (
    macro_hour INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    previous_markdown DOUBLE NOT NULL,
    committed_markdown DOUBLE NOT NULL,
    effective_price DOUBLE NOT NULL,
    base_price DOUBLE NOT NULL,
    PRIMARY KEY (macro_hour, sku_id)
);

CREATE TABLE IF NOT EXISTS allotment_rebalance_plans (
    macro_hour INTEGER NOT NULL,
    sku_id VARCHAR NOT NULL,
    pool_stock_before INTEGER NOT NULL,
    req_zone_1 INTEGER NOT NULL,
    req_zone_2 INTEGER NOT NULL,
    req_zone_3 INTEGER NOT NULL,
    req_zone_4 INTEGER NOT NULL,
    req_zone_5 INTEGER NOT NULL,
    alloc_zone_1 INTEGER NOT NULL,
    alloc_zone_2 INTEGER NOT NULL,
    alloc_zone_3 INTEGER NOT NULL,
    alloc_zone_4 INTEGER NOT NULL,
    alloc_zone_5 INTEGER NOT NULL,
    pool_stock_after INTEGER NOT NULL,
    PRIMARY KEY (macro_hour, sku_id)
);

-- ------------------------------------------------------------------------------
-- High-Performance Composite & Partitioning Indexes
-- ------------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_flash_checkouts_composite
    ON raw_flash_checkouts (campaign_id, macro_hour, zone_id, sku_id);

CREATE INDEX IF NOT EXISTS idx_hourly_prices_composite
    ON raw_hourly_sku_prices (macro_hour, sku_id);

CREATE INDEX IF NOT EXISTS idx_state_vector_composite
    ON state_vector_snapshots (macro_hour, sku_id);

CREATE INDEX IF NOT EXISTS idx_gaap_micro_composite
    ON gaap_objective_micro_checkouts (macro_hour, sku_id, zone_id);

CREATE INDEX IF NOT EXISTS idx_event_ledger_chain
    ON kallisto_event_ledger (sequence_id, event_hash);

CREATE INDEX IF NOT EXISTS idx_saga_lookup
    ON saga_execution_journal (order_id, status);

CREATE INDEX IF NOT EXISTS idx_soft_hold_order
    ON soft_hold_allocations (order_id, is_committed);

CREATE INDEX IF NOT EXISTS idx_telemetry_trace
    ON observability_telemetry_events (trace_id, timestamp_epoch_ms);
