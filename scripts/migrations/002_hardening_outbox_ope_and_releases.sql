-- ==============================================================================
-- Project Kallisto: Forward Migration 002
-- Hardened Idempotency Keys, Fenced Transactional Outbox, Signed Model Releases,
-- and Switchback / SWITCH-DR / Manski OPE Evaluations (Zero-DDL-Invariant Drift).
-- Governing Standards:
--   - Kleppmann & Riccomini (2026, DDIA 2nd ed.) Fencing Tokens & Outbox
--   - Bojinov, Simchi-Levi, & Zhao (2025) Minimax Switchbacks
--   - Wang, Agarwal, & Dudik (2017) SWITCH-DR & Manski (2003) Partial ID
-- ==============================================================================

CREATE TABLE IF NOT EXISTS acl_idempotency_keys (
    idempotency_key VARCHAR PRIMARY KEY,
    request_sha256 VARCHAR NOT NULL CHECK (length(request_sha256) = 64),
    response_json VARCHAR NOT NULL,
    status_code INTEGER NOT NULL CHECK (status_code BETWEEN 100 AND 599),
    created_at_utc VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS integration_outbox (
    outbox_id VARCHAR PRIMARY KEY,
    resource_key VARCHAR NOT NULL,
    fencing_token BIGINT NOT NULL CHECK (fencing_token >= 0),
    idempotency_key VARCHAR NOT NULL,
    event_type VARCHAR NOT NULL,
    payload_json VARCHAR NOT NULL,
    status VARCHAR NOT NULL CHECK (status IN ('PENDING', 'CLAIMED', 'PUBLISHED', 'DEAD_LETTERED')),
    attempts INTEGER NOT NULL CHECK (attempts >= 0),
    created_at_utc VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS policy_model_releases (
    release_id VARCHAR PRIMARY KEY,
    model_name VARCHAR NOT NULL,
    model_version VARCHAR NOT NULL,
    policy_version VARCHAR NOT NULL,
    feature_schema_version VARCHAR NOT NULL,
    configuration_version VARCHAR NOT NULL,
    artifact_sha256 VARCHAR NOT NULL CHECK (length(artifact_sha256) = 64),
    status VARCHAR NOT NULL CHECK (status IN ('pending', 'approved', 'revoked')),
    approved_by VARCHAR NOT NULL,
    approved_at_utc VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS switchback_ope_evaluations (
    evaluation_id VARCHAR PRIMARY KEY,
    experiment_type VARCHAR NOT NULL,
    horizon_hours INTEGER NOT NULL CHECK (horizon_hours > 0),
    carryover_m INTEGER NOT NULL CHECK (carryover_m >= 0),
    ate_estimate DOUBLE NOT NULL,
    switch_dr_estimate DOUBLE NOT NULL,
    gess_kong DOUBLE NOT NULL CHECK (gess_kong > 0.0),
    manski_lower DOUBLE NOT NULL,
    manski_upper DOUBLE NOT NULL,
    is_synthetic_calibration BOOLEAN NOT NULL,
    evaluated_at_utc VARCHAR NOT NULL,
    CHECK (manski_lower <= manski_upper)
);

CREATE INDEX IF NOT EXISTS idx_outbox_status_token
    ON integration_outbox (status, fencing_token);

CREATE INDEX IF NOT EXISTS idx_releases_status
    ON policy_model_releases (status, model_name);
