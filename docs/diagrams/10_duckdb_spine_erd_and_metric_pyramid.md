# 10 — DuckDB 45-Table Spine ERD, Metric Pyramid & Empirical Benchmark

## Part A: Verified Relational, Hardened & Bronze Staging Spine (`migrations 001 + 002 + 003`)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
erDiagram
    SCHEMA_MIGRATIONS {
        int version PK
        string name
        string applied_at_utc
        string checksum_sha256
    }
    RAW_FLASH_CAMPAIGNS {
        string campaign_id PK
        string start_time_iso
        string end_time_iso
        int total_skus
        double discount_ceiling
        string status
    }
    RAW_FLASH_CHECKOUTS {
        string order_id PK
        string campaign_id FK
        int macro_hour
        int zone_id
        string sku_id
        double effective_unit_price
    }
    HOURLY_MARKDOWN_COMMITMENTS {
        int macro_hour PK
        string sku_id PK
        double previous_markdown
        double committed_markdown
        double effective_price
        double base_price
    }
    KALLISTO_EVENT_LEDGER {
        bigint sequence_id PK
        string event_type
        string campaign_id
        string previous_hash
        string event_hash
    }
    ACL_IDEMPOTENCY_KEYS {
        string idempotency_key PK
        string request_sha256
        int status_code
        string created_at_utc
    }
    INTEGRATION_OUTBOX {
        string outbox_id PK
        string resource_key
        bigint fencing_token
        string idempotency_key FK
        string status
    }
    POLICY_MODEL_RELEASES {
        string release_id PK
        string model_name
        string model_version
        string artifact_sha256
        string status
    }
    SWITCHBACK_OPE_EVALUATIONS {
        string evaluation_id PK
        string experiment_type
        double switch_dr_estimate
        double gess_kong
        boolean is_synthetic_calibration
    }
    BRONZE_JD_ORDERS {
        bigint line_seq PK
        string order_id
        string sku_id
        int order_type
        double original_unit_price
        double final_unit_price
    }
    BRONZE_FRN50K_HOURLY_SUMMARY {
        string split PK
        int city_id PK
        int first_category_id PK
        int macro_hour PK
        double uncensored_mean_sales
        double empirical_stockout_rate
    }
    EMPIRICAL_INGESTION_RUNS {
        string run_id PK
        string dataset_label
        string manifest_sha256
        bigint jd_orders_raw
        double tobit_uncensored_uplift_ratio
    }

    SCHEMA_MIGRATIONS ||--o{ RAW_FLASH_CAMPAIGNS : versions_schema
    RAW_FLASH_CAMPAIGNS ||--o{ HOURLY_MARKDOWN_COMMITMENTS : commits_hourly
    RAW_FLASH_CAMPAIGNS ||--o{ RAW_FLASH_CHECKOUTS : contains
    RAW_FLASH_CHECKOUTS ||--o| ACL_IDEMPOTENCY_KEYS : deduplicates
    ACL_IDEMPOTENCY_KEYS ||--o{ INTEGRATION_OUTBOX : fences
    RAW_FLASH_CAMPAIGNS ||--o{ KALLISTO_EVENT_LEDGER : seals
    BRONZE_JD_ORDERS ||--o| RAW_FLASH_CHECKOUTS : projects_1P
    BRONZE_FRN50K_HOURLY_SUMMARY ||--o{ EMPIRICAL_INGESTION_RUNS : calibrates
    POLICY_MODEL_RELEASES ||--o{ SWITCHBACK_OPE_EVALUATIONS : audits
```

## Part B: Canonical Metric Pyramid (`Powell, Bridging Chapter 3`)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TD
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef guard fill:#FEF2F2,stroke:#B91C1C,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A

    APEX["Apex (Weight = 1.0): Expected 24h GAAP ASC 606 and ASC 330 Net Contribution Margin"]:::core
    RISK["Primary Tail-Risk (Upper Limit): p95 Terminal Unsold Overhang Ratio <= 4.0%"]:::guard
    G1["Guardrail 1: Sell-Through Efficiency >= 96.0%"]:::event
    G2["Guardrail 2: Brand Reference-Price Erosion <= 18.0%"]:::event
    G3["Guardrail 3: Censored Elasticity Probing Coverage >= 90.0%"]:::event
    G4["Guardrail 4: Micro-Checkout Saga p99 <= 1,500 us"]:::event

    APEX --> RISK
    RISK --> G1
    RISK --> G2
    RISK --> G3
    RISK --> G4
```

## Part C: Empirical Open-Benchmark CRN Tournament (`31 x 24h`, 5 Hero SKUs)

> Provenance: `[OPEN BENCHMARK — JD.com MSOM 2020 + FreshRetailNet-50K; volume-normalized to 280 units/SKU, 0 empirical rival scrapes + 50% odd-day synthetic -35% crash stress; production readiness gate locked]`

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
xychart-beta
    title "Mean 24h Net GAAP (CNY, Empirical 5-SKU, 10 Train / 31 Held-Out)"
    x-axis ["Oracle", "LP-CFA", "MarkupCFA", "CaveVFA", "StaticPFA"]
    y-axis "Net GAAP (CNY)" 0 --> 75000
    bar [69553, 56043, 44295, 41556, 12514]
```

### Why this matters
Having an analytical database schema, business metric hierarchy, and benchmark chart side by side makes it easy to trace every dollar in the bar chart back to the exact tables that store campaigns, commitments, outbox events, and raw empirical inputs. Part A shows the 12 core anchor tables of the 45-table DuckDB spine (migrations `001`–`003`, checksum-locked against drift); Part C shows why `LP-CFA` dominates the static ladder while disclosing the synthetic `-35%` rival-crash overlay.

### Legend & key terms
- **Migrations `001` / `002` / `003`**: Base schema (`32` tables incl. `schema_migrations`), concurrency/release hardening (`+4`), and raw empirical Bronze staging (`+9`) = **`45` total tables**.
- **`PK` / `FK`**: Primary key / foreign key relationships enforcing schema integrity.
- **Oracle (UB)**: Stock-feasible hindsight-optimal upper bound sharing identical GAAP tariffs (`CNY 69,553`; Part C bar chart labels are rounded to the nearest CNY, e.g., `69,552.65 -> 69,553`, `56,042.50 -> 56,043`, `44,295.41 -> 44,295`, `41,556.44 -> 41,556`, `12,513.79 -> 12,514`).
- **Triple guardrail (`>= 96%`, `<= 4%`, `<= 18%`)**: Aspirational operating targets tested explicitly on the 14-point guardrail frontier; under `-35%` rival crashes, all three cannot be satisfied simultaneously.
- **Additional terms**: `ASC 606` (GAAP revenue recognition upon transfer of control), `ASC 330` (GAAP lower-of-cost-or-NRV inventory valuation), and `p99` (99th-percentile latency).

### Where to read the code
- Migrations: [`scripts/migrations/`](../../scripts/migrations/)
- DuckDB adapter: [`src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py)
- Empirical fixture: [`data/fixtures/empirical_crn_tournament_v1.json`](../../data/fixtures/empirical_crn_tournament_v1.json)
