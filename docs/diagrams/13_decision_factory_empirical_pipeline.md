# 13 — Parity-First Evaluation & Empirical Medallion Pipeline

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TD
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef adapter fill:#ECFDF5,stroke:#047857,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A
    classDef guard fill:#FEF2F2,stroke:#B91C1C,stroke-width:2px,color:#0F172A
    classDef gated fill:#F5F3FF,stroke:#6D28D9,stroke-width:2px,stroke-dasharray:5 5,color:#0F172A

    RAW["JD.com MSOM 2020 + FreshRetailNet-50K (220.7 MB, SHA-256 Locked)"]:::adapter
    BR["Bronze Staging (Migration 003: 7 JD Tables + FRN-50K Summary + Ingestion Runs)"]:::event
    SIL["Silver Projection (FlashSaleOrderParser: 0pct Bypass, type=1 1P)"]:::guard
    GOLD["Gold Calibration (Tobit EM Gauss+log1p, DFM, PCA, MinT, VAR1, DEFF)"]:::core
    FRAME["MethodNeutralFrameValidator (5-Box UMF, 6 Failures)"]:::guard
    SPLIT["Distinct Train / Sealed Held-Out CRN Banks (SHA-256 Digests)"]:::core
    PAR["TwoStageSimulatorParityAuditor (Parity First: Stage 1 Transition + Stage 2 JD / OOS)"]:::guard
    TUNE["Equal 4-Point Train Tuning: CFA (BOED) | VFA (CAVE) | LP-CFA (theta)"]:::core
    REF["HeldOutVaultReferee (Single-Shot cost = -net_gaap)"]:::guard
    CMP["Complexity Gate (Champion vs. Best Tuned Simpler Policy)"]:::core
    STR["5-World Stress Matrix + 14-Point Guardrail Efficient Frontier"]:::core
    G30["Production Readiness Gate (prod_unlocked=False: No Live Merchant Data)"]:::gated

    RAW --> BR --> SIL --> GOLD --> FRAME --> SPLIT --> PAR --> TUNE --> REF
    REF --> CMP --> G30
    REF --> STR --> G30
```

### Why this matters
Backtests fail quietly when the same dataset is used to tune hyperparameters and declare a winner, or when a simulator is only audited after ranking policies. This pipeline runs **parity first** (following standard sequential decision evaluation principles synthesized by Powell, 2022, and DeJans Jr., 2025, 2026): raw open datasets enter through SHA-256-locked Bronze tables, stockout hours are de-censored with classical Tobit EM (Tobin, 1958; Dempster, Laird, & Rubin, 1977), the incumbent baseline is checked through two-stage parity *before* tuning, every policy receives the exact same 4-point tuning budget on the training split, held-out paths are scored once inside a sealed referee, and the champion must beat the best *tuned* simpler policy alongside a 5-world stress matrix.

### Legend & key terms
- **Bronze / Silver / Gold**: Lossless raw staging, strictly parsed 1P principal orders (`type = 1`), and calibrated diurnal/elasticity/spatial parameters.
- **Parity First**: Runs Stage 1 deterministic transition replay consistency (`DETERMINISTIC_TRANSITION_REPLAY_CHECK`, since JD.com lacks hourly warehouse ledgers) and Stage 2 non-tautological comparison (real 31-day scaled JD.com gross revenue `CNY 142,898` in 5-SKU empirical mode; matched OOS blocks in 20-SKU and synthetic modes) *before* tuning counterfactual policies.
- **Equal 4-point tuning**: Prevents declaring a policy "winner" simply because it got a bigger hyperparameter grid than its baselines.
- **`HeldOutVaultReferee`**: Enforces single-shot held-out evaluation in negated-profit cost space (`cost = -net_gaap`) and records SHA-256 lineage digests.
- **Complexity Gate**: Evaluates whether the champion justifies extra solver latency/parameters against the **best tuned simpler policy** (tuned `ParametricMarkupCFA` on empirical suites; tuned `CaveInventoryVFA` on synthetic), not merely against untuned `StaticMarkdownPFA`.
- **Readiness gate (dashed violet)**: Stays locked (`False`) because historical 2018 open benchmarks lack live merchant telemetry, real competitor scrapes, and passing empirical Stage 2 parity.
- **Datasets & units**: `MSOM` (JD.com *Manufacturing & Service Operations Management* 2020 challenge), `FRN-50K` (FreshRetailNet-50K), and `MB` (megabytes).
- **Policy & evaluation abbreviations**: `UMF` (Universal Modeling Framework), `CFA` (Cost Function Approximation), `BOED` (Bayesian Optimal Experimental Design), `VFA` (Value Function Approximation), `CAVE` (Concave Adaptive Value Estimation), `LP-CFA` (`LP` = Linear Programming), `CRN` (Common Random Numbers), and `OOS` (Out-Of-Stock during censoring; Out-Of-Sample in held-out evaluation).
- **Calibration abbreviations**: `DFM` (Dynamic Factor Model), `PCA` (Principal Component Analysis), `MinT` (Minimum Trace hierarchical reconciliation), `VAR1` / `VAR(1)` (first-order Vector Autoregression), and `DEFF` (Kish Design Effect).

### Where to read the code
- ETL adapter: [`src/kallisto_flash_pricing/infrastructure/adapters/empirical_etl_adapter.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/empirical_etl_adapter.py)
- Evaluation & parity service: [`src/kallisto_flash_pricing/core/services/decision_factory_service.py`](../../src/kallisto_flash_pricing/core/services/decision_factory_service.py)
- Ingestion & manifest scripts: [`scripts/fetch_empirical_datasets.py`](../../scripts/fetch_empirical_datasets.py), [`data/fixtures/empirical_ingestion_manifest_v1.json`](../../data/fixtures/empirical_ingestion_manifest_v1.json)
