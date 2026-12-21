# 02 — Hexagonal Architecture, Ports & Inward Dependencies

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart LR
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef adapter fill:#ECFDF5,stroke:#047857,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A
    classDef actor fill:#F1F5F9,stroke:#334155,stroke-width:2px,color:#0F172A
    classDef guard fill:#FEF2F2,stroke:#B91C1C,stroke-width:2px,color:#0F172A
    classDef gated fill:#F5F3FF,stroke:#6D28D9,stroke-width:2px,stroke-dasharray:5 5,color:#0F172A

    subgraph INBOUND["Inbound Driving Adapters"]
        HTTP["Starlette API Adapter (8 Routes)"]:::adapter
        CLI["Simulator CLI (application.simulator)"]:::adapter
        ETLCLI["Empirical ETL CLI (scripts/ingest_empirical_benchmarks.py)"]:::adapter
    end

    subgraph APP["Application Layer (Zero Infra Imports)"]
        ORCH["Campaign Orchestrator, Tournament, Frontier"]:::core
    end

    subgraph CORE["Pure Hexagonal Core (Zero Infra Imports)"]
        DOM["Domain: order, topology, pricing, allotment, constants, umf_engine"]:::core
        SHIELD["FlashActionShield (margin-safe tiers, dual clipping)"]:::guard
        POL["4 Policies: StaticPFA, BOED-CFA, CAVE-VFA, LP-CFA/DLA"]:::core
        SVC["Services: GAAP, CRN Eval and Parity, Saga, SRE, Offline Diagnostics"]:::core
        PORTS["Abstract Ports: OrderParser, Gateways, AnalyticsRepo"]:::event
    end

    subgraph OUTBOUND["Outbound Driven Adapters"]
        PRS["order_parser.py (FlashSaleOrderParser)"]:::adapter
        FAKES["service_fakes.py (Seeded Chaos Doubles)"]:::adapter
        DUCK["duckdb_adapter.py (45 Tables, Parameterized SQL)"]:::adapter
        ETL["empirical_etl_adapter.py (Bronze -> Silver -> Gold)"]:::adapter
    end

    HTTP --> ORCH
    CLI --> ORCH
    ETLCLI --> ETL
    ORCH --> SVC
    ORCH --> POL
    SVC --> DOM
    SVC --> SHIELD
    SVC --> PORTS
    POL --> DOM
    POL --> SHIELD
    PRS --> PORTS
    FAKES --> PORTS
    DUCK --> PORTS
    ETL --> DUCK
    ETL --> PRS
```

### Why this matters
Pricing and inventory logic change far more often than checkout contracts or database drivers. When SQL queries, HTTP handlers, and solver math share the same module, refactoring a policy scoring rule feels risky because it touches live checkout code. By pointing every dependency arrow inward toward abstract ports, both `core/` and `application/` stay free of DuckDB, Starlette, or HTTP imports, which is enforced automatically by `make audit` and `pytest`.

### Legend & key terms
- **Driving adapters (left)**: Entry points that trigger work (HTTP routes, tournament CLI, ETL script).
- **Driven adapters (right)**: Concrete implementations of abstract ports (parsers, payment/warehouse/carrier test doubles, DuckDB, empirical ETL).
- **Abstract ports (amber)**: Python interfaces defined inside `core/ports/` so the core never knows whether storage is DuckDB, Postgres, or an in-memory fake.
- **Offline Diagnostics**: Six of the 11 estimator methods (across 10 vendored modules) in `epistemic_belief_service.py` are standalone tools outside the closed-loop hourly simulator; two feed SRE (Site Reliability Engineering) and chaos monitoring, and three serve `/v1/counterfactual/evaluate`.
- **Policy abbreviations**: `PFA` (Policy Function Approximation), `CFA` (Cost Function Approximation), `BOED-CFA` (`BOED` = Bayesian Optimal Experimental Design), `VFA` (Value Function Approximation), `CAVE-VFA` (`CAVE` = Concave Adaptive Value Estimation), and `LP-CFA` / `DLA` (`LP` = Linear Programming; `DLA` = Direct Lookahead Approximation).
- **Boundary abbreviations**: `API` (Application Programming Interface), `CLI` (Command-Line Interface), `ETL` (Extract-Transform-Load), and `GAAP` (Generally Accepted Accounting Principles).

### Where to read the code
- Ports: [`src/kallisto_flash_pricing/core/ports/`](../../src/kallisto_flash_pricing/core/ports/)
- Boundary test: [`tests/test_toolchain_and_boundaries.py`](../../tests/test_toolchain_and_boundaries.py)
- Orchestrator: [`src/kallisto_flash_pricing/application/flash_campaign_orchestrator.py`](../../src/kallisto_flash_pricing/application/flash_campaign_orchestrator.py)
