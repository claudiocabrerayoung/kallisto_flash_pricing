# Project Kallisto — System Design & Self-Contained 13-Diagram Atlas

In a 24-hour flash sale, strategic pricing, operational warehouse allocation, financial recognition (GAAP ASC 606/330), and checkout reliability interact across very different timescales. This document collects all 13 architectural diagrams in one readable reference, mirroring every file under [`docs/diagrams/`](../diagrams/README.md) verbatim so each diagram stands on its own with plain-English context, legend, and exact source links.

> **Quick visual overview:** Start with [kallisto_architecture_overview.png](../diagrams/kallisto_architecture_overview.png) for a side-by-side comparison against a coupled single-loop prototype.

---

## 01 — System Context & Runtime Boundaries

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}, 'sequence': {'htmlLabels': false}}}%%
flowchart TB
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef adapter fill:#ECFDF5,stroke:#047857,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A
    classDef actor fill:#F1F5F9,stroke:#334155,stroke-width:2px,color:#0F172A
    classDef guard fill:#FEF2F2,stroke:#B91C1C,stroke-width:2px,color:#0F172A
    classDef gated fill:#F5F3FF,stroke:#6D28D9,stroke-width:2px,stroke-dasharray:5 5,color:#0F172A

    Shoppers["Shoppers and Rival Price Feeds (External Streams) [LIVE]"]:::actor
    Merch["Merchandising and SRE Operators [LIVE]"]:::actor
    OpenBench["JD.com MSOM 2020 and FreshRetailNet-50K (data/raw/) [OPEN BENCHMARK]"]:::adapter
    LiveProd["Live Merchant Stream and Competitor Scrapes [NOT CONNECTED]"]:::gated

    API["Starlette 8-Route Reference API (extra=forbid, in-memory fakes) [LIVE]"]:::adapter
    Parser["FlashSaleOrderParser and CompetitorPriceScrapeParser [LIVE]"]:::guard
    Kallisto["Project Kallisto Core (Two-Timescale Engine) [LIVE]"]:::core
    Kernels["Vendored _kernels/ (37 Pure-Python Modules, numpy + scipy) [LIVE]"]:::core
    Duck["DuckDB 45-Table Spine (Migrations 001+002+003) and Hash Ledger [LIVE]"]:::event
    Gate["Production Readiness Gate (prod_unlocked = False) [GATED]"]:::gated

    Shoppers --> API
    Merch --> API
    OpenBench --> Duck
    LiveProd -.-> Duck
    API --> Parser
    Parser --> Kallisto
    Kernels --> Kallisto
    Kallisto --> Duck
    Kallisto -.-> Gate
```

#### Why this matters
Before looking at pricing equations, it helps to draw the outer boundary of what actually runs here and where external data enters. External inputs come in through a strict HTTP/parser perimeter, core decisions depend only on pure Python primitives vendored inside the repository, and DuckDB sits cleanly on the storage side. That separation makes it straightforward to test against open academic benchmarks locally while keeping the readiness gate closed until real merchant traffic is connected.

#### Legend & key terms
- **Blue (`core`)**: Pure domain logic, policies, and the 37 vendored `numpy`/`scipy` math modules (`_kernels/`).
- **Green (`adapter`)**: I/O boundaries, including the Starlette reference API (defaulting to deterministic in-memory fake gateways) and open-benchmark loaders.
- **Red (`guard`)**: Strict input parsing that rejects malformed payloads before domain objects exist.
- **Amber (`event`)**: Persistent 45-table DuckDB analytical spine and SHA-256 hash-chained event ledger.
- **Slate (`actor`)**: External shoppers, competitor price feeds, and human operators.
- **Dashed violet (`gated`)**: Live merchant telemetry and production capitalization gate (`production_capitalization_unlocked = False`).
- **`[OPEN BENCHMARK]`**: JD.com MSOM 2020 and FreshRetailNet-50K fetched locally into Git-ignored `data/raw/`.
- **`[LIVE]`**: Component executes locally inside this repository (`pytest`, CLI simulator, or reference API).
- **`[NOT CONNECTED]` / `[GATED]`**: No live merchant stream or real-time competitor feed is wired, so the release gate stays closed.
- **`SRE`**: Site Reliability Engineering (error-budget burn-rate monitoring and fallback gates).

#### Where to read the code
- API adapter: [`src/kallisto_flash_pricing/infrastructure/adapters/api/main.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/api/main.py)
- Vendored primitives: [`src/kallisto_flash_pricing/_kernels/README.md`](../../src/kallisto_flash_pricing/_kernels/README.md)
- DuckDB spine: [`src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py)

---

## 02 — Hexagonal Architecture, Ports & Inward Dependencies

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

#### Why this matters
Pricing and inventory logic change far more often than checkout contracts or database drivers. When SQL queries, HTTP handlers, and solver math share the same module, refactoring a policy scoring rule feels risky because it touches live checkout code. By pointing every dependency arrow inward toward abstract ports, both `core/` and `application/` stay free of DuckDB, Starlette, or HTTP imports, which is enforced automatically by `make audit` and `pytest`.

#### Legend & key terms
- **Driving adapters (left)**: Entry points that trigger work (HTTP routes, tournament CLI, ETL script).
- **Driven adapters (right)**: Concrete implementations of abstract ports (parsers, payment/warehouse/carrier test doubles, DuckDB, empirical ETL).
- **Abstract ports (amber)**: Python interfaces defined inside `core/ports/` so the core never knows whether storage is DuckDB, Postgres, or an in-memory fake.
- **Offline Diagnostics**: Six of the 11 estimator methods (across 10 vendored modules) in `epistemic_belief_service.py` are standalone tools outside the closed-loop hourly simulator; two feed SRE (Site Reliability Engineering) and chaos monitoring, and three serve `/v1/counterfactual/evaluate`.
- **Policy abbreviations**: `PFA` (Policy Function Approximation), `CFA` (Cost Function Approximation), `BOED-CFA` (`BOED` = Bayesian Optimal Experimental Design), `VFA` (Value Function Approximation), `CAVE-VFA` (`CAVE` = Concave Adaptive Value Estimation), and `LP-CFA` / `DLA` (`LP` = Linear Programming; `DLA` = Direct Lookahead Approximation).
- **Boundary abbreviations**: `API` (Application Programming Interface), `CLI` (Command-Line Interface), `ETL` (Extract-Transform-Load), and `GAAP` (Generally Accepted Accounting Principles).

#### Where to read the code
- Ports: [`src/kallisto_flash_pricing/core/ports/`](../../src/kallisto_flash_pricing/core/ports/)
- Boundary test: [`tests/test_toolchain_and_boundaries.py`](../../tests/test_toolchain_and_boundaries.py)
- Orchestrator: [`src/kallisto_flash_pricing/application/flash_campaign_orchestrator.py`](../../src/kallisto_flash_pricing/application/flash_campaign_orchestrator.py)

---

## 03 — Input Perimeter Defense (Parse, Don't Validate)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TD
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef adapter fill:#ECFDF5,stroke:#047857,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A
    classDef actor fill:#F1F5F9,stroke:#334155,stroke-width:2px,color:#0F172A
    classDef guard fill:#FEF2F2,stroke:#B91C1C,stroke-width:2px,color:#0F172A

    RAW["Untrusted External JSON Payload"]:::actor
    G1["Gate 1: Pydantic extra=forbid Closed Schema"]:::guard
    G2["Gate 2: ASCII ID Sanitizer (SQLi, Null, CRLF, Formula)"]:::guard
    G3["Gate 3: Reject bool-as-int, float-as-int, NaN, Inf"]:::guard
    G4["Gate 4: ASCII 5-Digit Postal, China Geo-Box, Qty 1..10"]:::guard
    G5["Gate 5: MarkdownTier Set and Effective Price Integrity"]:::guard
    ERR["Fail-Closed HTTP 422 ParseError"]:::guard
    VAL["Immutable FlashSaleOrder or CompetitorPriceScrape"]:::core

    RAW --> G1
    G1 -->|"Pass"| G2
    G1 -->|"Fail"| ERR
    G2 -->|"Pass"| G3
    G2 -->|"Fail"| ERR
    G3 -->|"Pass"| G4
    G3 -->|"Fail"| ERR
    G4 -->|"Pass"| G5
    G4 -->|"Fail"| ERR
    G5 -->|"Pass"| VAL
    G5 -->|"Fail"| ERR
```

#### Why this matters
Just like noisy catalog attributes corrupt downstream embeddings, malformed checkout payloads silently corrupt revenue models and inventory counts. Python makes it easy for subtle edge cases like `True` passing as `1`, `NaN` slipping past comparisons, or extra unexpected keys drifting through dicts. Parsing strictly at the outer edge guarantees that once a `FlashSaleOrder` or `CompetitorPriceScrape` exists in memory, domain code never has to re-check types or sanitize strings again.

#### Legend & key terms
- **Closed schema (`extra="forbid"`)**: Unknown JSON keys are rejected immediately rather than silently ignored.
- **ASCII ID sanitizer**: Blocks null bytes, `CRLF` (Carriage Return / Line Feed), ANSI escapes, `SQLi` (SQL injection) tokens (`;`, `'`, `"`, `--`, `/*`), and spreadsheet formula prefixes (`=`, `+`, `@`).
- **`bool-as-int` / `NaN` / `Inf`**: Explicit checks reject Python booleans in numeric slots and non-finite floats before arithmetic happens.
- **Effective price integrity**: Ensures `effective_unit_price` equals `round(listed_base_price * (1 - applied_markdown), 2)` for an allowed tier in `{0.0, 0.1, 0.2, 0.3, 0.4}`.
- **Fail-closed `HTTP 422`**: Any gate failure raises `ParseError` and maps deterministically to HTTP `422`.

#### Where to read the code
- Domain entities: [`src/kallisto_flash_pricing/core/domain/order.py`](../../src/kallisto_flash_pricing/core/domain/order.py)
- Concrete parser: [`src/kallisto_flash_pricing/infrastructure/adapters/order_parser.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/order_parser.py)
- Regression tests: [`tests/test_perimeter_and_action_shield.py`](../../tests/test_perimeter_and_action_shield.py)

---

## 04 — Two-Timescale Macro and Micro Operational Loop

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'sequence': {'htmlLabels': false}}}%%
sequenceDiagram
    participant Clock as "Campaign Clock (t, tau)"
    participant Policy as "Active Policy (PFA/CFA/VFA/LP-CFA)"
    participant Model as "KallistoSystemModel"
    participant Shield as "FlashActionShield"
    participant GAAP as "KallistoGAAPAccountingService"
    participant Ledger as "Haber-Stornetta SHA-256 Ledger"

    Clock->>Policy: "Macro Boundary (t in 0..23, tau=0)"
    Policy-->>Model: "KallistoMacroAction (margin-safe d_{t,i}, q_{t,z,i}, propensity)"
    Model->>Shield: "Verify monotonic margin-safe ladder and KKT Hamilton sum"
    Shield-->>Model: "Approved Post-Decision State S^x_{t,0}"
    loop Micro Arrivals n in 1..N_t (clock ticks tau_n in 1..3600)
        Model->>Model: "Step-by-Step Causal Arrival W_{t,n} (No Frozen Generator)"
        Model->>GAAP: "ASC 606 Principal Dispatch Record (F_{t,n,i}=1)"
        GAAP->>Ledger: "Append Tip-Bound SHA-256 Dispatch Entry"
    end
    Model->>Model: "End-of-Hour Market-Anchored Reference Update r_{t+1,i}"
    Model->>GAAP: "Single-Accrual End-of-Hour Holding h_z * R^{end}_{t,z,i}"
    GAAP->>Ledger: "Append Hourly Settlement Tip-Bound SHA-256 Record"
    Note over Clock,Ledger: "Repeat t = 0..23 then Apply ASC 330 NRV Terminal Write-Down"
```

#### Why this matters
Financially, one of the easiest mistakes in a coupled macro/micro simulator is double-counting holding costs on every arrival tick instead of once per hour — which inflates holding expenses by up to `3,600x`. Similarly, updating the customer reference price anchor and settling inventory holding strictly after all arrivals `n = 1..N_t` finish keeps the accounting honest and prevents future demand from leaking into the current hour's pricing decision.

#### Legend & key terms
- **`t in 0..23`**: Hourly macro strategy epochs across the 24-hour flash campaign (`tau = 0`).
- **`n in 1..N_t` at tick `tau_n`**: Individual customer arrivals inside hour `t`, generated step-by-step from the post-decision state.
- **`d_{t,i}` / `q_{t,z,i}`**: Discrete markdown depth committed for SKU `i` and integer units requested from Pool 0 to zone `z`.
- **`propensity`**: Logging probability in `(0, 1]` attached to the macro action for clean offline evaluation.
- **`F_{t,n,i} = 1`**: Principal ASC 606 revenue recognition trigger fired only on confirmed dispatch.
- **`ASC 330 NRV write-down`**: End-of-campaign valuation of unsold midnight stock at salvage value (`0.35 * base_price < 0.45 * base_price` COGS).
- **Policy & math abbreviations**: `PFA` (Policy Function Approximation), `CFA` (Cost Function Approximation), `VFA` (Value Function Approximation), `LP-CFA` (`LP` = Linear Programming receding-horizon lookahead), `KKT` (Karush-Kuhn-Tucker water-filling optimality), `GAAP` (Generally Accepted Accounting Principles), and `SHA-256` (Secure Hash Algorithm 256-bit).

#### Where to read the code
- System model: [`src/kallisto_flash_pricing/core/domain/umf_engine.py`](../../src/kallisto_flash_pricing/core/domain/umf_engine.py)
- Accounting service: [`src/kallisto_flash_pricing/core/services/gaap_accounting_service.py`](../../src/kallisto_flash_pricing/core/services/gaap_accounting_service.py)
- Holding test: [`tests/test_umf_gaap_and_epistemic_kernels.py`](../../tests/test_umf_gaap_and_epistemic_kernels.py)

---

## 05 — Sequential Decision 5-Tuple & Module Lifecycle Map

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TD
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef adapter fill:#ECFDF5,stroke:#047857,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A
    classDef gated fill:#F5F3FF,stroke:#6D28D9,stroke-width:2px,stroke-dasharray:5 5,color:#0F172A

    subgraph LOOP["Powell UMF 5-Tuple Macro Transition Loop (t -> t+1)"]
        S["Pre-Decision State S_t = (R_t, I_t, B_t)"]:::core
        X["Action x_t = (Margin-Safe d_t, KKT Hamilton A_t, propensity)"]:::core
        SX["Post-Decision State S^x_t"]:::core
        W["Exogenous Shock W_{t+1} (CRN Arrivals, Rival Price, Faults)"]:::event
        SNEXT["Next State S_{t+1} (Reference Anchor + Beliefs + End-Hour Stock)"]:::core
        C["Objective C(S,x): ASC 606 minus ABC minus Single End-Hour Holding"]:::event
        S --> X --> SX --> W --> SNEXT
        SNEXT -.->|"Advance t -> t+1"| S
        SX --> C
    end

    subgraph CTRL["Online Control-Loop Modules (Inside Hourly Simulator)"]
        C1["PiecewiseLinearCaveApproximator (VFA slopes)"]:::core
        C2["SciPyHiGHSSolver (LP-CFA receding-horizon LP)"]:::core
        C3["CFABayesianOEDOptimizer (BOED arm selection)"]:::core
    end

    subgraph SREAPI["Runtime SRE and Counterfactual API Modules"]
        R1["POT-GPD Tail Risk and Sinkhorn OT Drift (sre_chaos_service)"]:::adapter
        R2["Manski Bounds, Nagle EVE, Bojinov Switchback (POST /v1/counterfactual)"]:::adapter
    end

    subgraph OFFLINE["Offline Diagnostic Toolkit (Not Inside Hourly Simulator)"]
        O1["SMC Filter, Active Learning, Credibility, SafeBayes"]:::gated
        O2["Competing-Risk Survival CIF and SWITCH-DR OPE"]:::gated
        O3["CRN Evaluation and Parity (Frame, Parity, Tobit EM, Held-Out Vault)"]:::adapter
    end

    subgraph ETL["Offline Bronze-Silver-Gold Calibration (DuckDB ETL)"]
        E1["DynamicFactorModel, PCA, ClusterSampler, MinT-Shrink, VAR(1)"]:::event
    end

    CTRL --> X
    S -.->|"Read-Only Audit"| SREAPI
    S -.->|"Offline Analysis"| OFFLINE
    C -.->|"Tournament Scoring"| O3
    ETL --> S
```

#### Why this matters
Mapping sequential decisions into Warren Powell's 5-tuple (`S_t, x_t, W_{t+1}, S^M, C`) keeps state, actions, shocks, and rewards cleanly separated — and separating *which* modules actually run inside the hourly loop from *which* ones serve SRE monitoring, counterfactual API routes, or offline diagnostics avoids pretending unused estimators are driving live prices.

#### Legend & key terms
- **`S_t = (R_t, I_t, B_t)`**: Physical resource state (stock), deterministic information (prices, anchors), and belief state (rates, elasticities).
- **`S^x_t`**: Post-decision state right after committing markdowns and pool-to-zone transfers, before new demand arrives.
- **Blue (`CTRL`)**: Modules actively invoked during policy decisions inside the hourly simulator.
- **Green (`SREAPI` / `O3`)**: Modules serving SRE monitoring, the counterfactual HTTP route, or tournament evaluation.
- **Dashed violet (`OFFLINE`)**: Six standalone diagnostic utilities grouped in `epistemic_belief_service.py`, intentionally outside the inner loop.
- **Amber (`ETL` / `event`)**: Exogenous shocks, reward accounting, and offline calibration models.
- **Policy & optimization abbreviations**: `CFA` (Cost Function Approximation), `VFA` (Value Function Approximation), `LP-CFA` (`LP` = Linear Programming), `BOED` (Bayesian Optimal Experimental Design), `KKT` (Karush-Kuhn-Tucker), and `CRN` (Common Random Numbers).
- **Accounting abbreviations**: `GAAP ASC 606` (revenue recognition upon transfer of control) and `ABC` (Activity-Based Costing).
- **Statistical & econometric abbreviations**: `OPE` (Off-Policy Evaluation), `SWITCH-DR` (adaptive switch `DR` = Doubly Robust estimator), `SMC` (Sequential Monte Carlo), `PCA` (Principal Component Analysis), `MinT` (Minimum Trace hierarchical reconciliation), `VAR(1)` (first-order Vector Autoregression), `POT-GPD` (Peaks-Over-Threshold Generalized Pareto Distribution), `OT` (Optimal Transport), `EVE` (Economic Value Estimation), `CIF` (Cumulative Incidence Function), and `Tobit EM` (Expectation-Maximization for censored Tobit demand).

#### Where to read the code
- UMF engine: [`src/kallisto_flash_pricing/core/domain/umf_engine.py`](../../src/kallisto_flash_pricing/core/domain/umf_engine.py)
- Offline diagnostics: [`src/kallisto_flash_pricing/core/services/epistemic_belief_service.py`](../../src/kallisto_flash_pricing/core/services/epistemic_belief_service.py)
- CRN evaluation and parity: [`src/kallisto_flash_pricing/core/services/decision_factory_service.py`](../../src/kallisto_flash_pricing/core/services/decision_factory_service.py)

---

## 06 — Action Shield, Monotonic Ladder & Dual Clipping

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TD
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef adapter fill:#ECFDF5,stroke:#047857,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A
    classDef guard fill:#FEF2F2,stroke:#B91C1C,stroke-width:2px,color:#0F172A

    Prop["Proposed Macro Action (d_t, Rebalance Requests)"]:::core
    Tier["Discrete MarkdownTier Membership in {0.0, 0.1, 0.2, 0.3, 0.4}"]:::guard
    Mono["MarkdownLadderCommitment: d_t >= d_{t-1} and step <= 0.20"]:::guard
    DualClip["FlashActionShield.clip_shadow_dual: Dual in [0, 250 CNY]"]:::guard
    Margin["margin_safe_markdown_tiers + verify_macro_commitment (Margin >= 0)"]:::guard
    Ham["compute_hamilton_water_filling: Exact KKT + Integer Mass Conservation"]:::core
    Checkout["verify_checkout_order: Local Zone z or Pool 0 Fallback Routing"]:::guard
    Audit["DualClippingAuditRecord Log and ActionShieldViolationError"]:::event
    Commit["Post-Decision State S^x_t Committed to OCC Shards"]:::adapter

    Prop --> Tier
    Tier --> Mono
    Mono --> Margin
    Prop --> DualClip
    DualClip --> Audit
    Margin --> Ham
    Ham --> Commit
    Commit --> Checkout
    Margin -->|"Reject if breached"| Audit
    Mono -->|"Reject if price increase"| Audit
    Checkout -->|"Censored if stockout"| Audit
```

#### Why this matters
Even strong optimization policies will occasionally pick a deeply discounted tier that turns unit margin negative on a low-price SKU, or emit an extreme shadow price on a constrained stock bucket. Putting a deterministic, policy-agnostic shield between policy proposals and state updates guarantees that all four policies share identical commercial, legal, and mass-conservation guardrails — while logging every clipped dual transparently rather than silently hiding negative margins.

#### Legend & key terms
- **Monotonic ladder**: Markdown depth `d_t` can only stay flat or deepen (`d_t >= d_{t-1}`), capped at `0.20` per hour so flash prices never bounce back upward mid-campaign.
- **`margin_safe_markdown_tiers`**: Filters out discount tiers yielding negative unclamped local unit contribution (while preserving the current locked tier `d_{t-1}` if already active).
- **Dual clipping `[0, 250 CNY]`**: Bounds LP/CFA scarcity shadow prices so extreme solver spikes never distort replenishment priority.
- **KKT Hamilton water-filling**: Projects continuous weighted allocations onto exact integer units summing to `min(pool_stock, sum(requested))` using `KKT` (Karush-Kuhn-Tucker) optimality conditions.
- **`OCC`**: Optimistic Concurrency Control on sharded inventory buckets (updates proceed only when the shard version matches).

#### Where to read the code
- Action shield: [`src/kallisto_flash_pricing/core/domain/action_shield.py`](../../src/kallisto_flash_pricing/core/domain/action_shield.py)
- Pricing ladder: [`src/kallisto_flash_pricing/core/domain/pricing_domain.py`](../../src/kallisto_flash_pricing/core/domain/pricing_domain.py)
- Water-filling: [`src/kallisto_flash_pricing/core/domain/allotment_domain.py`](../../src/kallisto_flash_pricing/core/domain/allotment_domain.py)

---

## 07 — Orthogonal Flash-Sale Statecharts

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
stateDiagram-v2
    state "Project Kallisto Orthogonal Runtime" as KallistoRuntime {
        state "Campaign Macro Lifecycle (t = 0..23)" as Campaign {
            [*] --> PreLaunch
            PreLaunch --> LaunchSpike : "t=0 commit d_0"
            LaunchSpike --> MiddayControl : "t=3"
            MiddayControl --> RivalShockMode : "p_comp < p_eff"
            RivalShockMode --> MiddayControl : "anchor stabilized"
            MiddayControl --> TerminalCountdown : "t=20"
            LaunchSpike --> SafeFallbackPFA : "SRE 14.4x burn"
            MiddayControl --> SafeFallbackPFA : "SRE 14.4x burn"
            RivalShockMode --> SafeFallbackPFA : "SRE 14.4x burn"
            TerminalCountdown --> SafeFallbackPFA : "SRE 14.4x burn"
            SafeFallbackPFA --> MiddayControl : "budget recovered"
            TerminalCountdown --> CampaignClosed : "t=24 NRV writedown"
            SafeFallbackPFA --> CampaignClosed : "t=24 NRV writedown"
            CampaignClosed --> [*]
        }
        --
        state "Inventory Shard Conservation (z = 0..5)" as Inventory {
            [*] --> AvailableATP
            AvailableATP --> SoftHoldCAS : "T1 CAS reserve"
            SoftHoldCAS --> Dispatched : "T4 carrier manifest"
            SoftHoldCAS --> AvailableATP : "C1 rollback soft-hold"
            AvailableATP --> Rebalanced : "KKT Hamilton water-fill"
            Rebalanced --> AvailableATP
            Dispatched --> AvailableATP : "stock decremented, remaining ATP active"
            AvailableATP --> [*] : "t=24 campaign closed"
        }
        --
        state "Checkout Saga and ASC 606 State" as Checkout {
            [*] --> PerimeterParse
            PerimeterParse --> Rejected422 : "ParseError or Shield"
            PerimeterParse --> IdempotencyCheck : "SHA-256 digest"
            IdempotencyCheck --> Conflict409 : "digest mismatch"
            IdempotencyCheck --> Replayed200 : "digest match"
            IdempotencyCheck --> SagaActive : "fresh key"
            SagaActive --> RecognizedASC606 : "T1-T4 committed"
            SagaActive --> Compensated : "reverse C3-C2-C1"
            RecognizedASC606 --> [*]
            Compensated --> [*]
            Rejected422 --> [*]
            Conflict409 --> [*]
            Replayed200 --> [*]
        }
    }
```

#### Why this matters
A single flat state machine cannot represent a live flash sale without combinatorial state explosion. Separating the campaign clock, per-warehouse inventory shards, and individual checkout sagas into three orthogonal regions (following Harel's statechart formalism) makes it clear how an SRE burn-rate trip can safely fall back to `StaticMarkdownPFA` without ever interrupting in-flight stock reservations or leaving checkout compensations half-finished.

#### Legend & key terms
- **Dashed divider (`--`)**: Concurrent orthogonal regions evolving simultaneously.
- **`SafeFallbackPFA`**: Automatic degraded-mode fallback triggered at `14.4x` multi-window error-budget burn rate; returns to normal control once budget recovers.
- **`AvailableATP` / `SoftHoldCAS`**: Available-to-promise units (`on_hand - allocated`) modified strictly via optimistic `CompareAndSet`.
- **`Dispatched --> AvailableATP`**: Once a manifest succeeds, dispatched units leave inventory permanently and remaining ATP returns to serve the next shopper until `t = 24`.
- **HTTP outcomes**: `422` invalid payload, `409` idempotency-key digest mismatch, `200` replayed/committed/compensated.
- **Additional terms**: `CAS` (Compare-And-Swap atomic shard update), `KKT` (Karush-Kuhn-Tucker water-filling), `ASC 606` (GAAP revenue recognition upon transfer of control), `NRV` (Net Realizable Value write-down), `SHA-256` (Secure Hash Algorithm 256-bit), `T1-T4` (forward four-step checkout transactions), and `C3-C2-C1` (reverse LIFO compensation).

#### Where to read the code
- Checkout saga & shards: [`src/kallisto_flash_pricing/core/services/checkout_saga_service.py`](../../src/kallisto_flash_pricing/core/services/checkout_saga_service.py)
- SRE burn-rate gate: [`src/kallisto_flash_pricing/core/services/sre_chaos_service.py`](../../src/kallisto_flash_pricing/core/services/sre_chaos_service.py)
- Allotment state: [`src/kallisto_flash_pricing/core/domain/allotment_domain.py`](../../src/kallisto_flash_pricing/core/domain/allotment_domain.py)

---

## 08 — 4-Step Checkout Saga, Fenced Outbox & Hash Ledger

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'sequence': {'htmlLabels': false}}}%%
sequenceDiagram
    autonumber
    participant Client as "Shopper / HTTP Adapter"
    participant Saga as "KallistoCheckoutSagaService"
    participant Idem as "SHA-256 Idempotency Gate"
    participant OCC as "KallistoShardStore (CAS)"
    participant Pay as "PaymentGatewayPort"
    participant WMS as "WarehousePickSlotPort"
    participant Car as "CarrierManifestPort"
    participant Outbox as "FencedTransactionalOutbox"
    participant Ledger as "HaberStornettaHashChain"

    Client->>Saga: POST /v1/orders/checkout (order, key, fencing_token)
    Saga->>Idem: Check SHA-256 digest BEFORE shard hydration
    alt Digest mismatch
        Idem-->>Client: 409 IDEMPOTENCY_CONFLICT
    else Matching digest replay
        Idem-->>Client: 200 REPLAYED (cached outcome)
    end
    Saga->>OCC: T1 try_reserve_cas(target_zone, sku, qty)
    alt Soft-hold exhausted
        OCC-->>Client: 200 REJECTED_CENSORED (0 dangling holds)
    end
    Saga->>Pay: T2 authorize_hold(order_id, amount_cents, key)
    alt Payment auth fails
        Saga->>OCC: C1 rollback_soft_hold_cas(target_zone, sku, qty)
        Saga-->>Client: 200 COMPENSATED [C1]
    end
    Saga->>WMS: T3 reserve_pick_slot(order_id, target_zone, sku, qty, key)
    alt WMS pick slot fails
        Saga->>Pay: C2 void_or_refund(order_id, auth_token, key)
        Saga->>OCC: C1 rollback_soft_hold_cas(target_zone, sku, qty)
        Saga-->>Client: 200 COMPENSATED [C2, C1]
    end
    Saga->>Car: T4 book_manifest(order_id, zone, postal, sku, qty, key)
    alt Carrier manifest fails
        Saga->>WMS: C3 release_pick_slot(slot_id, target_zone, key)
        Saga->>Pay: C2 void_or_refund(order_id, auth_token, key)
        Saga->>OCC: C1 rollback_soft_hold_cas(target_zone, sku, qty)
        Saga-->>Client: 200 COMPENSATED [C3, C2, C1]
    end
    Saga->>OCC: commit_dispatch_cas (ASC 606 transfer of control)
    Saga->>Outbox: enqueue + publish with monotonic fencing_token
    Saga->>Ledger: append tip-bound SHA-256 entry
    Saga-->>Client: 200 COMMITTED (ledger_sequence, latency_us)
```

#### Why this matters
Under real flash-sale bursts, a payment or carrier call will eventually time out halfway through checkout. Without checksum-first idempotency and exact reverse-order compensation, retries either double-charge shoppers or permanently strand soft-held stock inside dead carts. Running `C3 -> C2 -> C1` in strict reverse order ensures every partial failure unwinds back to zero leaked units while the fenced outbox and SHA-256 chain keep downstream events ordered and tamper-evident.

#### Legend & key terms
- **Checksum-first idempotency**: Same key + same payload SHA-256 replays the cached result (`200`); same key + altered payload fails loudly (`409`).
- **Forward steps (`T1..T4`)**: Soft-hold stock (`T1`), authorize payment (`T2`), reserve warehouse pick slot (`T3`), book carrier manifest (`T4`).
- **Reverse compensation (`C3 -> C2 -> C1`)**: Releases WMS pick slot (`C3`), payment authorization (`C2`), and soft-hold stock (`C1`) in exact LIFO (Last-In, First-Out) order whenever a later step fails (`T4` carrier failed and was never booked).
- **Monotonic `fencing_token`**: Blocks stale or zombie workers from writing out-of-order outbox events.
- **Tip-bound SHA-256 ledger**: Each entry hashes the prior tip hash, so mutating any historical row breaks verification.
- **Additional terms**: `HTTP` (Hypertext Transfer Protocol), `OCC` (Optimistic Concurrency Control), `CAS` (Compare-And-Swap), `WMS` (Warehouse Management System), and `ASC 606` (GAAP revenue recognition upon transfer of control).

#### Where to read the code
- Checkout saga: [`src/kallisto_flash_pricing/core/services/checkout_saga_service.py`](../../src/kallisto_flash_pricing/core/services/checkout_saga_service.py)
- Chaos & rollback tests: [`tests/test_saga_occ_sre_and_chap.py`](../../tests/test_saga_occ_sre_and_chap.py)
- DuckDB ledger: [`src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py)

---

## 09 — Powell Policy Meta-Class Hierarchy & Vendored Solvers

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
classDiagram
    class PFAPolicy {
        <<Abstract Base>>
        +policy_class() PolicyClass
        +get_action(state, feasible_actions, t)
    }
    class CFAPolicy {
        <<Abstract Base>>
        +policy_class() PolicyClass
        +modified_contribution(state, action, t) float
        +get_action(state, feasible_actions, t)
    }
    class VFAPolicy {
        <<Abstract Base>>
        +policy_class() PolicyClass
        +approximate_value(post_state, t) float
        +get_action(state, feasible_actions, t)
    }
    class DLAPolicy {
        <<Abstract Base>>
        +policy_class() PolicyClass
        +solve_lookahead_model(state, feasible_actions, t)
    }
    class StaticMarkdownPFA {
        +initial_total_by_sku dict
        +enforce_margin_shield bool
        +tariff KallistoTariffSchedule
        +get_action(state, feasible_actions, t) KallistoMacroAction
    }
    class ParametricMarkupCFA {
        +theta tuple
        +lambda_overhang float
        +lambda_brand float
        +enforce_margin_shield bool
        +action_shield FlashActionShield
        +modified_contribution(state, action, t) float
        +calibrate_with_boed(candidate_thetas, evaluator_fn) tuple
    }
    class CaveInventoryVFA {
        +approximators dict~PiecewiseLinearCaveApproximator~
        +init_slope_scale float
        +release_fraction float
        +update_alpha float
        +lambda_overhang float
        +lambda_brand float
        +enforce_margin_shield bool
        +verify_all_concave() bool
        +expected_continuation_value(post_state, t) float
        +observe_and_update_slopes(zone, sku, stock, pi_minus, pi_plus) bool
    }
    class RollingHorizonDLA {
        +lookahead_horizon int
        +theta_buffer float
        +lambda_overhang float
        +lambda_brand float
        +enforce_margin_shield bool
        +last_shadow_prices dict
        +solve_lookahead_model(state, feasible_actions, t) KallistoMacroAction
    }
    class PiecewiseLinearCaveApproximator {
        <<Vendored adp_solvers>>
        +evaluate(s) float
        +evaluate_separable(approximators, counts) float
        +update(s, pi_minus, pi_plus, alpha)
        +is_concave() bool
    }
    class CFABayesianOEDOptimizer {
        <<Vendored optimal_experimental_design>>
        +select_next_experiment_optimality(criterion) tuple
        +record_simulation_outcome(arm_idx, perf)
    }
    class SciPyHiGHSSolver {
        <<Vendored optimization_solvers>>
        +build_model(name)
        +add_variable(name, lb, ub)
        +add_constraint(expr, sense, rhs)
        +solve() dict
    }

    PFAPolicy <|-- StaticMarkdownPFA
    CFAPolicy <|-- ParametricMarkupCFA
    VFAPolicy <|-- CaveInventoryVFA
    DLAPolicy <|-- RollingHorizonDLA
    ParametricMarkupCFA ..> CFABayesianOEDOptimizer : D-optimal BOED
    CaveInventoryVFA *-- PiecewiseLinearCaveApproximator : Godfrey-Powell concave slopes
    RollingHorizonDLA ..> SciPyHiGHSSolver : LP-CFA when theta_buffer > 0
```

#### Why this matters
Comparing a tuned optimizer against an untuned heuristic teaches very little. Giving all four Powell policy families a shared abstract contract, identical action-shield rules, and equal 4-point train-split tuning budgets turns policy choice into an honest engineering trade-off between revenue, sell-through, brand erosion, and macro latency (`161 µs` PFA up to `198 ms` 20-SKU LP-CFA). Both `CFA` and `VFA` exploit per-SKU separability so 20-SKU scoring stays `O(|I|)` rather than quadratic `O(|I|^2)`.

#### Legend & key terms
- **`PFA` (`StaticMarkdownPFA`)**: Fast velocity-threshold rule ladder used as baseline and SRE safe fallback.
- **`CFA` (`ParametricMarkupCFA`)**: Parametric markup tuned via Bayesian Optimal Experimental Design (`BOED`, D-optimal = maximizing log-determinant information gain), scoring each SKU independently in `O(|I|)`.
- **`VFA` (`CaveInventoryVFA`)**: Separable piecewise-linear concave value curves (`CAVE`), preserving monotonically non-increasing marginal value of extra stock.
- **`DLA` / `LP-CFA` (`RollingHorizonDLA`)**: Receding 6-hour HiGHS linear program; becomes a tuned hybrid `LP-CFA` when `theta_buffer > 0`.
- **`lambda_overhang`, `lambda_brand`**: Optional Lagrangian penalties balancing midnight unsold overhang against reference-price erosion.

#### Where to read the code
- Policies: [`src/kallisto_flash_pricing/core/domain/policies/`](../../src/kallisto_flash_pricing/core/domain/policies/)
- Vendored solvers: [`src/kallisto_flash_pricing/_kernels/domains/optimization_solvers.py`](../../src/kallisto_flash_pricing/_kernels/domains/optimization_solvers.py)
- Separability & policy tests: [`tests/test_decision_factory_integration.py`](../../tests/test_decision_factory_integration.py)

---

## 10 — DuckDB 45-Table Spine ERD, Metric Pyramid & Empirical Benchmark

### Part A: Verified Relational, Hardened & Bronze Staging Spine (`migrations 001 + 002 + 003`)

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

### Part B: Canonical Metric Pyramid (`Powell, Bridging Chapter 3`)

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

### Part C: Empirical Open-Benchmark CRN Tournament (`31 x 24h`, 5 Hero SKUs)

> Provenance: `[OPEN BENCHMARK — JD.com MSOM 2020 + FreshRetailNet-50K; volume-normalized to 280 units/SKU, 0 empirical rival scrapes + 50% odd-day synthetic -35% crash stress; production readiness gate locked]`

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
xychart-beta
    title "Mean 24h Net GAAP (CNY, Empirical 5-SKU, 10 Train / 31 Held-Out)"
    x-axis ["Oracle", "LP-CFA", "MarkupCFA", "CaveVFA", "StaticPFA"]
    y-axis "Net GAAP (CNY)" 0 --> 75000
    bar [69553, 56043, 44295, 41556, 12514]
```

#### Why this matters
Having an analytical database schema, business metric hierarchy, and benchmark chart side by side makes it easy to trace every dollar in the bar chart back to the exact tables that store campaigns, commitments, outbox events, and raw empirical inputs. Part A shows the 12 core anchor tables of the 45-table DuckDB spine (migrations `001`–`003`, checksum-locked against drift); Part C shows why `LP-CFA` dominates the static ladder while disclosing the synthetic `-35%` rival-crash overlay.

#### Legend & key terms
- **Migrations `001` / `002` / `003`**: Base schema (`32` tables incl. `schema_migrations`), concurrency/release hardening (`+4`), and raw empirical Bronze staging (`+9`) = **`45` total tables**.
- **`PK` / `FK`**: Primary key / foreign key relationships enforcing schema integrity.
- **Oracle (UB)**: Stock-feasible hindsight-optimal upper bound sharing identical GAAP tariffs (`CNY 69,553`; Part C bar chart labels are rounded to the nearest CNY, e.g., `69,552.65 -> 69,553`, `56,042.50 -> 56,043`, `44,295.41 -> 44,295`, `41,556.44 -> 41,556`, `12,513.79 -> 12,514`).
- **Triple guardrail (`>= 96%`, `<= 4%`, `<= 18%`)**: Aspirational operating targets tested explicitly on the 14-point guardrail frontier; under `-35%` rival crashes, all three cannot be satisfied simultaneously.
- **Additional terms**: `ASC 606` (GAAP revenue recognition upon transfer of control), `ASC 330` (GAAP lower-of-cost-or-NRV inventory valuation), and `p99` (99th-percentile latency).

#### Where to read the code
- Migrations: [`scripts/migrations/`](../../scripts/migrations/)
- DuckDB adapter: [`src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py)
- Empirical fixture: [`data/fixtures/empirical_crn_tournament_v1.json`](../../data/fixtures/empirical_crn_tournament_v1.json)

---

## 11 — Wuhan Co-Location Topology & Two-Echelon Fulfillment Graph

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TB
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A

    subgraph WUHAN["Physical Geodesic Cluster g = 2: Wuhan Central Campus (30.5928 N, 114.3055 E)"]
        P0["z = 0: POOL_0_NATIONAL | h_0 = 0.08 | pick = 1.20 | ship = 15.00 CNY"]:::event
        Z3["z = 3: ZONE_3_CENTRAL_WUHAN | h_3 = 0.15 | pick = 1.50 | ship = 8.00 CNY"]:::core
        P0 <-->|"phi(0)=phi(3)=2, D_{0,3} = 0.00 km"| Z3
        P0 ==>|"KKT Water-Fill A_{t,3} (0.00 km)"| Z3
    end

    Z1["z = 1: ZONE_1_NORTH_BEIJING (g = 0) | h = 0.15 | ship = 8.00 CNY"]:::core
    Z2["z = 2: ZONE_2_EAST_SHANGHAI (g = 1) | h = 0.15 | ship = 8.00 CNY"]:::core
    Z4["z = 4: ZONE_4_SOUTH_SHENZHEN (g = 3) | h = 0.15 | ship = 8.00 CNY"]:::core
    Z5["z = 5: ZONE_5_WEST_CHENGDU (g = 4) | h = 0.15 | ship = 8.00 CNY"]:::core

    P0 -->|"KKT Water-Fill A_{t,1}"| Z1
    P0 -->|"KKT Water-Fill A_{t,2}"| Z2
    P0 -->|"KKT Water-Fill A_{t,4}"| Z4
    P0 -->|"KKT Water-Fill A_{t,5}"| Z5
```

#### Why this matters
Logical inventory nodes and physical warehouses are not always one-to-one. By keeping `POOL_0_NATIONAL` (`z = 0`) logically distinct from `ZONE_3_CENTRAL_WUHAN` (`z = 3`) while mapping both onto physical campus `g = 2`, the model captures cheaper reserve holding (`0.08` vs `0.15 CNY/u/hr`) and bulk pick costs (`1.20` vs `1.50 CNY/u`) without inventing fake inter-city freight between two accounts sitting inside the same building.

#### Legend & key terms
- **`z in {0..5}`**: Logical fulfillment accounts (`0` = national reserve pool, `1..5` = regional forward zones).
- **`g in {0..4}`**: Physical geodesic warehouse campuses connected by the surjection `phi(z)`.
- **`D_{0,3} = 0.00 km`**: Co-location identity ensuring zero transfer distance between Pool 0 and Wuhan.
- **`h`, `pick`, `ship`**: Per-unit hourly holding cost, picking cost, and outbound shipping cost from `KallistoTariffSchedule`.
- **Pool fallback**: Orders ship locally (`8.00 CNY`) when possible and only fall back to Pool 0 (`15.00 CNY`) with customer consent (`34.89%` empirical JD.com cross-DC fallback rate).
- **`KKT`**: Karush-Kuhn-Tucker optimality conditions governing priority-weighted water-filling allocations from Pool 0.

#### Where to read the code
- Topology & surjection: [`src/kallisto_flash_pricing/core/domain/topology.py`](../../src/kallisto_flash_pricing/core/domain/topology.py)
- Single-source tariffs: [`src/kallisto_flash_pricing/core/domain/constants.py`](../../src/kallisto_flash_pricing/core/domain/constants.py)
- Topology tests: [`tests/test_domain_entities.py`](../../tests/test_domain_entities.py)

---

## 12 — SRE Multi-Window Burn-Rate Gates & Chaos Harness

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart LR
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef adapter fill:#ECFDF5,stroke:#047857,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A
    classDef guard fill:#FEF2F2,stroke:#B91C1C,stroke-width:2px,color:#0F172A

    TEL["27-Field KallistoTelemetryEvent Stream"]:::event
    GATE["KallistoSREBurnRateGate (Beyer Multi-Window)"]:::core
    WARN["1.5x Warning: Emit Alert and Observe"]:::event
    TKT["6.0x (30m/6h) Ticket: Throttle Exploration"]:::event
    PAGE["14.4x (5m/1h) PAGE: Trip Circuit (HTTP 503)"]:::guard
    PFA["Safe Fallback: StaticMarkdownPFA (Margin-Safe)"]:::adapter

    subgraph CHAP["KallistoChAPChaosRunner (4/4 Shielded vs 0/4 Control)"]
        C1["Bot Burst Quantity Contention"]:::guard
        C2["50pct Carrier Outage Saga Rollback"]:::guard
        C3["Minus-35pct Rival Flash Crash"]:::guard
        C4["Ledger Payload Tamper Detection"]:::guard
    end

    TEL --> GATE
    GATE --> WARN
    GATE --> TKT
    GATE --> PAGE --> PFA
    CHAP --> GATE
```

#### Why this matters
Alerting on single raw error counts creates noise during brief spikes and misses slow degradation. Multi-window error-budget burn rates (from the Google SRE Workbook) detect both sudden outages and sustained latency drift, automatically degrading pricing control to `StaticMarkdownPFA` and returning `HTTP 503` on checkouts when safety budgets breach. The chaos runner proves those protections actually work by pitting the shielded system against an unshielded negative control.

#### Legend & key terms
- **27-field telemetry event**: Wide structured event capturing order context, saga steps, latency, zone, and policy decision metadata.
- **`1.5x` / `6.0x` / `14.4x` burn rates**: Escalating speed at which the error budget is consumed across short/long rolling windows (`5m/1h` fast burn pages and opens the circuit).
- **`4/4` vs `0/4` negative control**: All four fault scenarios preserve invariants when shields are active, and all four fail when guards are deliberately bypassed.
- **Additional terms**: `SRE` (Site Reliability Engineering), `ChAP` (Chaos Automation Platform), and `PFA` (Policy Function Approximation fallback policy).

#### Where to read the code
- SRE gate & chaos runner: [`src/kallisto_flash_pricing/core/services/sre_chaos_service.py`](../../src/kallisto_flash_pricing/core/services/sre_chaos_service.py)
- Chaos integration test: [`tests/test_saga_occ_sre_and_chap.py`](../../tests/test_saga_occ_sre_and_chap.py)
- Health routes: [`src/kallisto_flash_pricing/infrastructure/adapters/api/main.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/api/main.py)

---

## 13 — Parity-First Evaluation & Empirical Medallion Pipeline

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

#### Why this matters
Backtests fail quietly when the same dataset is used to tune hyperparameters and declare a winner, or when a simulator is only audited after ranking policies. This pipeline runs **parity first** (following standard sequential decision evaluation principles synthesized by Powell, 2022, and DeJans Jr., 2025, 2026): raw open datasets enter through SHA-256-locked Bronze tables, stockout hours are de-censored with classical Tobit EM (Tobin, 1958; Dempster, Laird, & Rubin, 1977), the incumbent baseline is checked through two-stage parity *before* tuning, every policy receives the exact same 4-point tuning budget on the training split, held-out paths are scored once inside a sealed referee, and the champion must beat the best *tuned* simpler policy alongside a 5-world stress matrix.

#### Legend & key terms
- **Bronze / Silver / Gold**: Lossless raw staging, strictly parsed 1P principal orders (`type = 1`), and calibrated diurnal/elasticity/spatial parameters.
- **Parity First**: Runs Stage 1 deterministic transition replay consistency (`DETERMINISTIC_TRANSITION_REPLAY_CHECK`, since JD.com lacks hourly warehouse ledgers) and Stage 2 non-tautological comparison (real 31-day scaled JD.com gross revenue `CNY 142,898` in 5-SKU empirical mode; matched OOS blocks in 20-SKU and synthetic modes) *before* tuning counterfactual policies.
- **Equal 4-point tuning**: Prevents declaring a policy "winner" simply because it got a bigger hyperparameter grid than its baselines.
- **`HeldOutVaultReferee`**: Enforces single-shot held-out evaluation in negated-profit cost space (`cost = -net_gaap`) and records SHA-256 lineage digests.
- **Complexity Gate**: Evaluates whether the champion justifies extra solver latency/parameters against the **best tuned simpler policy** (tuned `ParametricMarkupCFA` on empirical suites; tuned `CaveInventoryVFA` on synthetic), not merely against untuned `StaticMarkdownPFA`.
- **Readiness gate (dashed violet)**: Stays locked (`False`) because historical 2018 open benchmarks lack live merchant telemetry, real competitor scrapes, and passing empirical Stage 2 parity.
- **Datasets & units**: `MSOM` (JD.com *Manufacturing & Service Operations Management* 2020 challenge), `FRN-50K` (FreshRetailNet-50K), and `MB` (megabytes).
- **Policy & evaluation abbreviations**: `UMF` (Universal Modeling Framework), `CFA` (Cost Function Approximation), `BOED` (Bayesian Optimal Experimental Design), `VFA` (Value Function Approximation), `CAVE` (Concave Adaptive Value Estimation), `LP-CFA` (`LP` = Linear Programming), `CRN` (Common Random Numbers), and `OOS` (Out-Of-Stock during censoring; Out-Of-Sample in held-out evaluation).
- **Calibration abbreviations**: `DFM` (Dynamic Factor Model), `PCA` (Principal Component Analysis), `MinT` (Minimum Trace hierarchical reconciliation), `VAR1` / `VAR(1)` (first-order Vector Autoregression), and `DEFF` (Kish Design Effect).

#### Where to read the code
- ETL adapter: [`src/kallisto_flash_pricing/infrastructure/adapters/empirical_etl_adapter.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/empirical_etl_adapter.py)
- CRN evaluation and parity: [`src/kallisto_flash_pricing/core/services/decision_factory_service.py`](../../src/kallisto_flash_pricing/core/services/decision_factory_service.py)
- Ingestion & manifest scripts: [`scripts/fetch_empirical_datasets.py`](../../scripts/fetch_empirical_datasets.py), [`data/fixtures/empirical_ingestion_manifest_v1.json`](../../data/fixtures/empirical_ingestion_manifest_v1.json)
