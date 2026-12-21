# 01 — System Context & Runtime Boundaries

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

### Why this matters
Before looking at pricing equations, it helps to draw the outer boundary of what actually runs here and where external data enters. External inputs come in through a strict HTTP/parser perimeter, core decisions depend only on pure Python primitives vendored inside the repository, and DuckDB sits cleanly on the storage side. That separation makes it straightforward to test against open academic benchmarks locally while keeping the readiness gate closed until real merchant traffic is connected.

### Legend & key terms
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

### Where to read the code
- API adapter: [`src/kallisto_flash_pricing/infrastructure/adapters/api/main.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/api/main.py)
- Vendored primitives: [`src/kallisto_flash_pricing/_kernels/README.md`](../../src/kallisto_flash_pricing/_kernels/README.md)
- DuckDB spine: [`src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py)
