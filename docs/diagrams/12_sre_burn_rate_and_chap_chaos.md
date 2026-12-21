# 12 — SRE Multi-Window Burn-Rate Gates & Chaos Harness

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

### Why this matters
Alerting on single raw error counts creates noise during brief spikes and misses slow degradation. Multi-window error-budget burn rates (from the Google SRE Workbook) detect both sudden outages and sustained latency drift, automatically degrading pricing control to `StaticMarkdownPFA` and returning `HTTP 503` on checkouts when safety budgets breach. The chaos runner proves those protections actually work by pitting the shielded system against an unshielded negative control.

### Legend & key terms
- **27-field telemetry event**: Wide structured event capturing order context, saga steps, latency, zone, and policy decision metadata.
- **`1.5x` / `6.0x` / `14.4x` burn rates**: Escalating speed at which the error budget is consumed across short/long rolling windows (`5m/1h` fast burn pages and opens the circuit).
- **`4/4` vs `0/4` negative control**: All four fault scenarios preserve invariants when shields are active, and all four fail when guards are deliberately bypassed.
- **Additional terms**: `SRE` (Site Reliability Engineering), `ChAP` (Chaos Automation Platform), and `PFA` (Policy Function Approximation fallback policy).

### Where to read the code
- SRE gate & chaos runner: [`src/kallisto_flash_pricing/core/services/sre_chaos_service.py`](../../src/kallisto_flash_pricing/core/services/sre_chaos_service.py)
- Chaos integration test: [`tests/test_saga_occ_sre_and_chap.py`](../../tests/test_saga_occ_sre_and_chap.py)
- Health routes: [`src/kallisto_flash_pricing/infrastructure/adapters/api/main.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/api/main.py)
