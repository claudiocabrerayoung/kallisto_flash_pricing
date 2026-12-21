# 11 — Wuhan Co-Location Topology & Two-Echelon Fulfillment Graph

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

### Why this matters
Logical inventory nodes and physical warehouses are not always one-to-one. By keeping `POOL_0_NATIONAL` (`z = 0`) logically distinct from `ZONE_3_CENTRAL_WUHAN` (`z = 3`) while mapping both onto physical campus `g = 2`, the model captures cheaper reserve holding (`0.08` vs `0.15 CNY/u/hr`) and bulk pick costs (`1.20` vs `1.50 CNY/u`) without inventing fake inter-city freight between two accounts sitting inside the same building.

### Legend & key terms
- **`z in {0..5}`**: Logical fulfillment accounts (`0` = national reserve pool, `1..5` = regional forward zones).
- **`g in {0..4}`**: Physical geodesic warehouse campuses connected by the surjection `phi(z)`.
- **`D_{0,3} = 0.00 km`**: Co-location identity ensuring zero transfer distance between Pool 0 and Wuhan.
- **`h`, `pick`, `ship`**: Per-unit hourly holding cost, picking cost, and outbound shipping cost from `KallistoTariffSchedule`.
- **Pool fallback**: Orders ship locally (`8.00 CNY`) when possible and only fall back to Pool 0 (`15.00 CNY`) with customer consent (`34.89%` empirical JD.com cross-DC fallback rate).
- **`KKT`**: Karush-Kuhn-Tucker optimality conditions governing priority-weighted water-filling allocations from Pool 0.

### Where to read the code
- Topology & surjection: [`src/kallisto_flash_pricing/core/domain/topology.py`](../../src/kallisto_flash_pricing/core/domain/topology.py)
- Single-source tariffs: [`src/kallisto_flash_pricing/core/domain/constants.py`](../../src/kallisto_flash_pricing/core/domain/constants.py)
- Topology tests: [`tests/test_domain_entities.py`](../../tests/test_domain_entities.py)
