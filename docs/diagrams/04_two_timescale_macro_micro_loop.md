# 04 — Two-Timescale Macro and Micro Operational Loop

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

### Why this matters
Financially, one of the easiest mistakes in a coupled macro/micro simulator is double-counting holding costs on every arrival tick instead of once per hour — which inflates holding expenses by up to `3,600x`. Similarly, updating the customer reference price anchor and settling inventory holding strictly after all arrivals `n = 1..N_t` finish keeps the accounting honest and prevents future demand from leaking into the current hour's pricing decision.

### Legend & key terms
- **`t in 0..23`**: Hourly macro strategy epochs across the 24-hour flash campaign (`tau = 0`).
- **`n in 1..N_t` at tick `tau_n`**: Individual customer arrivals inside hour `t`, generated step-by-step from the post-decision state.
- **`d_{t,i}` / `q_{t,z,i}`**: Discrete markdown depth committed for SKU `i` and integer units requested from Pool 0 to zone `z`.
- **`propensity`**: Logging probability in `(0, 1]` attached to the macro action for clean offline evaluation.
- **`F_{t,n,i} = 1`**: Principal ASC 606 revenue recognition trigger fired only on confirmed dispatch.
- **`ASC 330 NRV write-down`**: End-of-campaign valuation of unsold midnight stock at salvage value (`0.35 * base_price < 0.45 * base_price` COGS).
- **Policy & math abbreviations**: `PFA` (Policy Function Approximation), `CFA` (Cost Function Approximation), `VFA` (Value Function Approximation), `LP-CFA` (`LP` = Linear Programming receding-horizon lookahead), `KKT` (Karush-Kuhn-Tucker water-filling optimality), `GAAP` (Generally Accepted Accounting Principles), and `SHA-256` (Secure Hash Algorithm 256-bit).

### Where to read the code
- System model: [`src/kallisto_flash_pricing/core/domain/umf_engine.py`](../../src/kallisto_flash_pricing/core/domain/umf_engine.py)
- Accounting service: [`src/kallisto_flash_pricing/core/services/gaap_accounting_service.py`](../../src/kallisto_flash_pricing/core/services/gaap_accounting_service.py)
- Holding test: [`tests/test_umf_gaap_and_epistemic_kernels.py`](../../tests/test_umf_gaap_and_epistemic_kernels.py)
