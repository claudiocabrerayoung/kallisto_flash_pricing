# 05 — Sequential Decision 5-Tuple & Module Lifecycle Map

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

### Why this matters
Mapping sequential decisions into Warren Powell's 5-tuple (`S_t, x_t, W_{t+1}, S^M, C`) keeps state, actions, shocks, and rewards cleanly separated — and separating *which* modules actually run inside the hourly loop from *which* ones serve SRE monitoring, counterfactual API routes, or offline diagnostics avoids pretending unused estimators are driving live prices.

### Legend & key terms
- **`S_t = (R_t, I_t, B_t)`**: Physical resource state (stock), deterministic information (prices, anchors), and belief state (rates, elasticities).
- **`S^x_t`**: Post-decision state right after committing markdowns and pool-to-zone transfers, before new demand arrives.
- **Blue (`CTRL`)**: Modules actively invoked during policy decisions inside the hourly simulator.
- **Green (`SREAPI` / `O3`)**: Modules serving SRE monitoring, the counterfactual HTTP route, or tournament evaluation.
- **Dashed violet (`OFFLINE`)**: Six standalone diagnostic utilities grouped in `epistemic_belief_service.py`, intentionally outside the inner loop.
- **Amber (`ETL` / `event`)**: Exogenous shocks, reward accounting, and offline calibration models.
- **Policy & optimization abbreviations**: `CFA` (Cost Function Approximation), `VFA` (Value Function Approximation), `LP-CFA` (`LP` = Linear Programming), `BOED` (Bayesian Optimal Experimental Design), `KKT` (Karush-Kuhn-Tucker), and `CRN` (Common Random Numbers).
- **Accounting abbreviations**: `GAAP ASC 606` (revenue recognition upon transfer of control) and `ABC` (Activity-Based Costing).
- **Statistical & econometric abbreviations**: `OPE` (Off-Policy Evaluation), `SWITCH-DR` (adaptive switch `DR` = Doubly Robust estimator), `SMC` (Sequential Monte Carlo), `PCA` (Principal Component Analysis), `MinT` (Minimum Trace hierarchical reconciliation), `VAR(1)` (first-order Vector Autoregression), `POT-GPD` (Peaks-Over-Threshold Generalized Pareto Distribution), `OT` (Optimal Transport), `EVE` (Economic Value Estimation), `CIF` (Cumulative Incidence Function), and `Tobit EM` (Expectation-Maximization for censored Tobit demand).

### Where to read the code
- UMF engine: [`src/kallisto_flash_pricing/core/domain/umf_engine.py`](../../src/kallisto_flash_pricing/core/domain/umf_engine.py)
- Offline diagnostics: [`src/kallisto_flash_pricing/core/services/epistemic_belief_service.py`](../../src/kallisto_flash_pricing/core/services/epistemic_belief_service.py)
- CRN evaluation and parity: [`src/kallisto_flash_pricing/core/services/decision_factory_service.py`](../../src/kallisto_flash_pricing/core/services/decision_factory_service.py)
