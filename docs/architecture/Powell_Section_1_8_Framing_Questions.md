# Project Kallisto (`kallisto_flash_pricing`) — The 3 Core Framing Questions
*Warren B. Powell Section 1.8 Framing Protocol: Core Decisions $x_{t,\tau}$, The 12 Classes of Uncertainty $W_{t,\tau+1}$, & The Hierarchical Metric Pyramid $\mathcal{M}$*

> **Scope**: Mathematical & Strategic Problem Framing  
> **Companion Narrative**: [Powell_Section_1_8_Operational_Narrative.md](Powell_Section_1_8_Operational_Narrative.md)  
> **Primary Formulation ID**: `FORM-01` — *Flash-Sale Markdown Optimization & Multi-Zone Virtual Allotment Control*  
> **Theoretical Baselines**: Warren B. Powell (*Reinforcement Learning and Stochastic Optimization*, Wiley 2022; *Bridging Decision Problems: Volume I*, 2026, Chapters 3–5 & Section 1.8), Robert L. Phillips (2021), Daniel Kahneman & Amos Tversky (1979), Sunil Chopra (2019), Hector Garcia-Molina & Kenneth Salem (1987), Michel Balinski & H. Peyton Young (1982), James Durbin & Siem Jan Koopman (2012), Nicolas Chopin & Omiros Papaspiliopoulos (2020), Burr Settles (2012), Xun Huan, Jayanth Jagalur, & Youssef Marzouk (2024), and Adam DeJans Jr. (*Decisions Under Uncertainty*, 2026).

---

## 1. Executive Synthesis: From Operational Reality to the UMF 5-Tuple

In sequential pricing and inventory problems, jumping straight into solver selection makes it easy to optimize the wrong objective or hide unmodeled constraints. Before comparing algorithms, this document separates what we control, what remains uncertain, and how we keep score, mapping Warren B. Powell's **Three Core Framing Questions** onto the **Universal Modeling Framework (UMF)** 5-tuple (verified programmatically by `KallistoOperationalFraming.audit_method_neutral_frame()` against the 5-box UMF taxonomy and 6 common framing failure modes; Powell, 2022; DeJans Jr., 2025, 2026):

$$\text{Flash-Sale Omnichannel Retail} \xrightarrow[\text{Framing Protocol}]{\text{Powell Section 1.8}} \begin{pmatrix} \text{Q1: Core Decisions } x_{t,\tau} \in \mathcal{X}(S_{t,\tau}) \\ \text{Q2: 12 Classes of Uncertainty } W_{t,\tau+1} \\ \text{Q3: Hierarchical Metric Pyramid } \mathcal{M} \end{pmatrix} \xrightarrow[\text{Formalize}]{\text{UMF 5-Tuple}} \left( S_{t,\tau}, x_{t,\tau}, W_{t,\tau+1}, S^M, C(S_{t,\tau}, x_{t,\tau}) \right)$$

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
graph TD
    subgraph S_FRAMING["Warren Powell Section 1.8 Framing Protocol for Project Kallisto"]
        Q1["Question 1: Core Decisions x_{t,tau} (Markdowns, KKT Hamilton Allotments, OCC Leases, 4-Step Sagas)"]
        Q2["Question 2: 12 Classes of Uncertainty W_{t,tau+1} (Arrivals, Loss Aversion, Rival Undercuts, Faults)"]
        Q3["Question 3: Hierarchical Metric Pyramid M (Apex GAAP ASC 606/330, p95 Overhang, 4 Guardrails)"]
    end

    UMF["Powell UMF 5-Tuple: S_{t,tau} = (R, I, B) | x_{t,tau} in X(S) | W_{t,tau+1} | S^M | C(S, x)"]

    Q1 --> UMF
    Q2 --> UMF
    Q3 --> UMF
```

**Diagram key:** `UMF` = Universal Modeling Framework; `S_{t,tau} = (R, I, B)` = pre-decision state (physical resources, deterministic information, epistemic beliefs); `x_{t,tau} in X(S)` = feasible decisions; `W_{t,tau+1}` = exogenous shocks arriving after decisions; `S^M` = transition function; `C(S, x)` = contribution/cost function; `KKT` = Karush-Kuhn-Tucker water-filling optimality; `OCC` = Optimistic Concurrency Control; `GAAP ASC 606/330` = revenue-recognition and inventory-valuation standards; `p95` = 95th percentile.

The resulting mathematical system is embedded within a **single-writer algorithmic controller** acting as a legal **GAAP ASC 606 Principal**, anchored to a `45`-table DuckDB analytical spine (Migrations `001+002+003`) and a tip-bound Haber-Stornetta SHA-256 event ledger.

---

## 2. Framing Question 1: The Core Decisions ($x_{t,\tau}$)

> **Framing Question 1**:  
> *What decisions are made, across which timescales, by which controller, and what information is available when each decision is committed?*

### 2.1 Two-Timescale Endogenous Decision Vector Taxonomy

The system decomposes decision-making across two coupled temporal resolutions over the finite 24-hour campaign horizon ($t \in \{0..23\}$ macro hours; $\tau \in \{1..3600\}$ clock ticks per hour; discrete customer arrivals $n \in \{1..N_t\}$):
1. **Macro-Epoch Decisions ($t \in \{0..23\}, \tau = 0$)**: Margin-safe discrete markdown commitments, KKT priority-weighted breakpoint water-filling with Hamilton integer projection, CAVE concave value slope leveling, and end-of-hour market-anchored reference-price evolution.
2. **Micro-Step Decisions (arrivals $n \in \{1..N_t\}$ occurring at clock ticks $\tau_n \in \{1..3600\}$)**: Perimeter order parsing (`FlashSaleOrderParser`), local vs. Pool 0 fallback routing ($u_{t,n}$), sharded OCC `CompareAndSet` soft-hold lease allocation ($x^{\text{hold}}_{t,n,z,i}$), 4-step Garcia-Molina checkout saga (`T1..T4`), rollback ($x^{\text{rollback}}_{t,n,z,i}$), and carrier manifest emission ($F_{t,n,i} = 1$).

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
graph TD
    subgraph D_MACRO["1. Macro-Epoch Decisions (t in {0..23}, tau = 0: Hourly Boundary)"]
        D1["Margin-Safe Markdown Commitment: d_{t,i} in {0.0, 0.1, 0.2, 0.3, 0.4}"]
        D2["Market-Anchored Reference Update: r_{t+1,i} with eta = 0.85, w_c = 0.30"]
        D3["KKT Hamilton Water-Filling Allotment: A_{t,z,i} from Pool 0 to Zones 1..5"]
        D4["CAVE Concave Slope Leveling: PiecewiseLinearCaveApproximator"]
        D5["Single-Accrual End-of-Hour Holding Cost: h_z * R^{end}_{t,z,i} (INV-05)"]
    end

    subgraph D_MICRO["2. Micro-Step Decisions (arrivals n in {1..N_t}, ticks tau_n in {1..3600})"]
        D6["FlashSaleOrderParser Gate: 1 <= q <= 10, Zone z in {1..5}, Price Parity"]
        D7["Order Routing u_{t,n} in {ROUTE_LOCAL, ROUTE_POOL_FALLBACK, REJECT_CENSORED}"]
        D8["OCC Soft-Hold Reservation: R^{alloc}_{t,n,z,i} += q"]
        D9["4-Step Saga: T1 try_reserve_cas -> T2 authorize_hold -> T3 reserve_pick_slot -> T4 book_manifest"]
        D10["Reverse Compensation: C3 release_pick_slot -> C2 void_or_refund -> C1 rollback_soft_hold_cas"]
        D11["GAAP ASC 606 Dispatch Confirmation: F_{t,n,i} in {0, 1}"]
    end

    D_MACRO --> D_MICRO
```

**Diagram key:** `CAVE` = Concave Adaptive Value Estimation (piecewise-linear value slopes); `KKT` = Karush-Kuhn-Tucker weighted rationing; `OCC` / `CAS` = Optimistic Concurrency Control using Compare-And-Swap shard updates; `WMS` = Warehouse Management System; `T1..T4` = forward checkout steps (soft-hold, payment, pick slot, carrier manifest); `C3 -> C2 -> C1` = reverse LIFO compensation steps on fault; `ASC 606` = revenue recognition upon transfer of control; `INV-05` = single end-of-hour holding accrual.

#### Table 2.1: Complete Endogenous Decision Variable Dictionary ($x_{t,\tau} \in \mathcal{X}(S_{t,\tau})$)

| Decision Block | Mathematical Symbol | Domain & Lattice | Timescale | Physical & Operational Meaning | Codebase Implementation |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **1. Promotional Markdown Depth** | $d_{t,i}$ | $\mathcal{D} = \{0.0, 0.1, 0.2, 0.3, 0.4\}$ | Macro ($t, 0$) | Margin-safe discrete discount fraction committed for SKU $i$ at hour $t$. | [`MarkdownLadderCommitment`](../../src/kallisto_flash_pricing/core/domain/pricing_domain.py) |
| **2. Effective Unit Selling Price** | $p_{t,i}$ | $\mathbb{R}_{> 0}$ (`CNY`) | Macro ($t, 0$) | Price offered during hour $t$: $p_{t,i} = p_{0,i}(1 - d_{t,i})$. | [`MarkdownLadderCommitment`](../../src/kallisto_flash_pricing/core/domain/pricing_domain.py) |
| **3. Market-Anchored Reference** | $r_{t+1,i}$ | $\mathbb{R}_{> 0}$ (`CNY`) | Macro ($t, 0$) | Smoothed anchor blending own price & rival undercut ($\eta = 0.85, w_c = 0.30$). | [`ReferencePriceState`](../../src/kallisto_flash_pricing/core/domain/pricing_domain.py) |
| **4. Inter-Zone Allotment Rationing** | $A_{t,z,i}$ | $\mathbb{N}_0$ (`units`) | Macro ($t, 0$) | Exact KKT water-filling + Hamilton integer transfer from Pool 0 to Zone $z \in \{1..5\}$. | [`compute_hamilton_water_filling`](../../src/kallisto_flash_pricing/core/domain/allotment_domain.py) |
| **5. CAVE Marginal Value Slopes** | $v_{t,z,i}^{(k)}$ | $\mathbb{R}_{\ge 0}$ (`CNY/unit`) | Macro ($t, 0$) | Non-increasing piecewise-linear value curve slopes (vendored `adp_solvers.py`). | [`CaveInventoryVFA`](../../src/kallisto_flash_pricing/core/domain/policies/vfa.py) |
| **6. Micro-Step Order Routing** | $u_{t,n}$ | $\{\text{LOCAL}, \text{POOL}, \text{REJECT}\}$ | Micro ($t, n$ at $\tau_n$) | Routing path selected from zone ATP and fallback consent. | [`FlashPricingService`](../../src/kallisto_flash_pricing/core/services/flash_pricing_service.py) |
| **7. Soft-Hold Lease Allocation** | $x^{\text{hold}}_{t,n,z,i}$ | $\{0, q\}$ (`units`) | Micro ($t, n$ at $\tau_n$) | Sharded OCC reservation locking $q$ units: $R^{\text{alloc}} \mathrel{+}= q$. | [`ZoneAllotmentState`](../../src/kallisto_flash_pricing/core/domain/allotment_domain.py) |
| **8. Saga Compensating Rollback** | $x^{\text{rollback}}_{t,n,z,i}$ | $\{0, q\}$ (`units`) | Micro ($t, n$ at $\tau_n$) | Soft-hold release upon payment/WMS/carrier fault (`C3->C2->C1`). | [`ZoneAllotmentState`](../../src/kallisto_flash_pricing/core/domain/allotment_domain.py) |
| **9. Physical Dispatch Commitment** | $F_{t,n,i}$ | $\{0, 1\}$ | Micro ($t, n$ at $\tau_n$) | Carrier manifest confirmation (`book_manifest`) recognizing ASC 606 revenue. | [`ZoneAllotmentState`](../../src/kallisto_flash_pricing/core/domain/allotment_domain.py) |

### 2.2 Feasible Action Space $\mathcal{X}(S_{t,\tau})$: The 6 Governing Constraint Families

1. **Monotonic Markdown Trajectory Guard (`INV-02`):** $d_{t,i} \ge d_{t-1,i}$ for all $i \in \mathcal{P}, t \in \{1..23\}$.
2. **Bounded Hourly Markdown Drop (`INV-02`):** $d_{t,i} - d_{t-1,i} \le \Delta d_{\max} = 0.20$.
3. **Discrete Margin-Safe Promotional Tier Set (`INV-02` + `FlashActionShield`):** $d_{t,i} \in \mathcal{D} = \{0.00, 0.10, 0.20, 0.30, 0.40\}$ filtered by `margin_safe_markdown_tiers` (local-zone unclamped unit contribution $\ge 0$, always keeping identity $d_{t-1,i}$).
4. **Exact Virtual Pool-to-Zone Mass & Integer Conservation (`INV-03`):** $\sum_{z=1}^{5} A_{t,z,i} = \min(R_{t,0,0,i}, \sum_{z=1}^5 \hat{A}_{t,z,i})$, $A_{t,z,i} \in \mathbb{N}_0$, with priority-weight KKT rule $a^*_z(\nu^*) = \max(0, \min(\hat{A}_{t,z,i}, \hat{A}_{t,z,i} - \nu^*/w_z))$.
5. **Non-Negative Available-To-Promise (`INV-09`):** $\text{ATP}_{t,\tau,z,i} = R_{t,\tau,z,i} - R^{\text{allocated}}_{t,\tau,z,i} \ge 0$.
6. **Perimeter Order Quantity & Geolocation Bounds (`INV-11`):** $1 \le q_{t,n} \le 10$, $z_{\text{cust}} \in \{1..5\}$, China geo-box $[15, 55] \times [70, 140]$, 5-digit ASCII postal prefix, $|p_{\text{eff}} - p_0(1-d)| \le 0.02$.

### 2.3 Non-Anticipativity & Single-Writer Decision Authority

All pricing and allotment actions are computed exclusively by the single-writer controller and satisfy strict filtration non-anticipativity:
$$x_{t,\tau} = X^\pi(S_{t,\tau}) \in \mathcal{F}_{t,\tau} = \sigma\left(S_{0,0}, x_{0,0}, W_{0,1}, \dots, S_{t,\tau}\right)$$
Verified programmatically via future-CRN mutation tests on `RollingHorizonDLA` (`test_crn_price_elasticity_and_causal_non_anticipativity`).

---

## 3. Framing Question 2: The 12 Canonical Classes of Uncertainty ($W_{t,\tau+1}$)

> **Framing Question 2**:  
> *What specific random variables impact flash-crowd arrivals, customer choice, competitor pricing, logistics execution, parameter inference, and algorithmic stability across the 24-hour horizon?*

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
graph TD
    subgraph U_ALL["Powell's 12 Canonical Classes of Uncertainty in Project Kallisto"]
        subgraph U_GRP1["Classes 1-4: Observation, Information, Forecast and Belief"]
            U1["1. EXOGENOUS: Arrivals N_t, Qty q, Rival Scrapes p^{comp}, Fallback xi^{pool}"]
            U2["2. OBSERVATIONAL: Geo Jitter, Postal Noise, Scrape Confidence kappa"]
            U3["3. PROGNOSTIC: Diurnal Shape Drift, Countdown Urgency Forecast Error"]
            U4["4. INFERENTIAL: Tobit Elasticity and Chopin SMC Surge Particle Covariance"]
        end

        subgraph U_GRP2["Classes 5-8: Experimentation, Modeling, Transition and Execution"]
            U5["5. EXPERIMENTAL: Censored Active Learning and BOED CFA D-Optimality"]
            U6["6. MODEL: Log-Linear Choice Approx, Discrete Tier Quantization, FRN50K Transfer"]
            U7["7. TRANSITIONAL: Pick Breakage, Transit Loss, Soft-Hold Lease Expiry"]
            U8["8. IMPLEMENTATION: Micro Checkout p99 Overrun (> 1500 us), WMS Queue Delays"]
        end

        subgraph U_GRP3["Classes 9-12: Messaging, Numerical, Strategic and External"]
            U9["9. COMMUNICATION: Edge-to-DuckDB Latency, Payment Webhook Drops"]
            U10["10. ALGORITHMIC: Hamilton Tie-Breaking, SMC Resampling Variance"]
            U11["11. GOAL: Dynamic Margin vs. Overhang/Brand Lagrangian Weights"]
            U12["12. ENVIRONMENTAL: Viral Surge, Rival Blitz, Regional Carrier Outage"]
        end
    end
```

**Diagram key:** `SMC` = Sequential Monte Carlo (particle filtering for latent surge intensity); `BOED` = Bayesian Optimal Experimental Design; `CFA` = Cost Function Approximation; `FRN50K` = FreshRetailNet-50K stockout-censored retail dataset; `p95` / `p99` = 95th/99th percentile tail bounds; `WMS` = Warehouse Management System; `ESS` = Effective Sample Size; `OT` = Optimal Transport drift detection.

### Table 3.1: 12-Class Uncertainty Mapping & Mitigation Matrix

| # | Powell `UncertaintyClass` | Mathematical Symbol | UMF Boundary Impact | E-Commerce Domain Manifestation | Mitigation in `kallisto_flash_pricing` |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **1** | **`EXOGENOUS`** | $W_{t,\tau+1}$ | Enters $S^M(S, x, W)$ after $x$ | Arrivals, quantities, rival undercuts, fallback choices | Price-agnostic CRN quantile paths via Poisson PPF |
| **2** | **`OBSERVATIONAL`** | $\tilde{S}_{t,\tau} = S_{t,\tau} + \epsilon^{\text{obs}}$ | Corrupts location & scrape inputs | GPS jitter, postal noise, scrape confidence $\kappa$ | `FlashSaleOrderParser` + `CompetitorPriceScrape` |
| **3** | **`PROGNOSTIC`** | $\hat{W}_{t+h\mid t} - W_{t+h}$ | Forecast error over $H - t$ | Diurnal wave & countdown surge errors | `DynamicFactorModel.extract_factors` (Durbin-Koopman) |
| **4** | **`INFERENTIAL`** | $\Sigma_{B,t}$ in $B_t$ | Posterior covariance over latent state | Censored elasticity & viral surge intensity | Gaussian + `log1p` Tobit EM, `BootstrapParticleFilter`, `CensoredDemandActiveLearner` |
| **5** | **`EXPERIMENTAL`** | $\vec{\theta} \in \Theta_{\text{CFA}}$ | Active learning over parameters | Exploration vs. exploitation under censorship | `CFABayesianOEDOptimizer` + `WeightedBayesLinearDesignCriterion` |
| **6** | **`MODEL`** | $\Delta S^M, \Delta C(S,x)$ | Simulator vs. reality mismatch | Discrete tiers, cross-vertical FRN-50K transfer | `TwoStageSimulatorParityAuditor` + 5-world stress matrix |
| **7** | **`TRANSITIONAL`** | $\delta^{\text{shrink}}_{z,i}, \tau_{\text{lease}}$ | Loss during state evolution | Breakage, transit loss, expired soft holds | Explicit fault rate + Saga rollback `C3->C2->C1` |
| **8** | **`IMPLEMENTATION`** | $\tilde{x}_{t,\tau} - x^*_{t,\tau}$ | Execution latency overrun | Micro checkout $> 1{,}500\,\mu\text{s}$ | `KallistoSREBurnRateGate` + sharded OCC CAS |
| **9** | **`COMMUNICATION`** | $\tau^{\text{sync}}_{\text{ledger}}$ | Network partition & webhook replay | Duplicate payment callbacks, stale leader | `acl_idempotency_keys` + `FencedTransactionalOutboxCoordinator` |
| **10** | **`ALGORITHMIC`** | $\epsilon_{\text{water}}, \text{ESS}$ | Tie-breaking & particle collapse | Rounding drift, SMC weight degeneracy | Hamilton largest-remainder + systematic resampling |
| **11** | **`GOAL`** | $(\lambda_{\text{overhang}}, \lambda_{\text{brand}})$ | Margin vs. overhang vs. brand | Late clearance vs. 18% brand ceiling | Guardrail Efficient Frontier Lagrangian sweep |
| **12** | **`ENVIRONMENTAL`** | $W^{\text{macro}}_t$ | Macro external regime shifts | Viral spikes, $-35\%$ rival crash, 20% outage | `WassersteinOptimalTransportMonitor` + `KallistoChAPChaosRunner` |

---

## 4. Framing Question 3: The Hierarchical Metric Pyramid ($\mathcal{M}$)

> **Framing Question 3**:  
> *What is the single top economic metric (Average Performance), what is the primary tail-risk limit, and what are the governing operational guardrails?*

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
graph TD
    subgraph PYRAMID["The Project Kallisto Metric Pyramid (Powell, Bridging Chapter 3)"]
        APEX["Primary Objective (Average Performance, Weight = 1.0) | Expected 24h GAAP ASC 606 and ASC 330 Net Contribution Margin"]
        RISK["PRIMARY TAIL-RISK METRIC (Upper Limit, Weight = 1.0) | p95 Terminal Unsold Inventory Overhang Ratio <= 4.0%"]
        G1["Guardrail 1: Sell-Through Efficiency >= 96.0% (Weight = 0.25)"]
        G2["Guardrail 2: Brand Reference-Price Erosion <= 18.0% (Weight = 0.25)"]
        G3["Guardrail 3: Elasticity Probing Coverage >= 90.0% (Weight = 0.25)"]
        G4["Guardrail 4: Micro-Step Checkout Saga p99 <= 1,500 us (Weight = 0.25)"]
    end

    APEX --> RISK
    RISK --> G1
    RISK --> G2
    RISK --> G3
    RISK --> G4
```

**Diagram key:** `GAAP ASC 606/330` = principal dispatch revenue recognition (net of returns) and midnight salvage write-down; `p95` = 95th percentile terminal unsold inventory ratio (`<= 4.0%`); `p99` = 99th percentile pure-core micro-checkout latency budget (`<= 1,500 us`).

### 4.1 Apex Objective $C(S_{t,\tau}, x_{t,\tau})$
$$\max_{\pi \in \Pi} \mathbb{E}^{\pi} \left[ \sum_{t=0}^{23} \left( \sum_{n=1}^{N_t} \sum_{i=1}^{20} C_{t,n,i}^{\text{checkout}} - \sum_{z=0}^{5} \sum_{i=1}^{20} h_z R^{\text{end}}_{t,z,i} \right) - \sum_{z=0}^{5} \sum_{i=1}^{20} \max(0, c_i - s_i) R_{24,z,i} \right]$$

* **Single-Accrual End-of-Hour Holding (`INV-05`):** $h_0 = 0.08$, $h_z = 0.15\text{ CNY/unit/h}$ accrued strictly once per hour boundary on ending stock $R^{\text{end}}_{t,z,i}$.
* **Variable Costs & ASC 606 Return Reserve:** $\gamma_{\text{ret}} = 0.04$, `pick` = `1.20` (Pool 0) / `1.50` (Zones 1..5), `ship` = `15.00` (Pool 0) / `8.00` (Zones 1..5), `cogs` = `0.45 p_0`, `salvage` = `0.35 p_0`.

### 4.2 Primary Tail-Risk Metric & Secondary Operational Guardrails
* **p95 Terminal Unsold Overhang Ratio:** $\operatorname{VaR}_{0.95}(R_{24} / R_0) \le 0.04$ (`4.0%`).
* **Sell-Through Efficiency:** $1 - R_{24}/R_0 \ge 0.96$ (`96.0%`).
* **Brand Reference-Price Erosion:** $\max_i (p_{0,i} - r_{24,i})/p_{0,i} \le 0.18$ (`18.0%`).
* **Epistemic Elasticity Probing Coverage:** $\ge 0.90$ (`90.0%`).
* **Micro-Checkout Saga Latency Budget:** $p99 \le 1{,}500\ \mu\text{s}$.

---

## 5. Synthesis: Mapping the 3 Framing Questions to Powell's 5 Canonical Elements

| Framing Question Dimension | Powell UMF Canonical Element | Representation in `kallisto_flash_pricing` | Governing Invariants |
| :--- | :--- | :--- | :--- |
| **What information is held at epoch $(t, \tau)$?** | **1. State Variable ($S_{t,\tau}$)** | $S_{t,\tau} = (R_{t,\tau}, I_{t,\tau}, B_{t,\tau})$: physical/allocated stock, market-anchored reference, SMC/DFM/Tobit/Beta beliefs | `INV-02..INV-05`, `INV-09` |
| **What decisions are chosen?** | **2. Decision Variable ($x_{t,\tau}$)** | $x_{t,\tau} = (d_{t,i}, A_{t,z,i}, u_{t,n}, x^{\text{hold}}_{t,n,z,i}, x^{\text{rollback}}_{t,n,z,i}, F_{t,n,i})$ + OPE propensity $\in (0, 1]$ | `INV-02`, `INV-03`, `INV-10`, `INV-11` |
| **What unknowns arrive after $x_{t,\tau}$?** | **3. Exogenous Information ($W_{t,\tau+1}$)** | 12 Classes of Uncertainty via CRN quantiles + causal shock realization | `INV-13`, `INV-14` |
| **How does the state evolve?** | **4. Transition Function ($S^M$)** | Stock depletion, `update_with_market_observation`, end-of-hour holding, Bayesian updates | `INV-03..INV-05`, `INV-12` |
| **How is performance evaluated?** | **5. Objective Function ($C(S, x)$)** | Apex GAAP ASC 606 and ASC 330 Net Contribution Margin, p95 overhang $\le 4\%$, 4 guardrails | `INV-06`, `INV-15`, `INV-16` |

---

## 6. Architectural Boundary & Governance Guarantees

1. **Zero Cloud Lock-In (`INV-01`):** Pure `core/` and `application/` with zero `infrastructure/` imports and zero external private-repository dependencies.
2. **Alexis King Perimeter Gate (`INV-11`):** Closed Pydantic `extra="forbid"` schemas + `FlashSaleOrderParser` ASCII/SQLi/CRLF/bool/NaN/qty/price defense.
3. **Parity-First CRN Evaluation Governance:** `MethodNeutralFrameValidator`, classical Gaussian and shifted `log1p` Log-Normal Tobit EM de-censoring, non-tautological `TwoStageSimulatorParityAuditor`, equal 4-point train-split tuning budgets (`CFA`/`VFA`/`LP-CFA`), single-shot `HeldOutVaultReferee`, 5-world stress matrix, and Guardrail Efficient Frontier (Powell, 2022; Tobin, 1958; Dempster et al., 1977; DeJans Jr., 2025, 2026).
4. **Production Readiness Gate (`INV-16`):** Separates `SYNTHETIC_CALIBRATION_CATALOG_V1` (`EVSI=0`), `EMPIRICAL_OPEN_BENCHMARK_JD_MSOM_2020_FRN50K` (historical 2018 vintage, `0` competitor scrapes, `prod=False`), and live 2026+ merchant production streams.
