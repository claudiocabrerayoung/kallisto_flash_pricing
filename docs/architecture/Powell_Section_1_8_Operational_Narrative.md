# Project Kallisto (`kallisto_flash_pricing`): Powell Section 1.8 Operational Narrative

> **Mathematical & Architectural Standard:** Warren B. Powell, *Reinforcement Learning and Stochastic Optimization: A Unified Framework for Sequential Decisions* (Wiley, 2022), **Section 1.8: "How to Write a Sequential Decision Problem"**  
> **Primary Formulation ID:** `FORM-01` — *Flash-Sale Markdown Optimization & Multi-Zone Virtual Allotment Control*  
> **Domain Literature Anchors:** Robert L. Phillips (2021) *Pricing and Revenue Optimization*, Daniel Kahneman & Amos Tversky (1979) *Prospect Theory*, Sunil Chopra (2019) *Supply Chain Management*, Hector Garcia-Molina & Kenneth Salem (1987) *Sagas*, Alex Petrov (2019) *Database Internals*, Michel Balinski & H. Peyton Young (1982) *Fair Representation*, James Durbin & Siem Jan Koopman (2012) *Time Series Analysis by State Space Methods*, Nicolas Chopin & Omiros Papaspiliopoulos (2020) *An Introduction to Sequential Monte Carlo*, Burr Settles (2012) *Active Learning*, Xun Huan, Jayanth Jagalur, & Youssef Marzouk (2024) *Bayesian Optimal Experimental Design*, James Tobin (1958) & A. P. Dempster, N. M. Laird, & D. B. Rubin (1977) *Tobit EM*, and Adam DeJans Jr. (2025, 2026) *Rethinking MILP as a Policy* / *Decisions Under Uncertainty* (44-slide practitioner mini-course).

---

## 1. Scope, Operating Role & Legal Accounting Boundary

`kallisto_flash_pricing` is a single-writer flash-sale markdown and inventory allotment controller for finite-horizon ($H = 24\text{ hours}$) online campaigns. Thinking about the problem in layers keeps the pieces connected: strategically, markdown discipline protects brand positioning; operationally, regional allocation and checkout recovery keep inventory honest under bursts; financially, principal accounting tracks real contribution after returns, holding, and salvage; and on the ML side, cleaner states and de-censored demand give policies signal rather than noise.

When a flash-sale event launches at macro-epoch $t = 0$, a fixed initial allotment of $P = 20$ hero SKUs ($i \in \mathcal{P}$) is locked across the fulfillment fleet with **zero replenishment permitted** before the terminal liquidation deadline $T = 24$. Every unit remaining unsold at $t = 24$ suffers severe post-campaign salvage write-downs, while every premature deep markdown erodes both current unit margin and the customer population's behavioral reference price anchor $r_{t,i}$ for future campaigns.

### Legal & Financial Accounting Boundary (GAAP ASC 606 Principal & ASC 330)
Unlike third-party marketplace aggregators that collect only net brokerage commissions, the `kallisto_flash_pricing` enterprise holds **physical title, warehouse custody, shrinkage liability, and pricing authority** over all promotional inventory prior to customer handoff:
1. **GAAP ASC 606 Principal Status:** The controller acts as a legal **Principal** (`PrincipalAgentEvaluator`). Gross transaction revenue is recognized strictly at the customer arrival event $(t, n)$ (occurring at intra-hour tick $\tau_n \in \{1..3600\}$) when physical carrier manifest confirmation ($F_{t,n,i} = 1$) transfers control of the parcel to the customer—never at soft-hold cart creation or payment pre-authorization.
2. **GAAP ASC 606 Variable Consideration Constraint:** Promotional return reserves and payment chargeback allowances ($\gamma_{\text{ret}} = 0.04$) are deducted upfront via expected value constraints so cumulative recognized revenue resists subsequent reversal.
3. **GAAP ASC 330 Lower of Cost or Net Realizable Value (NRV):** Terminal unsold stock at $t = 24$ is valued strictly at its distressed liquidation salvage value $s_i = 0.35 p_{0,i} < c_i = 0.45 p_{0,i}$, directly penalizing the terminal objective for unsold inventory overhang.

---

## 2. Tripartite State Space Decomposition: $S_{t,\tau} = (R_{t,\tau}, I_{t,\tau}, B_{t,\tau})$

Following **Powell's minimal sufficient state principle (Chapter 9)**, `kallisto_flash_pricing` rejects raw historical time-series logs inside the Markov state vector and decomposes the operational state $S_{t,\tau}$ at macro-hour $t \in \{0..23\}$ and intra-hour clock tick $\tau \in \{0..3600\}$ (with customer arrival index $n \in \{1..N_t\}$) into three orthogonal, minimal sufficient partitions:

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TD
    subgraph S_t["Markov State Space S_{t,tau} = (R_{t,tau}, I_{t,tau}, B_{t,tau})"]
        direction LR
        subgraph R_t["1. Physical Resource State (R_{t,tau})"]
            R1["On-Hand Stock R_{t,tau,z,i} in N_0^{6 x 20}"]
            R2["Soft-Hold Allocated R^{alloc}_{t,tau,z,i} in N_0^{6 x 20}"]
            R3["Real-Time Available-To-Promise ATP = max(0, R - R^{alloc})"]
        end
        subgraph I_t["2. Deterministic Information State (I_{t,tau})"]
            I1["Listed Base Price Vector p_{0,i} and Unit Cost c_i"]
            I2["Active Committed Markdown Ladder d_{t,i} in {0.0, 0.1, 0.2, 0.3, 0.4}"]
            I3["Market-Anchored Reference Price r_{t,i} (eta = 0.85, w_c = 0.30)"]
            I4["Diurnal Campaign Clock (t, tau) and Remaining Horizon H - t"]
        end
        subgraph B_t["3. Epistemic Belief State (B_{t,tau})"]
            B1["Chopin SMC Latent Surge Particles {(z^{(m)}_t, w^{(m)}_t)}"]
            B2["Durbin-Koopman Kalman DFM Category Factor State (a_t, P_t)"]
            B3["Tobit EM and Settles Censored Elasticity Posteriors"]
            B4["Beta Conjugate Pool-Fallback Posteriors Beta(alpha_z, beta_z)"]
        end
    end

    R_t --> Policy["Two-Timescale Policy pi(S_{t,tau})"]
    I_t --> Policy
    B_t --> Policy
```

**Diagram key:** `R_{t,tau}` = physical on-hand and soft-hold inventory across 6 nodes and 20 SKUs; `ATP` = Available-To-Promise (`on_hand - allocated`); `I_{t,tau}` = known prices, active markdowns, and market-anchored reference price (`eta = 0.85`, `w_c = 0.30`); `B_{t,tau}` = epistemic posteriors from `SMC` (Sequential Monte Carlo surge particles), `DFM` (Durbin-Koopman Dynamic Factor Model), Tobit EM elasticity recovery, and Beta fallback beliefs.

### 2.1 Physical Resource State ($R_{t,\tau}$)
Implemented in [`ZoneAllotmentState`](../../src/kallisto_flash_pricing/core/domain/allotment_domain.py), $R_{t,\tau}$ tracks physical mass conservation across all $6$ network nodes ($z \in \{0..5\}$) and $20$ hero SKUs ($i \in \{1..20\}$):
* **Physical On-Hand Stock ($R_{t,\tau,z,i} \in \mathbb{N}_0$):** Units physically residing in warehouse racking at node $z$. Decremented **only** upon physical carrier manifest emission (`commit_dispatch`) or macro-epoch inter-zone allotment transfer.
* **Soft-Hold Allocated Stock ($R^{\text{allocated}}_{t,\tau,z,i} \in \mathbb{N}_0$):** Units temporarily locked by active in-flight checkout sagas. Incremented upon `reserve(qty)` and released upon `rollback_soft_hold(qty)` (if payment, pick-slot, or manifest fails) or `commit_dispatch(qty)`.
* **Available-To-Promise ($\text{ATP}_{t,\tau,z,i}$):** Strictly non-negative unencumbered stock governing order routing:
  $$\text{ATP}_{t,\tau,z,i} = \max\left(0, R_{t,\tau,z,i} - R^{\text{allocated}}_{t,\tau,z,i}\right) \ge 0$$

### 2.2 Deterministic Information State ($I_{t,\tau}$)
Implemented in [`MarkdownLadderCommitment`](../../src/kallisto_flash_pricing/core/domain/pricing_domain.py) and [`ReferencePriceState`](../../src/kallisto_flash_pricing/core/domain/pricing_domain.py), $I_{t,\tau}$ tracks exogenous and endogenous deterministic anchors known with certainty at decision time:
* **Base Catalog Parameters:** Regular unit price $p_{0,i} > 0$, GAAP unit procurement cost $c_i = 0.45 p_{0,i}$, terminal salvage value $s_i = 0.35 p_{0,i}$, and category membership $k(i)$.
* **Committed Hourly Markdown Depth ($d_{t,i}$):** The discrete discount fraction committed at the start of hour $t$, selected from [`MarkdownTier`](../../src/kallisto_flash_pricing/core/domain/order.py) $\mathcal{D} = \{0.00, 0.10, 0.20, 0.30, 0.40\}$ and filtered by [`margin_safe_markdown_tiers`](../../src/kallisto_flash_pricing/core/domain/umf_engine.py) (`FlashActionShield` non-negative unit margin floor, always preserving the identity hold tier $d_{t-1,i}$), yielding effective selling price $p_{t,i} = p_{0,i}(1 - d_{t,i})$.
* **Kahneman-Tversky Market-Anchored Reference Price ($r_{t,i}$):** The customer population's exponentially smoothed memory anchor evolving at each hourly boundary via smoothing factor $\eta = 0.85$ and rival anchor weight $w_c = 0.30$ (`competitor_confidence` $c_t \in (0, 1]$, $w_{\text{eff}} = w_c c_t$):
  $$p^{\text{mkt}}_{t,i} = (1 - w_{\text{eff}}) p_{t,i} + w_{\text{eff}} p^{\text{comp}}_{t,i}, \qquad r_{t+1,i} = \eta r_{t,i} + (1 - \eta) p^{\text{mkt}}_{t,i}$$

### 2.3 Epistemic Belief State ($B_{t,\tau}$)
Because true flash-sale willingness-to-pay, viral traffic surges, and stockout-censored demand are latent, $B_{t,\tau}$ maintains four posterior summaries:
1. **Chopin SMC Viral Surge Particle Cloud:** Weighted particle ensemble $\{(z_t^{(m)}, w_t^{(m)})\}_{m=1}^M$ via vendored `BootstrapParticleFilter` with systematic resampling when Effective Sample Size $\text{ESS} < M/2$.
2. **Durbin-Koopman Dynamic Factor State:** Kalman-filtered latent category demand factor vector $\hat{\alpha}_{t|t} \in \mathbb{R}^K$ and covariance $P_{t|t} \in \mathbb{R}^{K \times K}$ via vendored `DynamicFactorModel.extract_factors`.
3. **Tobit EM & Settles Censored Price-Elasticity Posteriors:** Right-censored demand de-biasing (Gaussian and strictly non-negative `log1p` Log-Normal Tobit EM) plus `CensoredDemandActiveLearner` uncertainty tracking over price sensitivity $\beta_i$.
4. **Cross-Zone Pool-Fallback Acceptance Posteriors:** Conjugate $\text{Beta}(\alpha^{\text{acc}}_{z}, \beta^{\text{acc}}_{z})$ beliefs estimating cross-DC fallback acceptance $\rho_{0 \to z}$, empirically seeded from JD.com MSOM 2020 cross-DC spillover (`0.3489 -> Beta(3.49, 6.51)` in open-benchmark mode, replacing synthetic `Beta(7.0, 3.0)`).

---

## 3. Physical & Virtual Network Topology: $1\text{ Virtual Pool} + 5\text{ Regional Zones}$

Implemented in [`FlashAllotmentTopology`](../../src/kallisto_flash_pricing/core/domain/topology.py), the fulfillment fleet consists of **6 logical inventory nodes** ($z \in \{0..5\}$) mapped onto **5 physical geographic fulfillment centroids** ($g \in \{0..4\}$) via the canonical index surjection [`echelon_to_geodesic_index`](../../src/kallisto_flash_pricing/core/domain/topology.py) $\phi: \{0..5\}_{\text{zone}} \twoheadrightarrow \{0..4\}_{\text{geo}}$:

$$\phi(z) = \begin{cases} 2 & \text{if } z = 0 \quad (\text{POOL\_0\_NATIONAL co-located at Wuhan Regional Campus}) \\ z - 1 & \text{if } z \in \{1, 2, 3, 4, 5\} \quad (\text{Regional Fulfillment Zones}) \end{cases}$$

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TB
    subgraph Campus_G2["Physical Geographic Centroid g = 2: Wuhan Central Campus (30.5928 N, 114.3055 E)"]
        Pool0["Node z = 0: POOL_0_NATIONAL (Virtual Reserve Pool) | h_0 = 0.08 CNY/u/hr | Pick = 1.20 CNY/u"]
        Zone3["Node z = 3: ZONE_3_CENTRAL_WUHAN (Forward Zone) | h_3 = 0.15 CNY/u/hr | Pick = 1.50 CNY/u"]
        Pool0 <-->|"Co-Location Identity: D_{0,3} = D_{3,0} = 0.00 km"| Zone3
    end

    Zone1["Node z = 1: ZONE_1_NORTH_BEIJING (g = 0) | h_1 = 0.15 CNY/u/hr"]
    Zone2["Node z = 2: ZONE_2_EAST_SHANGHAI (g = 1) | h_2 = 0.15 CNY/u/hr"]
    Zone4["Node z = 4: ZONE_4_SOUTH_SHENZHEN (g = 3) | h_4 = 0.15 CNY/u/hr"]
    Zone5["Node z = 5: ZONE_5_WEST_CHENGDU (g = 4) | h_5 = 0.15 CNY/u/hr"]

    Pool0 ==>|"Hourly Water-Filling Allotment A_{t,1,i}"| Zone1
    Pool0 ==>|"Hourly Water-Filling Allotment A_{t,2,i}"| Zone2
    Pool0 ==>|"Hourly Water-Filling Allotment A_{t,3,i}"| Zone3
    Pool0 ==>|"Hourly Water-Filling Allotment A_{t,4,i}"| Zone4
    Pool0 ==>|"Hourly Water-Filling Allotment A_{t,5,i}"| Zone5
```

**Diagram key:** `g = 0..4` = physical geodesic warehouse campuses (`g = 2` hosts both virtual reserve pool `z = 0` and forward Wuhan hub `z = 3`, so `D_{0,3} = 0.00 km`); `h_0 = 0.08` and `h_1..h_5 = 0.15 CNY/u/hr` = single-accrual end-of-hour holding costs; `A_{t,z,i}` = integer pool-to-zone transfers chosen hourly via KKT water-filling.

### Topological & Economic Parameters Across the 6 Nodes

| Logical Zone $z$ | Node Identifier | Virtual Pool? | Geo Cluster $g = \phi(z)$ | Coordinates $(\text{Lat}, \text{Lon})$ | Hourly Holding $h_z$ ($\text{CNY}$) | Pick Cost ($\text{CNY}$) | Base Shipping ($\text{CNY}$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`z = 0`** | `POOL_0_NATIONAL` | `True` | `g = 2` | `(30.5928, 114.3055)` | `0.08` | `1.20` | `15.00` |
| **`z = 1`** | `ZONE_1_NORTH_BEIJING` | `False` | `g = 0` | `(39.9042, 116.4074)` | `0.15` | `1.50` | `8.00` |
| **`z = 2`** | `ZONE_2_EAST_SHANGHAI` | `False` | `g = 1` | `(31.2304, 121.4737)` | `0.15` | `1.50` | `8.00` |
| **`z = 3`** | `ZONE_3_CENTRAL_WUHAN` | `False` | `g = 2` | `(30.5928, 114.3055)` | `0.15` | `1.50` | `8.00` |
| **`z = 4`** | `ZONE_4_SOUTH_SHENZHEN` | `False` | `g = 3` | `(22.5431, 114.0579)` | `0.15` | `1.50` | `8.00` |
| **`z = 5`** | `ZONE_5_WEST_CHENGDU` | `False` | `g = 4` | `(30.5728, 104.0668)` | `0.15` | `1.50` | `8.00` |

### Critical Structural Properties
1. **Exact Co-Location Identity ($D_{0,3} = D_{3,0} \equiv 0.00\text{ km}$):** Because `POOL_0_NATIONAL` ($z=0$) resides inside the bulk reserve wing of the Wuhan Central Campus ($\phi(0) = 2 = \phi(3)$), its Haversine distance to `ZONE_3_CENTRAL_WUHAN` ($z=3$) is identically zero (`topology.get_distance(0, 3) == 0.0`).
2. **Asymmetric Holding vs. Shipping Trade-Off (Chopra Multi-Echelon Pooling):** Forward regional staging ($z \in \{1..5\}$) incurs a higher hourly holding cost ($h_z = 0.15 > h_0 = 0.08\text{ CNY/unit/hour}$) and higher unit pick cost ($1.50 > 1.20\text{ CNY}$), but enables lower last-mile shipping cost ($8.00\text{ CNY}$ vs. $15.00\text{ CNY}$).

---

## 4. Two-Timescale Operational Lifecycle: Macro-Epochs $(t, \tau = 0)$ & Micro Arrivals $(t, n \in \{1..N_t\})$

Orchestrated by [`FlashPricingService`](../../src/kallisto_flash_pricing/core/services/flash_pricing_service.py) and [`KallistoCampaignOrchestrator`](../../src/kallisto_flash_pricing/application/flash_campaign_orchestrator.py), the system operates on a coupled **two-timescale clock** across the 24-hour flash sale (macro hour $t \in \{0..23\}$, intra-hour clock ticks $\tau \in \{1..3600\}$, and discrete customer arrival index $n \in \{1..N_t\}$):

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'sequence': {'htmlLabels': false}}}%%
sequenceDiagram
    autonumber
    participant Clock as "Campaign Clock (t, tau)"
    participant Macro as "Macro-Epoch Controller (tau = 0)"
    participant Gate as "Alexis King Perimeter Gate"
    participant OCC as "Sharded ATP and OCC Manager"
    participant Saga as "4-Step Garcia-Molina Saga"
    participant Ledger as "DuckDB SHA-256 Audit Spine"

    rect rgb(235, 245, 255)
    Note over Clock,Ledger: "MACRO-EPOCH BOUNDARY (t in {0..23}, tau = 0)"
    Clock->>Macro: "Trigger Hourly Boundary (t, tau = 0)"
    Macro->>Macro: "1. Update Beliefs B_t (SMC, Kalman DFM, Tobit EM)"
    Macro->>Macro: "2. Commit Margin-Safe Monotonic Markdown d_{t,i} >= d_{t-1,i}"
    Macro->>Macro: "3. Rebalance Pool 0 -> Zones 1..5 (KKT + Hamilton Water-Fill)"
    end

    rect rgb(240, 255, 240)
    Note over Clock,Ledger: "MICRO-STEP LOOP (arrivals n in {1..N_t} within ticks tau_n in {1..3600})"
    Clock->>Gate: "Incoming Raw Customer Payload (JSON / Dict)"
    Gate->>Gate: "Parse via FlashSaleOrderParser (1 <= q <= 10, Price Parity)"
    Gate->>OCC: "Route to Local Zone z in {1..5} or Pool 0 Fallback"
    OCC->>Saga: "T1: try_reserve_cas (R^{alloc} += q)"
    Saga->>Saga: "T2: authorize_hold (PaymentGatewayPort)"
    Saga->>Saga: "T3: reserve_pick_slot (WarehousePickSlotPort)"
    Saga->>Saga: "T4: book_manifest (CarrierManifestPort, F_{t,n,i} = 1)"
    alt All 4 Saga Steps Succeed
        Saga->>OCC: "commit_dispatch_cas (R -= q, R^{alloc} -= q)"
        Saga->>Ledger: "Recognize ASC 606 Revenue and Append Tip-Bound Hash"
    else Any Step Fails (T2 / T3 / T4)
        Saga->>OCC: "Reverse Compensating Rollback (C3 -> C2 -> C1)"
    end
    end

    rect rgb(255, 248, 236)
    Note over Clock,Ledger: "END-OF-HOUR SETTLEMENT (t -> t+1)"
    Macro->>Macro: "4. Realize Remaining Causal Shocks W_{t+1} (Rival Price, Faults)"
    Macro->>Macro: "5. Update Reference Price r_{t+1,i} (update_with_market_observation)"
    Macro->>Macro: "6. Accrue Holding h_z * R^{end}_{t,z,i} Strictly Once (INV-05)"
    Macro->>Ledger: "Append Tip-Bound SHA-256 Hourly Settlement Record"
    end
```

**Diagram key:** `OCC` / `CAS` = Optimistic Concurrency Control via atomic Compare-And-Swap shard leases; `SMC` / `DFM` = Sequential Monte Carlo / Dynamic Factor Model belief updates; `KKT` = Karush-Kuhn-Tucker weighted rationing; `T1..T4` = forward checkout steps (`C3 -> C2 -> C1` = reverse LIFO compensation on fault); `ASC 606` = revenue recognition on manifest dispatch; `INV-05` = single end-of-hour holding charge; `SHA-256` = cryptographic hash-chained audit ledger.

### 4.1 Macro-Epoch Boundary ($t \in \{0..23\}, \tau = 0$)
1. **Margin-Safe Monotonic Markdown Commitment ($d_{t,i}$):** Every policy filters `feasible_markdown_tiers` through `margin_safe_markdown_tiers` (`FlashActionShield.verify_macro_commitment`), blocking negative-margin tiers (e.g., `-40%` on real JD.com Hero SKU `3c79df1d80` at CNY `59.90`) while always retaining $d_{t-1,i}$:
   $$d_{t,i} \ge d_{t-1,i} \quad \text{and} \quad d_{t,i} - d_{t-1,i} \le \Delta d_{\max} = 0.20$$
2. **Exact KKT Priority-Weighted Water-Filling ($A_{t,z,i}$):** Minimizes $\frac{1}{2}\sum_{z=1}^5 w_z (\hat{A}_{t,z,i} - a_z)^2$ subject to $\sum_z a_z = R_{t,0,0,i}$ and $0 \le a_z \le \hat{A}_{t,z,i}$ via [`compute_hamilton_water_filling`](../../src/kallisto_flash_pricing/core/domain/allotment_domain.py) with breakpoints $\beta_z = \hat{A}_{t,z,i} w_z$ and KKT solution:
   $$a^*_z(\nu^*) = \max\left(0, \min\left(\hat{A}_{t,z,i},\ \hat{A}_{t,z,i} - \frac{\nu^*}{w_z}\right)\right)$$
   followed by Balinski-Young Hamilton largest-remainder integer projection (higher $w_z$ strictly protects zone $z$ from rationing cuts).
3. **Market-Anchored Reference Price Evolution:** After observing exogenous rival price $p^{\text{comp}}_{t,i}$, [`ReferencePriceState.update_with_market_observation`](../../src/kallisto_flash_pricing/core/domain/pricing_domain.py) blends own and rival prices so Kahneman-Tversky's asymmetric loss-aversion kink ($\lambda_{\text{loss}} = 2.25$) activates endogenously under rival flash undercuts.
4. **CAVE Concave Value Function Slope Leveling:** Godfrey-Powell (2001/2002) smoothing-interval expansion inside vendored `PiecewiseLinearCaveApproximator` guarantees monotonically non-increasing slopes across all inventory buckets.
5. **Single-Accrual End-of-Hour Holding Cost (`INV-05`):** Warehouse holding costs $\sum_{z=0}^5 \sum_{i \in \mathcal{P}} h_z R^{\text{end}}_{t,z,i}$ accrue strictly once at the end of macro hour $t$ (matching `KallistoSystemModel.exogenous_transition`), eliminating $3{,}600\times$ micro-tick inflation.

### 4.2 Micro-Step Execution Loop (Customer Arrivals $n \in \{1..N_t\}$)
1. **Alexis King Perimeter Gate (`Parse, Don't Validate`):** Raw payloads pass through [`FlashSaleOrderParser`](../../src/kallisto_flash_pricing/infrastructure/adapters/order_parser.py) into immutable [`FlashSaleOrder`](../../src/kallisto_flash_pricing/core/domain/order.py) value objects ($1 \le q \le 10$, $z \in [1,5]$, finite coordinates, ASCII SQLi/CRLF/null/formula rejection, exact price parity).
2. **Local Zone ATP Check & National Pool Fallback:** Primary route fulfills locally from zone $z$ (`8.00 CNY` ship); fallback routes to `POOL_0_NATIONAL` ($z=0$, `15.00 CNY` ship) only when `accepts_pool_fallback_hint` is true and Pool ATP suffices.
3. **4-Step Garcia-Molina Checkout Saga (`gateway_ports.py`):**
   * **T1 (`try_reserve_cas`):** Acquire consistent-hash OCC soft-hold lease ($R^{\text{alloc}} \mathrel{+}= q$).
   * **T2 (`authorize_hold`):** Pre-authorize customer payment via [`PaymentGatewayPort`](../../src/kallisto_flash_pricing/core/ports/gateway_ports.py). On failure: **C1** `rollback_soft_hold_cas`.
   * **T3 (`reserve_pick_slot`):** Lock pick-mezzanine slot via [`WarehousePickSlotPort`](../../src/kallisto_flash_pricing/core/ports/gateway_ports.py). On failure: **C2** `void_or_refund` $\to$ **C1** `rollback_soft_hold_cas`.
   * **T4 (`book_manifest`):** Issue carrier dispatch manifest via [`CarrierManifestPort`](../../src/kallisto_flash_pricing/core/ports/gateway_ports.py). On failure: **C3** `release_pick_slot` $\to$ **C2** `void_or_refund` $\to$ **C1** `rollback_soft_hold_cas`.
4. **GAAP ASC 606 Revenue Recognition & Tip-Bound SHA-256 Ledger:** Only when T1–T4 succeed ($F_{t,n,i} = 1$) does `commit_dispatch_cas` decrement physical stock and append a tip-bound Haber-Stornetta hash record to `kallisto_event_ledger`.

---

## 5. Taxonomy of Exogenous Shocks ($W_{t,\tau+1}$)

Following **Powell's 12 Classes of Uncertainty (Chapter 10)**, key exogenous shocks arriving after decision $x_t$ include:

| Uncertainty Class | Exogenous Shock Realization in $W_{t,\tau+1}$ | Mathematical Generating Process | Downstream State Transition Impact |
| :--- | :--- | :--- | :--- |
| **1. Bursty Flash-Crowd Arrivals** | Hourly arrival count $N_t$ and order quantity $q_{t,n} \in \{1..10\}$ | Price-elastic Poisson process via CRN PPF quantiles + empirical FRN-50K diurnal curve | Drives ATP depletion and SMC particle weight updates. |
| **2. Behavioral Reference-Price Shocks** | Asymmetric gain/loss utility around $r_{t,i}$ | Kahneman-Tversky kink with $\lambda_{\text{loss}} = 2.25$ and market-anchored $r_{t+1,i}$ | Penalizes sticker shock when rival undercuts pull $r_{t+1,i}$ below $p_{t+1,i}$. |
| **3. Competitor Price-Undercut Scrapes** | External scrape [`CompetitorPriceScrape`](../../src/kallisto_flash_pricing/core/domain/order.py) ($p^{\text{comp}}_{t,i}$) | Marked shock process (simulated $-35\%$ crash in stress/tournament runs; `0` live scrapes in open benchmark) | Pulls market anchor $r_{t+1,i}$ downward and shifts demand gap. |
| **4. Stockout Censorship & Pool Fallback** | Cross-zone acceptance $\rho_{0 \to z}$ and OOS indicator | Conjugate $\text{Beta}(\alpha_z, \beta_z)$ (seeded from JD.com `0.3489` spillover) + Tobit EM de-censoring | Updates Beta beliefs and corrects demand censoring bias. |
| **5. Distributed Infrastructure Faults** | Payment, WMS, or carrier timeouts | Seeded Bernoulli fault processes (`service_fakes.py`, `ChAP`) | Triggers deterministic reverse-order Saga compensation (`C3->C2->C1`). |

---

## 6. The Metric Pyramid & Primary Objective

Grounded in `kallisto_flash_pricing._kernels.core.bridging_framework.MetricNode`, `kallisto_flash_pricing` governs policies through a single Apex objective, primary tail-risk limit, and four operational guardrails:

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TD
    Apex["Primary Objective (Weight = 1.0) | Expected 24h GAAP ASC 606/330 Net Contribution Margin"]
    Risk["PRIMARY TAIL-RISK METRIC | p95 Terminal Unsold Inventory Overhang Ratio <= 4.0%"]
    G1["Guardrail 1: Sell-Through Efficiency >= 96.0%"]
    G2["Guardrail 2: Brand Reference-Price Erosion <= 18.0%"]
    G3["Guardrail 3: Censored Elasticity Probing Coverage >= 90.0%"]
    G4["Guardrail 4: Micro-Step Checkout Saga p99 <= 1,500 us"]

    Apex --> Risk
    Risk --> G1
    Risk --> G2
    Risk --> G3
    Risk --> G4
```

**Diagram key:** `GAAP ASC 606/330` = principal net contribution after returns, fulfillment, single-accrual holding, and midnight `NRV` (Net Realizable Value) salvage write-down; `p95` = 95th percentile terminal unsold overhang (`<= 4.0%`); `p99` = 99th percentile pure-core micro-checkout latency (`<= 1,500 us`).

### Mathematical Formulation of the Apex Objective
$$\max_{\pi \in \Pi} \mathbb{E}^{\pi} \left[ \sum_{t=0}^{23} \left( \sum_{n=1}^{N_t} \sum_{i \in \mathcal{P}} F_{t,n,i} \cdot q_{t,n,i} \Big( (1 - \gamma_{\text{ret}}) p_{0,i}(1 - d_{t,i}) - c_i - c^{\text{pick}}_{z^*} - c^{\text{ship}}_{z^*} \Big) - \sum_{z=0}^{5} \sum_{i \in \mathcal{P}} h_z R^{\text{end}}_{t,z,i} \right) - \sum_{z=0}^{5} \sum_{i \in \mathcal{P}} \max(0, c_i - s_i) R_{24,z,i} \right]$$

where $h_z R^{\text{end}}_{t,z,i}$ is accrued strictly once at end-of-hour $t$ (`INV-05`), and $(c_i - s_i) R_{24,z,i}$ is the terminal GAAP ASC 330 NRV liquidation write-down at $t = 24$.

---

## 7. Policy Meta-Class Alignment: Powell's 4 Classes of Policies

All four **Powell Policy Meta-Classes (Chapter 11)** are evaluated parity-first on equal **4-point train-split tuning budgets** logged inside `HeldOutVaultReferee`, with complexity checked against the best *tuned* simpler policy:

| Policy Meta-Class | Formal Architecture in `kallisto_flash_pricing` | Operational Role & Parameterization |
| :--- | :--- | :--- |
| **Class 1: PFA** | [`StaticMarkdownPFA`](../../src/kallisto_flash_pricing/core/domain/policies/pfa.py) | $\mathcal{O}(1)$ velocity-threshold rule ladder with `margin_safe_markdown_tiers`. Safe SRE fallback circuit target. |
| **Class 2: CFA** | [`ParametricMarkupCFA`](../../src/kallisto_flash_pricing/core/domain/policies/cfa.py) | Tuned via `CFABayesianOEDOptimizer` + `WeightedBayesLinearDesignCriterion` (4 D-optimal $\theta$ arms), dual clipping, and optional $(\lambda_{\text{overhang}}, \lambda_{\text{brand}})$. |
| **Class 3: VFA** | [`CaveInventoryVFA`](../../src/kallisto_flash_pricing/core/domain/policies/vfa.py) | Directly embeds `PiecewiseLinearCaveApproximator`; 4-point train tuning over `(init_slope_scale, release_fraction)` + optional $(\lambda_{\text{overhang}}, \lambda_{\text{brand}})$. |
| **Class 4: DLA / LP-CFA** | [`RollingHorizonDLA`](../../src/kallisto_flash_pricing/core/domain/policies/dla.py) | Causal-prefix `SciPyHiGHSSolver` LP lookahead (`H = 6h`). Untuned $\theta_{\text{buffer}} = 0.0$ is pure myopic Class 4 DLA; tuned $\theta_{\text{buffer}}^* > 0$ operates as a **RecedingHorizonLP\_CFA** hybrid (MILP/LP-to-CFA parameterization; DeJans Jr., 2025) with optional $(\lambda_{\text{overhang}}, \lambda_{\text{brand}})$. |

---

## 8. Eight Core Verification Invariants

Crosswalk between the eight Narrative core invariants and the Sixteen System Invariants (`INV-01`–`INV-16`):

| Narrative Core Invariant | System Invariant ID(s) | Executable Enforcement |
| :--- | :--- | :--- |
| 1. Monotonic Markdown & Margin-Safe Ladder | `INV-02` | `MarkdownLadderCommitment`, `margin_safe_markdown_tiers` |
| 2. Exact KKT Water-Filling & Hamilton Conservation | `INV-03`, `INV-09` | `compute_hamilton_water_filling`, `AllotmentRebalancePlan`, `CompareAndSet` |
| 3. Topological Surjection & Co-Location Identity | `INV-04` | `FlashAllotmentTopology` ($\phi(0) = \phi(3) = 2$, $D_{0,3} = 0.00\text{ km}$) |
| 4. Principal ASC 606/330 Closure & Zero-Leakage Saga | `INV-06`, `INV-10` | `KallistoGAAPAccountingService`, `KallistoCheckoutSagaService` (`C3->C2->C1`) |
| 5. Single-Accrual End-of-Hour Holding Conservation | `INV-05` | `KallistoSystemModel.exogenous_transition` (`h_z * R^{end}`) |
| 6. Concave CAVE Slopes & Non-Anticipative CRN | `INV-13` | `PiecewiseLinearCaveApproximator.is_concave()`, `HeldOutVaultReferee` |
| 7. Tip-Bound Haber-Stornetta SHA-256 Ledger | `INV-12` | `HaberStornettaHashChainLedger`, `DuckDBAnalyticsAdapter.verify_ledger_chain` |
| 8. Hexagonal Isolation, Perimeter & Gates | `INV-01`, `INV-07`, `INV-08`, `INV-11`, `INV-14`, `INV-15`, `INV-16` | `make audit`, `tests/test_toolchain_and_boundaries.py`, `FlashSaleOrderParser`, `KallistoSREBurnRateGate`, `GateD30ReadinessReport` |

---

## Empirical Open-Benchmark & Parity-First CRN Evaluation Addendum

* **JD.com MSOM 2020 + FreshRetailNet-50K (`data/raw/`):** `44` analytical/operational DuckDB tables (`45` total incl. `schema_migrations`, Migrations `001+002+003`), `549,989` raw / `258,659` 1P clean JD.com orders (`31` campaign days, `0.3489` empirical cross-DC fallback, `98.96%` ASC 606 dispatch rate, `0` competitor scrapes), and `116.4M` FreshRetailNet-50K store-hours (`19,056` summary rows, `24.73%` stockout rate, Gaussian + `log1p` Log-Normal Tobit EM).
* **Calibration & Design Summary:** Priority-weighted KKT rationing (`a*_z = Q_z - nu / w_z`) protects higher-weight zones; `FlashActionShield` `margin_safe_markdown_tiers` applies across all four policies; `CFA`, `VFA`, and `LP-CFA` share equal 4-point train-split tuning budgets; Stage 2 parity checks simulated `StaticMarkdownPFA` against real JD.com 31-day scaled gross revenue (`EMPIRICAL_JD_31DAY_REVENUE`) alongside matched-regime 2-campaign OOS blocks on synthetic and 20-SKU suites; the out-of-model stress matrix covers 5 worlds (including `no_frn50k_transfer_flat_diurnal`); `CFA` and `VFA` exploit per-SKU separable `O(|I|)` scoring (`21.7x`/`28.1x` 20-SKU speedup with bit-exact decisions); and the Lagrangian Guardrail Efficient Frontier spans 14 ceteris-paribus and diagonal points over `(lambda_overhang, lambda_brand)` (with the 50% odd-day synthetic `-35%` rival-crash overlay explicitly disclosed).
* **Production Readiness Lock:** Live 2026+ merchant telemetry and competitor scrapes are not connected; `production_capitalization_unlocked` remains strictly `False`.
