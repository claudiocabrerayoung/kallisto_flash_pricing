# Project Kallisto: Architecture & Verification Blueprint
## Finite-Horizon Flash-Sale Markdown Optimization & Multi-Echelon Allotment Engine

> **Scope & Provenance Summary**
> - **Implemented runtime (`[LIVE]`)**: Pure hexagonal domain, perimeter parsers, dual-layer `FlashActionShield` (`margin_safe_markdown_tiers`), KKT priority-weighted Hamilton water-filling, UMF 5-tuple engine, Principal GAAP ASC 606/330 accounting, 4 Powell policy classes (`PFA`, `O(|I|)` separable `CFA`/`VFA`, `LP-CFA/DLA`) tuned with equal 4-point train-split budgets, parity-first CRN evaluation and complexity-gating service, 14-point ceteris-paribus Guardrail Efficient Frontier, sharded OCC/Saga/fenced-outbox/tip-bound SHA-256 ledger, 27-field SRE burn-rate gate and 4-scenario chaos runner, 8-route Starlette reference HTTP adapter (in-memory fake gateways), `45`-table DuckDB spine (`001+002+003`), `13`-diagram self-contained atlas, and `90` hermetic tests.
> - **Vendored primitives (`[VENDORED]`)**: 37 pure-Python leaf modules bundled under `src/kallisto_flash_pricing/_kernels/` (`numpy` + `scipy` only; zero external private-repository dependency), including `PiecewiseLinearCaveApproximator`, tip-bound `HaberStornettaHashChainLedger`, Aalen-Johansen `competing_risk_claim_realization`, and `decision_factory_protocol` / `decision_factory_inventory`.
> - **Open benchmarks & readiness gate (`[OPEN BENCHMARK]`)**: **JD.com MSOM 2020** (`549,989` raw / `258,659` 1P clean orders, `31` campaign days, `0` empirical rival scrapes) + **FreshRetailNet-50K** (`116.4M` store-hours -> `19,056` summary rows, `24.73%` stockout rate) fetched locally into Git-ignored `data/raw/` (`220.7 MB`, Manifest SHA-256 `c11c7da1...`). Live merchant production telemetry is not connected, so `GateD30ReadinessReport` keeps `production_capitalization_unlocked = False`.

---

## 1. Executive Identity, Formulation Contract & Core Decisions

### 1.1 Canonical Formulation Identity (`FORM-01`)
* `formulation_id`: `FORM-01`; `legal_accounting_role`: `GAAP_ASC_606_PRINCIPAL`; `campaign_horizon_hours`: `24`; `hero_sku_count`: `20`; `virtual_pool_nodes`: `1` (`POOL_0_NATIONAL`, `z=0`, Wuhan `g=2`); `regional_zone_nodes`: `5` (`z=1` Beijing `g=0`, `z=2` Shanghai `g=1`, `z=3` Wuhan `g=2` co-located `0.00 km`, `z=4` Shenzhen `g=3`, `z=5` Chengdu `g=4`).
* Single-source immutable tariffs (`src/kallisto_flash_pricing/core/domain/constants.py`, `KallistoTariffSchedule`): Pool `hold=0.08`, `pick=1.20`, `ship=15.00`; Zone `hold=0.15`, `pick=1.50`, `ship=8.00`; `return_reserve_gamma=0.04`; `salvage_value_ratio=0.35`; `cogs_ratio=0.45`; `reference_smoothing_eta=0.85`; `prospect_loss_lambda=2.25`; `competitor_anchor_weight=0.30`; `max_hourly_markdown_step=0.20`; `profit_clip_ceiling_cny=250.0`; `min_unit_margin_floor_cny=0.0`.
* Discrete monotonic markdown ladder: `DISCRETE_MARKDOWN_TIERS = (0.0, 0.1, 0.2, 0.3, 0.4)`.

### 1.2 Core Design Decisions & Verified Invariants

Rather than treating pricing math and checkout infrastructure as separate worlds, the repository organizes its engineering guarantees by layer:

| Layer | Core Design Decision | How It Is Enforced |
| :--- | :--- | :--- |
| **Input Perimeter** | Parse strictly at the outer edge before domain objects exist | Closed Pydantic v2 schemas (`extra="forbid"`), `math.isfinite`, non-bool `int` checks, `MarkdownTier` membership, ASCII regex IDs, formula-prefix blocking, and parameterized SQL (`read_csv(?)` / `read_parquet(?)`) |
| **Physical Topology** | Separate logical reserve accounts from physical warehouses | Canonical surjection maps `POOL_0_NATIONAL (z=0)` and `ZONE_3_CENTRAL_WUHAN (z=3)` onto campus `g=2` (`D_{0,3} = 0.00 km`) with `h_0 = 0.08 < h_z = 0.15` |
| **Financial Accounting** | Keep revenue recognition, holding accrual, and salvage honest | Single-source `KallistoTariffSchedule`; principal ASC 606 dispatch revenue net of `4%` returns, end-of-hour single-accrual holding (preventing `3,600x` tick inflation), ASC 330 NRV write-down, `0.00`-cent closure across oracle and all policies |
| **Reference Anchor** | Capture rival flash undercuts inside behavioral pricing | `update_with_market_observation` blends own price and rival flash price (`eta=0.85, w_c=0.30`) so asymmetric loss aversion (`lambda=2.25`) activates naturally |
| **Allocation & Shield** | Protect unit margin and exact integer stock conservation | `margin_safe_markdown_tiers` blocks negative-margin discounts (e.g., `-40%` on JD.com SKU `3c79df1d80`, `+12.06%` PFA lift); KKT water-filling (`a*_z = max(0, min(Q_z, Q_z - nu/w_z))`) with bounded Hamilton rounding + Hypothesis property tests |
| **Policy Scaling** | Keep online policy scoring linear in SKU count | Separable `O(|I|)` per-SKU scoring in `CFA` and `VFA` yields bit-exact decisions (`0.00 CNY` drift) while cutting committed 20-SKU macro `p99` by `15.5x` (`CFA`) and `24.5x` (`VFA`) (`21.7x`/`28.1x` on cold-boost quiet runs) |
| **Evaluation Discipline** | Compare policies on identical budgets and honest baselines | Equal 4-point train-split tuning (`CFA`, `VFA`, `LP-CFA`), Gaussian (`1.4713x`) and shifted `log1p` Log-Normal (`1.3862x`) Tobit EM de-censoring, non-tautological Stage 2 parity (`CNY 142,898` scaled JD.com median vs `118,873` PFA), single-shot `HeldOutVaultReferee`, and explicit `50%` odd-day synthetic `-35%` rival-crash disclosure |
| **Stress & Frontier** | Isolate trade-offs instead of confounding penalties | 5-world stress matrix (including flat-diurnal ablation) + network-wide mass-conservation overhang term across the 14-point ceteris-paribus (`lambda_overhang=50`) and diagonal frontier |
| **Concurrency & Storage** | Guarantee zero overselling and tamper-evident history | Sharded `CompareAndSet` OCC, checksum-first idempotency (`409` on mismatch), reverse `C3 -> C2 -> C1` saga compensation, fenced outbox, and tip-bound SHA-256 ledger over `45` DuckDB tables (`001+002+003`) |
| **Reproducibility** | Keep the repo self-contained and deterministic | `37` vendored pure-Python leaf modules (`_kernels/`), zero built-in `hash()` in `src/`, PEP-508 `requirements.txt`, `mypy --strict`, Ruff, GitHub Actions CI, and locked production readiness gate |

---

## 2. Theoretical Canon & Vendored Kernel Bindings (`kallisto_flash_pricing._kernels.*`)

Lifecycle labels: **`[CTRL]`** = inside closed-loop hourly simulator | **`[SRE]`** = runtime SRE/chaos monitor | **`[API]`** = `POST /v1/counterfactual/evaluate` | **`[OFFLINE]`** = standalone diagnostic utility outside the inner loop | **`[ETL]`** = offline Bronze–Silver–Gold calibration.

| # | Discipline / Reference | Vendored Module & Symbol (`_kernels.*`) | Kallisto Module / Lifecycle |
| :--- | :--- | :--- | :--- |
| 1 | UMF 5-Tuple (Powell, 2022) | `core.powell_core.{PreDecisionState,PostDecisionState,SystemModel}` | `umf_engine.py` `[CTRL]` |
| 2 | Bridging Framing Contract (Powell, 2026) | `core.framing.DecisionFramingContract`; `core.bridging_framework.*` | `operational_framing.py` `[OFFLINE]` |
| 3 | CAVE VFA (Godfrey & Powell, 2001/2002) | `core.adp_solvers.PiecewiseLinearCaveApproximator` | `policies/vfa.py` `[CTRL]` |
| 4 | Policy Meta-Classes (Powell, 2022 Ch. 11) | `core.policies.meta_classes.{PFAPolicy,CFAPolicy,VFAPolicy,DLAPolicy}` | `policies/{pfa,cfa,vfa,dla}.py` `[CTRL]` |
| 5 | Prospect Reference Pricing (Kahneman & Tversky, 1979; Phillips, 2021) | `pricing_domain.py` (market-anchored) | `pricing_domain.py` `[CTRL]` |
| 6 | Economic Value Estimation (Nagle et al., 2024) | `domains.composite_indicators_and_eve_pricing.EconomicValuePricingAnalyzer` | `epistemic_belief_service.py` `[API]` |
| 7 | Omnichannel Partial Lost Sales (Lowery et al., 2025) | `topology.py`, `umf_engine.py` | `topology.py`, `umf_engine.py` `[CTRL]` |
| 8 | KKT Water-Filling & Hamilton (Balinski & Young, 1982) | Exact KKT `a*_z = Q_z - nu/w_z` + bounded largest-remainder | `allotment_domain.py` `[CTRL]` |
| 9 | Principal ASC 606 Revenue (EY, Sept 2026) | `domains.gaap_principal_agent.PrincipalAgentEvaluator` | `gaap_accounting_service.py` `[CTRL]` |
| 10 | ASC 330 FIFO/NRV & ABC Costing (Bhimani et al., 2023) | `domains.gaap_accounting.{ActivityBasedCosting,GAAPRewardTranslator}` | `gaap_accounting_service.py` `[CTRL]` |
| 11 | SciPy HiGHS LP/MPC (Huangfu & Hall, 2018; Skiena, 2020) | `domains.optimization_solvers.SciPyHiGHSSolver` | `policies/dla.py`, orchestrator `[CTRL]` |
| 12 | Bayesian OED D-Optimality (Huan et al., 2024; Chaloner & Verdinelli, 1995) | `domains.optimal_experimental_design.{CFABayesianOEDOptimizer,WeightedBayesLinearDesignCriterion}` | `policies/cfa.py` `[CTRL]` |
| 13 | Sequential Monte Carlo (Chopin & Papaspiliopoulos, 2020) | `domains.sequential_monte_carlo.BootstrapParticleFilter` | `epistemic_belief_service.py` `[OFFLINE]` |
| 14 | Active Learning Censored Demand (Settles, 2012) | `domains.active_learning.CensoredDemandActiveLearner` | `epistemic_belief_service.py` `[OFFLINE]` |
| 15 | Partial ID & Ambiguity (Manski, 2003, 2023; Molinari, 2020) | `core.partial_identification.{ManskiIdentificationBounds,AmbiguityDecisionSolver}` | `epistemic_belief_service.py` `[API]` |
| 16 | Buhlmann-Straub Credibility (Buhlmann & Gisler, 2005) | `domains.credibility_and_generalized_bayes.CredibilityEstimatorSuite` | `epistemic_belief_service.py` `[OFFLINE]` |
| 17 | SafeBayes & GVI (Grunwald & van Ommen, 2017; Knoblauch et al., 2022) | `domains.credibility_and_generalized_bayes.GeneralizedBayesAndGVISolver` | `epistemic_belief_service.py` `[OFFLINE]` |
| 18 | Extreme Value POT-GPD & ES (Coles, 2001; McNeil et al., 2015) | `domains.outlier_analysis.ColesPeaksOverThresholdGPDFilter` | `epistemic_belief_service.py`, ETL `[SRE / ETL]` |
| 19 | Competing-Risk Survival CIF (Kaplan & Meier, 1958; Collett, 2023) | `domains.survival_analysis.KaplanMeierEstimator` | `epistemic_belief_service.py` `[OFFLINE]` |
| 20 | Minimax Switchback Design (Bojinov et al., 2023) | `domains.switchback_design.MinimaxSwitchbackDesigner` | `epistemic_belief_service.py` `[API]` |
| 21 | Off-Policy Eval SWITCH-DR (Wang et al., 2017; Uehara et al., 2026) | `core.off_policy_evaluation.ContextualBanditOPEEvaluator` | `epistemic_belief_service.py` `[OFFLINE]` |
| 22 | Generalized Discrepancy ESS (Martino et al., 2017) | `core.off_policy_evaluation.GeneralizedDiscrepancyESS` | `epistemic_belief_service.py` `[OFFLINE]` |
| 23 | Optimal Transport Drift (Peyre & Cuturi, 2019; Ramdas et al., 2017) | `infrastructure.monitoring.distribution_shifts.WassersteinOptimalTransportMonitor` | `epistemic_belief_service.py` `[SRE]` |
| 24 | Regret Scaling Analysis (Lattimore & Szepesvari, 2020) | OLS log-log exponent `alpha` in `R_T ~ c T^alpha` | `flash_campaign_orchestrator.py` `[OFFLINE]` |
| 25 | Spatial Clustering & PCA (Izenman, 2008; Johnson & Wichern, 2013) | `domains.covariance.MultivariateDemandModel` | `empirical_etl_adapter.py` `[ETL]` |
| 26 | State Space & VAR(1) (Durbin & Koopman, 2012; Wikle et al., 2019) | `domains.state_space.DynamicFactorModel`, `domains.spatio_temporal_demand` | `empirical_etl_adapter.py` `[ETL]` |
| 27 | MinT-Shrink & Survey Sampling (Hyndman & Athanasopoulos, 2018; Lohr, 2022) | `core.forecasting.hierarchical.MinTShrinkReconciler` *(synthetic Gaussian residuals `sigma=0.35` on coherent diurnal matrix)*, `domains.{sampling_design,survey_sampling}` | `empirical_etl_adapter.py` `[ETL]` |
| 28 | Parse, Don't Validate (King, 2019; Hardy, 1987) | `infrastructure.parsing.ParseError` + Pydantic `extra="forbid"` | `order_parser.py`, `api/main.py` `[CTRL]` |
| 29 | Sharded OCC CAS & Fenced Outbox (Kleppmann, 2017/2026; Petrov, 2019) | `infrastructure.concurrency_control.CompareAndSet`, `infrastructure.data_intensive_architecture.{ConsistentHashPartitioner,FencedTransactionalOutboxCoordinator}` | `checkout_saga_service.py` `[CTRL]` |
| 30 | 4-Step Garcia-Molina Saga (Garcia-Molina & Salem, 1987) | Idempotency-first reverse `C3->C2->C1` compensation | `checkout_saga_service.py` `[CTRL]` |
| 31 | Tip-Bound Hash Ledger (Haber & Stornetta, 1991) | `infrastructure.data_intensive_architecture.HaberStornettaHashChainLedger` | `checkout_saga_service.py`, `duckdb_adapter.py` `[CTRL]` |
| 32 | 27-Field SRE Burn-Rate & ChAP (Majors et al., 2022; Beyer et al., 2018; Rosenthal & Jones, 2020) | `infrastructure.monitoring.{sre,observability}`, `chaos_engineering` | `sre_chaos_service.py` `[SRE]` |
| 33 | Parity-First CRN Evaluation (Powell, 2022; DeJans Jr., 2025, 2026) | `core.decision_factory_protocol`; `domains.decision_factory_inventory` | `decision_factory_service.py` `[OFFLINE]` |

---

## 3. Sixteen System Invariants (`INV-01`–`INV-16`)

* **`INV-01` Hexagonal Isolation & Self-Contained Boundaries**: Zero `infrastructure/` imports in `core/` or `application/`; zero external private-repo imports; zero built-in `hash()` calls in `src/`.
* **`INV-02` Margin-Safe Monotonic Markdown Ladder**: `d_{t,i} in {0.0..0.4}`, `d_{t,i} >= d_{t-1,i}`, `Delta d <= 0.20`, filtered via `margin_safe_markdown_tiers` (local margin `>= 0`, preserving `d_{t-1,i}`).
* **`INV-03` Exact KKT Water-Filling & Hamilton Conservation**: Higher priority `w_z` protects zone `z` (`a*_z = Q_z - nu/w_z`); `sum(rationed) == min(pool_atp, sum(requested))`.
* **`INV-04` Co-Location Identity**: `POOL_0_NATIONAL (z=0)` and `ZONE_3_CENTRAL_WUHAN (z=3)` share `g=2`, `D_{0,3} = 0.00 km`, `h_0=0.08 < h_z=0.15`.
* **`INV-05` Single-Accrual End-of-Hour Holding Conservation**: `h_z * R^{end}_{t,z,i}` accrues strictly once per hour (`3,600x` inflation prevented).
* **`INV-06` Principal ASC 606/330 Closure**: Exact `0.00`-cent reconciliation (zero unrecorded shrinkage assumption).
* **`INV-07` Zero-Sum VAR(1) & `INV-08` MinT-Shrink Coherence**: Mass-preserving spatial diffusion and exact hierarchical reconciliation.
* **`INV-09` Non-Overselling OCC Shards & `INV-10` Zero-Leakage Saga**: `CompareAndSet` + idempotency-first `C3->C2->C1` reverse compensation.
* **`INV-11` Strict Input Perimeter & `INV-12` Tip-Bound SHA-256 Chain**: Parameterized SQL (`read_csv(?)`/`read_parquet(?)`), strict ASCII/bool/NaN gates, Haber-Stornetta hash chain.
* **`INV-13` Causal Non-Anticipative CRN & Single-Shot Vault**: Mutating `crn_path[t+1:]` yields zero action change; `HeldOutVaultReferee` blocks repeat held-out scoring.
* **`INV-14` Dual-Window SRE Fail-Safe**: `14.4x` (5m/1h PAGE), `6.0x` (30m/6h TICKET), `1.5x` warning -> `StaticMarkdownPFA`.
* **`INV-15` Honest Dual-Timescale Latency Reporting**: Micro checkout `p99` (`34.7–90.6 us` across 48 cold post-LP samples in the committed tournament JSONs; `25.6 us` frontier; `~5.9 us` warmed median — `16x–58x << 1,500 us` SLA) separated from `O(|I|)` macro solve `p99`. Single-host `perf_counter()` values vary with CPU frequency/GC jitter (`26.0–34.5 us` / `4.3 ms` CFA / `2.1 ms` VFA in earlier quiet-CPU boost runs shown in the overview diagram).
* **`INV-16` 3-Tier `GATE-D30` Lock**: Separates synthetic (`EVSI=0`), open benchmark (`prod=False`), and live 2026+ merchant telemetry.

---

## 4. Verified Parity-First CRN Benchmarks

> **Synthetic Rival-Crash Stress Overlay Disclosure:** Because JD.com MSOM 2020 contains `0` empirical competitor scrapes, odd-indexed campaigns (`c_idx % 2 == 1`, i.e., **50%** of campaigns across empirical tournaments and the Guardrail Frontier) inject synthetic `-35%` rival price crashes at `t=10`. This stress overlay also depresses simulated `StaticMarkdownPFA` revenue inside the Stage 2 `EMPIRICAL_JD_31DAY_REVENUE` comparison.

### 4.1 Empirical Open-Benchmark 5-SKU (`31 x 24h`, 10 Train Paths, `empirical_crn_tournament_v1.json`)

| Policy | Class | Mean Net GAAP (CNY) | Rec. Rev. (CNY) | Sell-Through | p95 Overhang | Max Ref. Erosion | Macro p99 (us) | Micro p99 (us) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clairvoyant Oracle | UB | 69,552.65 | — | — | — | — | — | — |
| `RollingHorizonDLA` (`LP-CFA, theta*=0.85`) | DLA | **56,042.50** | 146,507.48 | 82.13% | 28.82% | 21.67% | 73,051.9 | 90.6 |
| `ParametricMarkupCFA` (`theta*=(0.15,0.40,0.25)`) | CFA | 44,295.41 | 139,203.46 | 87.62% | 18.93% | 25.02% | 1,974.8 | 90.6 |
| `CaveInventoryVFA` (`slope*=1.60, rel*=0.50`) | VFA | 41,556.44 | 124,952.96 | 70.90% | 35.43% | 27.38% | 632.8 | 90.6 |
| `StaticMarkdownPFA` (margin-safe) | PFA | 12,513.79 | 114,117.72 | 98.25% | 3.93% | 38.28% | 161.4 | 90.6 |

* **Key Lifts & Complexity Gate**: Equal 4-point train tuning lifted `CaveInventoryVFA` **`+CNY 4,482.93` (`+12.09%`)**; `margin_safe_markdown_tiers` lifted `StaticMarkdownPFA` **`+CNY 1,346.72` (`+12.06%`)**; LP-CFA tuning lift: `CNY 11,036.83 -> 56,042.50` (**`+CNY 45,005.67`**, `76.3%` reachable gap closed; **complexity gate vs. tuned `ParametricMarkupCFA`: `Promoted = True`, conservative CI savings `22.03% >= 0.50%`**). `O(|I|)` separable refactor cut committed 5-SKU `CFA` macro p99 `3.3x` (`6,600.4 -> 1,974.8 us`) and `VFA` `10.1x` (`6,390.8 -> 632.8 us`) with bit-exact identical Net GAAP.
* **Honest Non-Tautological Parity-First Check (`EMPIRICAL_JD_31DAY_REVENUE`, executed before tuning)**: Stage 1 (`DETERMINISTIC_TRANSITION_REPLAY_CHECK`) PASS (`0.0`); Stage 2 flags `EXOGENOUS_W_OR_POLICY_ENCODING_MISMATCH` (`PIT = 0.000`, real JD.com 31-day scaled Top-5 median gross revenue **`CNY 142,898.00`** vs simulated `StaticMarkdownPFA` mean gross revenue **`CNY 118,872.62`** — compounding milder real JD.com discounting with the 50% odd-day synthetic `-35%` rival-crash overlay). Stage 2 mismatch blocks `GateD30ReadinessReport.production_capitalization_unlocked`.

### 4.2 Empirical Open-Benchmark 20-SKU (`10 x 24h`, 4 Train Paths, `empirical_crn_tournament_20sku_v1.json`)

| Policy | Class | Mean Net GAAP (CNY) | Sell-Through | p95 Overhang | Max Ref. Erosion | Macro p99 (us) | Micro p99 (us) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clairvoyant Oracle | UB | 231,340.06 | — | — | — | — | — |
| `RollingHorizonDLA` (`LP-CFA, theta*=0.85`) | DLA | **185,249.58** | 82.18% | 25.74% | 21.19% | 197,688.1 | 73.1 |
| `ParametricMarkupCFA` | CFA | 149,582.96 | 87.16% | 17.51% | 30.68% | 6,008.3 | 73.1 |
| `CaveInventoryVFA` (`slope*=1.60, rel*=0.50`) | VFA | 139,782.67 | 72.88% | 32.12% | 26.71% | 2,457.1 | 73.1 |
| `StaticMarkdownPFA` | PFA | 35,883.54 | 97.16% | 4.80% | 37.79% | 408.8 | 73.1 |

* **Tuning Lift, Complexity Gate, Speedup & Matched-Regime OOS Parity**: Untuned `CNY 37,057.90 -> 185,249.58` (**`+CNY 148,191.68`**), `VSS = +CNY 149,366.04`, `EVPI Gap Closed = 76.4%`, **complexity gate vs. tuned `ParametricMarkupCFA`: `Promoted = True` (conservative CI savings `15.94% >= 0.50%`)**, matched-regime 2-campaign OOS Parity `PARITY_PASSED_FIT_TO_RANK` (`PIT = 0.600`, `CNY 35,621.35` vs `35,883.54`). Committed sequential `O(|I|)` separable 20-SKU `CFA` ran **`15.5x`** faster (`93,409.6 -> 6,008.3 us`, `5->20` scaling `3.0x`) and `VFA` **`24.5x`** faster (`60,130.8 -> 2,457.1 us`, `5->20` scaling `3.9x`), with `21.7x` / `28.1x` observed on earlier cold-boost quiet runs.

### 4.3 Synthetic Calibration (`6 x 24h`, 5 SKUs, `synthetic_crn_tournament_v1.json`)

| Policy | Class | Mean Net GAAP (CNY) | Sell-Through | p95 Overhang | Max Ref. Erosion | Macro p99 (us) | Micro p99 (us) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clairvoyant Oracle | UB | 115,238.09 | — | — | — | — | — |
| `RollingHorizonDLA` (`LP-CFA, theta*=1.25`) | DLA | **91,020.09** | 87.79% | 21.75% | 21.14% | 44,337.7 | 34.7 |
| `CaveInventoryVFA` (`slope*=1.60, rel*=0.50`) | VFA | 83,547.21 | 98.39% | 3.79% | 27.69% | 584.2 | 34.7 |
| `ParametricMarkupCFA` | CFA | 78,467.43 | 99.86% | 0.46% | 25.01% | 1,559.3 | 34.7 |
| `StaticMarkdownPFA` | PFA | 74,529.15 | 99.92% | 0.34% | 35.91% | 205.0 | 34.7 |

* **Equal Tuning Lift, Complexity Gate & Matched-Regime Block Parity**: `CaveInventoryVFA` rose **`+CNY 4,928.67` (`+6.27%`)** over untuned baseline; **complexity gate vs. tuned `CaveInventoryVFA`: `Promoted = False` (conservative CI savings `-2.45% < 0.50%` on `n=6` paths — keep simpler tuned VFA)**; matched-regime 2-campaign OOS block (`seed+777_777` no-crash paired with `seed+777_874` crash: `CNY 63,699.29` vs `n=3` block mean `CNY 74,529.15`) yields `PIT = 1.000` (with only `n=3` blocks, a boundary rank has `P=0.25` per tail by pure order-statistic granularity).

### 4.4 5-World Out-of-Model Stress Matrix (Including Flat-Diurnal Ablation)

`has_ranking_flip = False` across ALL three suites (`LP-CFA` wins all 5 worlds). Empirical 5-SKU (20-SKU) max relative regret: **`LP-CFA` `33.15%` (`33.00%`)**, `CFA` `42.51%` (`43.16%`), `VFA` `48.47%` (`47.64%`), `PFA` `83.84%` (`86.59%`). Under `no_frn50k_transfer_flat_diurnal`, `StaticMarkdownPFA` jumps from `CNY 13,144 -> 41,112` (5-SKU) and `CNY 36,765 -> 139,885` (20-SKU), isolating the severe cost of rigid velocity rules during FRN-50K's overnight lull.

### 4.5 14-Point Ceteris-Paribus & Diagonal Guardrail Efficient Frontier (`empirical_guardrail_frontier_v1.json`, 5-SKU `10 x 24h`)

| Policy | $\lambda_{\text{overhang}}$ | $\lambda_{\text{brand}}$ | Mean Net GAAP (CNY) | Sell-Through | p95 Overhang | Max Ref. Erosion | Triple Hurdle |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `RecedingHorizonLP_CFA` | 0.0 | 0.0 | **55,773.08** | 81.48% | 28.45% | **21.67%** | False |
| `RecedingHorizonLP_CFA` | 20.0 | 0.0 | 54,994.10 | 95.09% | 8.94% | 28.95% | False |
| `RecedingHorizonLP_CFA` | 50.0 | 0.0 | 48,115.20 | **99.37%** | **1.48%** | 30.13% | False |
| `RecedingHorizonLP_CFA` *(ceteris-paribus)* | 50.0 | 250.0 | 52,687.65 | 95.86% | 9.45% | 25.72% | False |
| `RecedingHorizonLP_CFA` *(ceteris-paribus)* | 50.0 | 600.0 | 52,920.72 | 95.37% | 10.81% | 23.62% | False |
| `RecedingHorizonLP_CFA` *(diagonal)* | 80.0 | 250.0 | 50,830.97 | 98.03% | 4.31% | 28.21% | False |
| `RecedingHorizonLP_CFA` *(diagonal)* | 120.0 | 600.0 | 49,893.83 | 97.86% | 5.42% | 26.62% | False |
| `ParametricMarkupCFA` | 0.0 | 0.0 | 43,919.17 | 87.15% | 19.73% | 25.02% | False |
| `ParametricMarkupCFA` | 20.0 | 0.0 | 43,343.17 | 92.27% | 11.07% | 30.59% | False |
| `ParametricMarkupCFA` | 50.0 | 0.0 | 42,674.85 | 93.43% | 9.87% | 31.61% | False |
| `ParametricMarkupCFA` *(ceteris-paribus)* | 50.0 | 250.0 | 47,026.39 | 89.61% | 16.56% | 24.31% | False |
| `ParametricMarkupCFA` *(ceteris-paribus)* | 50.0 | 600.0 | **47,345.62** | 89.03% | 17.68% | **23.99%** | False |
| `ParametricMarkupCFA` *(diagonal)* | 80.0 | 250.0 | 46,865.84 | 90.23% | 15.50% | 26.37% | False |
| `ParametricMarkupCFA` *(diagonal)* | 120.0 | 600.0 | 46,993.25 | 89.71% | 16.65% | 24.40% | False |

Key findings:
- On `ParametricMarkupCFA`, `(50, 250)`, `(50, 600)` (**`+7.80%`**), and `(120, 600)` (**`+7.00%`**) all strictly Pareto-dominate `(0, 0)` across all four metrics simultaneously, because the Lagrangian terms act as a richer multi-hour continuation and brand surrogate basis.
- On `RecedingHorizonLP_CFA`, holding `lambda_overhang = 50` fixed isolates `+CNY 4,805.52` profit recovery and `-6.51 pp` erosion reduction at `(50, 600)`, while p95 overhang rebounds above `4.0%` to `10.81%` (and to `4.31%` / `5.42%` on the diagonal sweep).

---

## 5. DuckDB `45`-Table Analytical Spine (`migrations/001` + `002` + `003`)

* **Migration `001_initial_schema.sql`** (`31` tables + `schema_migrations` = `32`, immutable checksum).
* **Migration `002_hardening_outbox_ope_and_releases.sql`** (`+4` hardened CHECK-constrained tables: `acl_idempotency_keys`, `integration_outbox`, `policy_model_releases`, `switchback_ope_evaluations`, immutable checksum).
* **Migration `003_empirical_bronze_staging.sql`** (`+9` Bronze/provenance tables: `bronze_jd_{network,skus,orders,deliveries,inventory,users,daily_sku_prices}`, `bronze_frn50k_hourly_summary`, `empirical_ingestion_runs`) -> **`44` analytical/operational tables / `45` total**.

---

## 6. Operational Runbooks (`RB-01`–`RB-04`)

| Runbook | Trigger | Immediate `<60s` Operator Action | Exit Verification |
| :--- | :--- | :--- | :--- |
| **`RB-01`** | `14.4x` (5m/1h) burn-rate PAGE or micro `p99 > 1,500 us` | Circuit auto-opens to margin-safe `StaticMarkdownPFA`; inspect `/v1/health/sre`. | `sli_ratio` recovers & burn `< 1.5x` over 1h. |
| **`RB-02`** | `409 IDEMPOTENCY_CONFLICT` or Saga `COMPENSATED` burst | Inspect `acl_idempotency_keys` & carrier fault rate; confirm `0` dangling soft-holds. | Carrier fault `< 1%` & `allocated_units` baseline. |
| **`RB-03`** | `/v1/ledger/verify` returns `500` (`valid=False`) | Halt writes; isolate corrupt `sequence_id`; restore verified snapshot. | Tip-bound SHA-256 chain passes verification. |
| **`RB-04`** | Competitor crash (`-35%`) or OT drift alarm | Inspect `WassersteinOptimalTransportMonitor` & anchor erosion vs `18%`. | Erosion stabilized or campaign closes to NRV. |

See [system_design.md](system_design.md), [../diagrams/README.md](../diagrams/README.md), [Kallisto_Verification_Report.md](Kallisto_Verification_Report.md), and the 3-Monograph Whitepaper Trilogy under `docs/whitepaper/`.
