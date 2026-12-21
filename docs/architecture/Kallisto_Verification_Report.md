# Project Kallisto — Verification & Publication Parity Report

> **Date:** December 2026 | **Scope:** Standalone repository, `O(|I|)` separable CFA/VFA, matched-regime OOS parity, 14-point ceteris-paribus Guardrail Frontier, 13-diagram atlas, and recompiled APA 7th whitepaper trilogy

## 1. Scope & Provenance Verdict

| Scope | What Is Included | Status |
| :--- | :--- | :--- |
| **Implemented Runtime (`[LIVE]`)** | Hexagonal core/application, perimeter defense, `FlashActionShield` (`margin_safe_markdown_tiers`), KKT priority-weighted Hamilton water-filling, UMF 5-tuple, Principal ASC 606/330 GAAP, 4 Powell policies (`O(\|I\|)` separable `CFA`/`VFA`, bit-exact) on equal 4-point train tuning budgets, parity-first CRN evaluation & tuned-simpler complexity-gating service + 14-point ceteris-paribus Guardrail Frontier, OCC/Saga/fenced-outbox/hash-ledger, 27-field SRE + 4-scenario ChAP, 8-route Starlette reference API (in-memory fake gateways), 45-table DuckDB spine (`001+002+003`), 13 self-contained diagrams mirrored verbatim in `system_design.md`, 3 APA 7th PDF monographs, `90` hermetic tests | **VERIFIED GREEN** |
| **Vendored Primitives (`[VENDORED]`)** | `37` pure-Python leaf primitives vendored under `src/kallisto_flash_pricing/_kernels/` (`numpy` + `scipy` only; zero external private dependency), incl. `PiecewiseLinearCaveApproximator`, tip-bound `HaberStornettaHashChainLedger`, Aalen-Johansen `competing_risk_claim_realization`, and `decision_factory_protocol` / `decision_factory_inventory` | **SELF-CONTAINED** |
| **Open Benchmarks (`[OPEN BENCHMARK]`)** | **JD.com MSOM 2020** (`549,989` raw / `258,659` 1P clean orders, `31` days, `0` empirical rival scrapes; `50%` odd-day synthetic `-35%` rival-crash overlay in tournaments/frontier) + **FreshRetailNet-50K** (`116.4M` store-hours, `24.73%` OOS rate) ingested locally in Git-ignored `data/raw/` (`220.7 MB`, Manifest SHA-256 `c11c7da1...`). Live 2026+ merchant telemetry is not connected. | **READINESS GATE LOCKED (`prod=False`)** |

## 2. Static Quality, Typing & Test Suite (`make check`)

* **`ruff check src/ tests/ scripts/`** & **`ruff format --check`**: verified clean
* **`mypy --strict src/ tests/ scripts/`**: verified clean across all first-party and vendored `_kernels/` modules (104 source files, zero overrides)
* **`pytest tests/ -v -W ignore`**: **`90 passed`**

## 3. Architectural & Supply-Chain Audits (`make audit`, `make freeze`)

* **Hexagonal Isolation (`core/` AND `application/`)**: `0` DB, HTTP, or `infrastructure/` imports
* **Built-in `hash()` Audit (`src/`)**: `0` calls (deterministic SHA-256 + PCG64 seeds)
* **External Private Imports Audit (`src/`, `tests/`, `scripts/`)**: `0` references
* **Runtime PEP-508 `requirements.txt` (`make freeze`)**: strictly `duckdb`, `numpy`, `pydantic`, `scipy`, `starlette` (zero prose, zero dev deps, zero `@ file://`).

## 4. DuckDB `45`-Table Spine & Empirical Calibration

* **Schema Version**: `3` (`44` analytical/operational tables + `schema_migrations` = **`45` total tables**, `109 MiB` on disk)
* **Migration Checksums**:
  * `001_initial_schema.sql`: `7a3e15a157522724c5eca23190d689dcc6e506489f2e6c51b20fc8f84261068b` (immutable)
  * `002_hardening_outbox_ope_and_releases.sql`: `f1bf42f654e70b4118dd9e798e4bc5f2313e8cf6308bd77de8d62de6ebb2e4e8` (immutable)
  * `003_empirical_bronze_staging.sql`: `9a7d6bfa5565894516f9fd96c65f9b14b347e1afe57de8e101d6a9956f104b51` (`7` `bronze_jd_*` tables + `bronze_frn50k_hourly_summary` + `empirical_ingestion_runs` = `9` tables; `36 + 9 = 45`)
* **Manifest & Profile**: [../../data/fixtures/empirical_ingestion_manifest_v1.json](../../data/fixtures/empirical_ingestion_manifest_v1.json) (`c11c7da16428886066ec87e5d17c236170d2ac02e4c9878fe40c017b90a140ad`) & [../../data/fixtures/empirical_calibration_profile_v1.json](../../data/fixtures/empirical_calibration_profile_v1.json)
  * JD.com MSOM 2020: `549,989` raw / `258,659` 1P clean / `291,330` quarantined orders (`31` days, `20` Hero SKUs, `31,867` deduped SKUs, `457,298` users, `293,229` deliveries, `136,079` inventory rows, `56` DC links; `0` empirical rival scrapes).
  * Cross-DC fallback: **`0.3489` -> `Beta(3.49, 6.51)`** | ASC 606 dispatch rate: **`98.9570%`** | Scaled Top-5 31-day median gross rev: **`CNY 142,898.00`**.
  * FreshRetailNet-50K: `19,056` summary rows (`116.4M` store-hours), `hours_stock_status == 1` stockout polarity, **`24.7332%`** OOS rate, **`1.4713x`** Gaussian Tobit EM uplift, **`1.3862x`** shifted `log1p` Log-Normal Tobit EM uplift.
  * Note: ETL `MinTShrinkReconciler` fits on a coherent bottom-up diurnal matrix with synthetic Gaussian residuals (`sigma = 0.35`).

## 5. Empirical & Synthetic Tournaments (`O(|I|)` Separable Refactor)

### 5.1 Empirical 5-SKU (`31 x 24h`, 10 Train Paths, `empirical_crn_tournament_v1.json`)

| Policy | Class | Mean Net GAAP (CNY) | Rec. Rev. (CNY) | Sell-Through | p95 Overhang | Max Ref. Erosion | Macro p99 (us) | Micro p99 (us) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clairvoyant Oracle | UB | 69,552.65 | — | — | — | — | — | — |
| `RollingHorizonDLA` (`LP-CFA, theta*=0.85`) | DLA | **56,042.50** | 146,507.48 | 82.13% | 28.82% | 21.67% | 73,051.9 | 90.6 |
| `ParametricMarkupCFA` (`theta*=(0.15,0.40,0.25)`) | CFA | 44,295.41 | 139,203.46 | 87.62% | 18.93% | 25.02% | 1,974.8 | 90.6 |
| `CaveInventoryVFA` (`slope*=1.60, rel*=0.50`) | VFA | 41,556.44 | 124,952.96 | 70.90% | 35.43% | 27.38% | 632.8 | 90.6 |
| `StaticMarkdownPFA` (margin-safe) | PFA | 12,513.79 | 114,117.72 | 98.25% | 3.93% | 38.28% | 161.4 | 90.6 |

* **Non-Tautological Parity-First Check (`EMPIRICAL_JD_31DAY_REVENUE`, executed BEFORE tuning)**: Stage 1 (`DETERMINISTIC_TRANSITION_REPLAY_CHECK`) PASS (`0.0`); Stage 2 `EXOGENOUS_W_OR_POLICY_ENCODING_MISMATCH` (`PIT = 0.000`, JD.com scaled median gross rev `CNY 142,898.00` vs simulated PFA mean `CNY 118,872.62`, compounding milder real JD.com discounting with the 50% odd-day synthetic `-35%` rival-crash overlay). Stage 2 mismatch now feeds directly into `GateD30ReadinessReport.blocking_reasons`.
* **Tuned-Simpler Complexity Gate**: `RollingHorizonDLA` (`LP-CFA`) vs. tuned `ParametricMarkupCFA` -> **`Promoted = True`** (conservative CI savings **`22.03%`** >= `0.50%`).
* **5-World Stress Matrix**: `has_ranking_flip = False`; Minimax-Regret Winner **`RollingHorizonDLA`** (`33.15%` max regret); `no_frn50k_transfer_flat_diurnal` lifts PFA `13,144 -> 41,112 CNY` (`3.1x`).

### 5.2 Empirical 20-SKU (`10 x 24h`, 4 Train Paths, `empirical_crn_tournament_20sku_v1.json`)

| Policy | Class | Mean Net GAAP (CNY) | Sell-Through | p95 Overhang | Max Ref. Erosion | Macro p99 (us) | Micro p99 (us) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clairvoyant Oracle | UB | 231,340.06 | — | — | — | — | — |
| `RollingHorizonDLA` (`LP-CFA, theta*=0.85`) | DLA | **185,249.58** | 82.18% | 25.74% | 21.19% | 197,688.1 | 73.1 |
| `ParametricMarkupCFA` | CFA | 149,582.96 | 87.16% | 17.51% | 30.68% | 6,008.3 | 73.1 |
| `CaveInventoryVFA` | VFA | 139,782.67 | 72.88% | 32.12% | 26.71% | 2,457.1 | 73.1 |
| `StaticMarkdownPFA` | PFA | 35,883.54 | 97.16% | 4.80% | 37.79% | 408.8 | 73.1 |

* **Speedup, Tuning, Complexity Gate & Parity**: Bit-exact Net GAAP vs prior quadratic scoring; committed sequential 20-SKU macro p99 cut **`15.5x`** on `CFA` (`93,409.6 -> 6,008.3 us`, `5->20` scaling `3.0x`) and **`24.5x`** on `VFA` (`60,130.8 -> 2,457.1 us`, `5->20` scaling `3.9x`). Single-host `perf_counter()` wall-clock timings vary with CPU frequency and GC jitter (an earlier cold-boost quiet run captured in the architecture overview diagram recorded `26.0–34.5 us` micro p99, `4,306.7 us` / `21.7x` CFA, and `2,141.8 us` / `28.1x` VFA; warmed median across 15 micro repeats is `~5.9 us`). Untuned `CNY 37,057.90 -> 185,249.58` (`+CNY 148,191.68`), `76.4%` EVPI gap closed, **tuned-simpler complexity gate** vs. tuned `ParametricMarkupCFA` **`Promoted = True`** (conservative CI savings **`15.94%`** >= `0.50%`), matched-regime OOS parity `PARITY_PASSED_FIT_TO_RANK` (`PIT = 0.600`, `CNY 35,621.35` vs `35,883.54`).

### 5.3 Synthetic Calibration (`6 x 24h`, 5 SKUs, `synthetic_crn_tournament_v1.json`)

Oracle `CNY 115,238.09` | `LP-CFA (theta*=1.25)` **`CNY 91,020.09`** (`87.79%`, `21.75%`, `21.14%`, mac `44,337.7 us`) | `CaveInventoryVFA` **`CNY 83,547.21`** (`mac 584.2 us`) | `ParametricMarkupCFA` `CNY 78,467.43` (`mac 1,559.3 us`) | `StaticMarkdownPFA` `CNY 74,529.15` (`mac 205.0 us`) | Micro p99 **`34.7 us`** (`34.7–90.6 us` across 48 cold post-LP samples in the committed tournament JSONs; `25.6 us` frontier; `~5.9 us` warmed median — all `16x–58x` below `1,500 us`) | **Tuned-simpler complexity gate** vs. tuned `CaveInventoryVFA`: **`Promoted = False`** (conservative CI savings **`-2.45%`** < `0.50%` on `n=6` paths — keep simpler tuned VFA on small sample) | Matched-regime 2-campaign OOS block (`n=3` blocks, `CNY 63,699.29` vs `74,529.15`, `PIT = 1.000`, `P=0.25`/tail finite-sample granularity) | 5-world stress flip `False` (`30.04%` max regret) | `GATE-D30` `BLOCKED` (`EVSI=0`).

### 5.4 14-Point Ceteris-Paribus & Diagonal Guardrail Frontier (`empirical_guardrail_frontier_v1.json`, 5-SKU `10 x 24h`)

| Policy | Slice | `lam_o` | `lam_b` | Mean Net GAAP (CNY) | Sell-Through | p95 Overhang | Max Ref. Erosion | Triple Hurdle |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `RecedingHorizonLP_CFA` | base | 0.0 | 0.0 | **55,773.08** | 81.48% | 28.45% | **21.67%** | False |
| `RecedingHorizonLP_CFA` | overhang | 20.0 | 0.0 | 54,994.10 | 95.09% | 8.94% | 28.95% | False |
| `RecedingHorizonLP_CFA` | overhang | 50.0 | 0.0 | 48,115.20 | **99.37%** | **1.48%** | 30.13% | False |
| `RecedingHorizonLP_CFA` | ceteris-p. | 50.0 | 250.0 | 52,687.65 | 95.86% | 9.45% | 25.72% | False |
| `RecedingHorizonLP_CFA` | ceteris-p. | 50.0 | 600.0 | 52,920.72 | 95.37% | 10.81% | 23.62% | False |
| `RecedingHorizonLP_CFA` | diagonal | 80.0 | 250.0 | 50,830.97 | 98.03% | 4.31% | 28.21% | False |
| `RecedingHorizonLP_CFA` | diagonal | 120.0 | 600.0 | 49,893.83 | 97.86% | 5.42% | 26.62% | False |
| `ParametricMarkupCFA` | base | 0.0 | 0.0 | 43,919.17 | 87.15% | 19.73% | 25.02% | False |
| `ParametricMarkupCFA` | overhang | 20.0 | 0.0 | 43,343.17 | 92.27% | 11.07% | 30.59% | False |
| `ParametricMarkupCFA` | overhang | 50.0 | 0.0 | 42,674.85 | 93.43% | 9.87% | 31.61% | False |
| `ParametricMarkupCFA` | ceteris-p. | 50.0 | 250.0 | 47,026.39 | 89.61% | 16.56% | 24.31% | False |
| `ParametricMarkupCFA` | ceteris-p. | 50.0 | 600.0 | **47,345.62** | 89.03% | 17.68% | **23.99%** | False |
| `ParametricMarkupCFA` | diagonal | 80.0 | 250.0 | 46,865.84 | 90.23% | 15.50% | 26.37% | False |
| `ParametricMarkupCFA` | diagonal | 120.0 | 600.0 | 46,993.25 | 89.71% | 16.65% | 24.40% | False |

## 6. Compiled APA 7th Whitepaper Trilogy (`make whitepaper && make whitepaper-clean`)

| Monograph | Path | Size | Pages | SHA-256 | Visual & LaTeX Log Gate |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Monograph I** (Technical & Empirical) | `docs/whitepaper/main.pdf` | 430,062 B (420K) | 12 | `c4ae0a7a541192a589cb69006bbe2a794bd9e70e9bf52786713666bed39d9667` | Public Release compiled clean |
| **Monograph II** (Executive & Operations) | `docs/whitepaper/ecommerce_flash_pricing_operations/main.pdf` | 152,377 B (149K) | 8 | `55719e79172563530c818a0dfe8d3612b5b29a84bcb7fb532fd8cc5ff32b4132` | **0 `$` chars**, compiled clean |
| **Monograph III** (Math, Stats & Econ) | `docs/whitepaper/mathematics_statistics_and_economics/main.pdf` | 443,734 B (434K) | 12 | `39228af851eb23f8c16e05fe96ad14d39479b5293fff21f7afc8c48a95985eae` | Compiled clean |

## 7. ChAP Chaos, SRE Burn-Rate, API, Mirror & BibTeX Parity

* **ChAP 4-Scenario Harness**: **4/4** invariant preservation vs **0/4** unshielded negative control.
* **Starlette 8-Route HTTP Adapter**: closed Pydantic v2 schema rejection (`422`), idempotency conflict (`409`), circuit-open degradation (`503`), and ledger verification (`200`/`500`).
* **13-Diagram Mermaid Atlas (`01`–`13`)**: **15/15** Mermaid blocks mirrored verbatim between [../diagrams/README.md](../diagrams/README.md) and [system_design.md](system_design.md) (`0` mismatches; `'htmlLabels': false`, zero `<br>` / `\n` / bare `&`, zero broken links; every diagram includes plain-English context, legend, and source links).
* **3-Way `referencias.bib` Parity**: identical across all 3 monographs (`Bojinov2023` + DOI `10.1287/mnsc.2022.4583`, `{Volume I}`, `{Bayes'}`, `{Wasserstein}`, `Uehara2026` `41(3), 561--581`).
