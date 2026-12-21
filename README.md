# Project Kallisto

[![CI](https://github.com/claudiocabrerayoung/kallisto_flash_pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/claudiocabrerayoung/kallisto_flash_pricing/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![mypy --strict](https://img.shields.io/badge/mypy-strict-blue.svg)](pyproject.toml)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](pyproject.toml)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)

A two-timescale flash-sale markdown pricing and two-echelon inventory allotment engine written in strict Python (`mypy --strict`, Ruff, Hexagonal Architecture, DuckDB, SciPy/HiGHS, Pydantic v2, Starlette).

In a 24-hour flash sale, pricing and inventory stop behaving like a single notebook optimization problem. On one clock, merchandising adjusts discrete markdown tiers and shifts reserve stock across warehouses once an hour. On a completely different clock, incoming checkouts arrive continuously and need strict input validation, atomic stock reservation, payment/warehouse/carrier orchestration, and clean rollbacks whenever a downstream call fails. Treating both clocks as one tangled loop usually breaks under latency, timeouts, or stale state long before the math gets tested.

Project Kallisto separates those responsibilities across clean boundaries so each layer can be reasoned about, audited, and swapped independently:

- **Strategic & financial layer:** Revenue is modeled under principal GAAP ASC 606 recognition (net of expected returns) with ASC 330 lower-of-cost-or-NRV salvage write-downs at hour 24, single-accrual end-of-hour holding costs, and a market-anchored reference price with loss aversion ($\lambda = 2.25$).
- **Operational layer:** One national reserve pool co-located with the Wuhan campus (`g = 2`, `0.00 km` transfer distance) feeds five regional warehouses via priority-weighted KKT water-filling and bounded Hamilton largest-remainder rounding, enforcing exact unit mass conservation.
- **Systems & reliability layer:** Pure domain and application layers carry zero database, HTTP, or I/O imports. Checkouts pass through closed Pydantic v2 schemas (`extra="forbid"`), consistent-hash `CompareAndSet` shards, idempotency-first 4-step compensating sagas, a fenced outbox, and a tip-bound SHA-256 hash chain over a 45-table DuckDB spine.
- **Decision & ML layer:** Four sequential decision policies share equal 4-point train-split tuning budgets and a margin-safe monotonic markdown guard (`{0%, 10%, 20%, 30%, 40%}`): a static velocity fallback (`PFA`), a Bayesian-OED-tuned parametric markup policy (`CFA`), a piecewise-linear concave value approximation (`VFA`), and a receding-horizon HiGHS LP lookahead (`LP-CFA`).

![Project Kallisto Two-Timescale Architecture](docs/diagrams/kallisto_architecture_overview.png)

## Scope & Honest Boundaries

Because portfolios are only useful when their caveats are easy to inspect, here is what runs out of the box versus what is intentionally scoped as offline or simulated:

- **Self-contained runtime:** All 37 pure-Python kernel primitives (`numpy` and `scipy` only) are vendored under [`src/kallisto_flash_pricing/_kernels/`](src/kallisto_flash_pricing/_kernels/README.md). A fresh clone installs, lints, type-checks, and runs all 90 tests offline without any external private repository.
- **Core engine vs. offline diagnostic toolkit:** [`core/services/epistemic_belief_service.py`](src/kallisto_flash_pricing/core/services/epistemic_belief_service.py) groups 11 estimator methods across 10 vendored econometric, causal, and tail-risk modules. Two (POT-GPD tail risk and Sinkhorn OT drift) are called by the SRE/chaos service, three (Manski partial-ID bounds, Nagle EVE pricing, and Bojinov minimax switchback design) are exposed on `POST /v1/counterfactual/evaluate`, and the remaining six (SMC viral intensity, censored-demand active learning, Bühlmann-Straub shrinkage, SafeBayes eta, competing-risk claim realization, and SWITCH-DR OPE) are offline diagnostic utilities not invoked inside the closed-loop hourly simulator.
- **Reference HTTP adapter:** The 8-route Starlette API in [`infrastructure/adapters/api/main.py`](src/kallisto_flash_pricing/infrastructure/adapters/api/main.py) defaults to deterministic in-memory fake payment, warehouse, and carrier gateways (`service_fakes.py`) for local testing, chaos injection, and contract verification.
- **Open-benchmark data & synthetic overlay:** Tournaments calibrate from **JD.com MSOM 2020** (`549,989` raw / `258,659` 1P clean orders, `31` days, `0` empirical rival price scrapes) and **FreshRetailNet-50K** (`116.4M` store-hours, `24.73%` out-of-stock rate, Gaussian and shifted `log1p` Log-Normal Tobit EM de-censoring), volume-normalized to 280 units/SKU. Because JD.com MSOM 2020 has no competitor scrapes, odd-indexed campaigns (`50%` of tournament and frontier runs) apply a synthetic `-35%` rival-price crash at hour 10. No live merchant production data is connected, so the release readiness gate stays locked (`production_capitalization_unlocked = False`).
- **Latency measurement scope:** Reported micro-checkout `p99` values measure the pure in-memory checkout core (excluding network round-trips and database I/O). Committed sequential fixture JSONs record `34.7–90.6 µs` across 48 cold post-LP samples (`25.6 µs` on the frontier sweep; `~5.9 µs` warmed median across 15 repeats), all `16×–58×` below the `1,500 µs` SLA. Single-host `perf_counter()` timings vary with CPU frequency and GC jitter (an earlier quiet-CPU boost run captured in the overview diagram recorded `26.0–34.5 µs`, `4.3 ms` CFA, and `2.1 ms` VFA).

## Empirical Open-Benchmark Results (CRN Paired Evaluation)

All policies are evaluated on identical Common Random Numbers (CRN) scenarios with the same margin-safe action shield and equal 4-point train-split tuning budgets (`data/fixtures/`).

| Suite / Policy | Class | Mean Net GAAP (CNY) | Sell-Through | p95 Overhang | Max Ref. Erosion | Macro p99 (µs) | Micro p99 (µs) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5-SKU Oracle (`31 x 24h`, 10 train) | UB | 69,552.65 | — | — | — | — | — |
| 5-SKU `LP-CFA` (`theta* = 0.85`) | DLA | **56,042.50** | 82.13% | 28.82% | 21.67% | 73,051.9 | 90.6 |
| 5-SKU `ParametricMarkupCFA` | CFA | 44,295.41 | 87.62% | 18.93% | 25.02% | 1,974.8 | 90.6 |
| 5-SKU `CaveInventoryVFA` (tuned) | VFA | 41,556.44 | 70.90% | 35.43% | 27.38% | 632.8 | 90.6 |
| 5-SKU `StaticMarkdownPFA` (shielded) | PFA | 12,513.79 | 98.25% | 3.93% | 38.28% | 161.4 | 90.6 |
| 20-SKU Oracle (`10 x 24h`, 4 train) | UB | 231,340.06 | — | — | — | — | — |
| 20-SKU `LP-CFA` (`theta* = 0.85`) | DLA | **185,249.58** | 82.18% | 25.74% | 21.19% | 197,688.1 | 73.1 |
| Synthetic Oracle (`6 x 24h`, 5 SKUs) | UB | 115,238.09 | — | — | — | — | — |
| Synthetic `LP-CFA` (`theta* = 1.25`) | DLA | **91,020.09** | 87.79% | 21.75% | 21.14% | 44,337.7 | 34.7 |

Key trade-offs observed in the fixtures:

- **Separable policy scaling:** Refactoring `CFA` and `VFA` scoring from `O(|I|^2)` to separable `O(|I|)` per-SKU scoring preserved bit-exact decisions (`0.00 CNY` drift) while cutting committed 20-SKU macro `p99` latency by `15.5×` (`93.4 → 6.0 ms`) on `CFA` and `24.5×` (`60.1 → 2.5 ms`) on `VFA` (reaching `21.7×` / `28.1×` on cold-boost quiet runs shown in the architecture overview diagram).
- **Parity honesty:** On real 31-day scaled JD.com gross revenue (`CNY 142,898`), Stage 2 parity flags a genuine regime gap against simulated `StaticMarkdownPFA` (`CNY 118,873`, `PIT = 0.000`), reflecting milder real-world discounting combined with the synthetic `-35%` rival-crash overlay. On matched-regime 20-SKU out-of-sample blocks, Stage 2 passes (`PIT = 0.600`).
- **Guardrail trade-off frontier:** In the 14-point ceteris-paribus sweep (`data/fixtures/empirical_guardrail_frontier_v1.json`), `LP-CFA` reaches `99.37%` sell-through and `1.48%` p95 overhang at `(lambda_overhang = 50, lambda_brand = 0)`, while `ParametricMarkupCFA` at `(50, 600)` improves all four metrics simultaneously over `(0, 0)` (`+7.80%` Net GAAP). Under `-35%` rival crashes, hitting all three aggressive guardrails simultaneously (`>= 96%` sell-through, `<= 4%` overhang, `<= 18%` erosion) remains outside the feasible frontier.
- **Fault injection:** The 4-scenario chaos harness (bot contention, 50% carrier outage rollback, `-35%` competitor crash, ledger tamper detection) preserves `4/4` invariants with guards enabled versus `0/4` on the unshielded negative control.

## Quickstart

Clone and run the full quality gate without downloading external datasets (all committed test fixtures work locally):

```bash
git clone https://github.com/claudiocabrerayoung/kallisto_flash_pricing.git
cd kallisto_flash_pricing
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -e ".[dev]"
make check        # Ruff lint + format, mypy --strict, and 90 pytest/Hypothesis tests
make audit        # Hexagonal isolation, zero builtin hash(), zero private imports
```

To reproduce the empirical open-benchmark calibration and tournament runs (downloads ~221 MB locally into Git-ignored `data/raw/` with SHA-256 verification):

```bash
make ingest                     # Create local 45-table DuckDB spine (migrations 001–003)
make fetch-data                 # Download & SHA-256 verify JD.com MSOM 2020 + FreshRetailNet-50K
make ingest-empirical           # Bronze -> Silver -> Gold calibration ETL
make simulate-empirical         # 31x24h empirical 5-SKU tournament
make simulate-empirical-20sku   # 10x24h empirical 20-SKU tournament
make simulate-frontier          # 14-point guardrail efficient frontier sweep
```

To start the reference Starlette HTTP adapter locally (optional `[server]` extra):

```bash
pip install -e ".[server]"
uvicorn kallisto_flash_pricing.infrastructure.adapters.api.main:app --reload
```

## Documentation & Whitepapers

- **Architecture & Framing:** [System Design & 13-Diagram Atlas](docs/architecture/system_design.md) · [Execution Blueprint](docs/architecture/Project_Kallisto_Master_Execution_Blueprint.md) · [Verification Report](docs/architecture/Kallisto_Verification_Report.md) · [Operational Narrative](docs/architecture/Powell_Section_1_8_Operational_Narrative.md) · [Framing Questions](docs/architecture/Powell_Section_1_8_Framing_Questions.md)
- **Diagrams:** [docs/diagrams/README.md](docs/diagrams/README.md)
- **Three-Volume PDF Monograph Series (APA 7th, reproducible via `make whitepaper`):**
  - Monograph I — Technical & Empirical Whitepaper: [docs/whitepaper/main.pdf](docs/whitepaper/main.pdf)
  - Monograph II — Executive & Flash Operations Playbook (zero-equation): [docs/whitepaper/ecommerce_flash_pricing_operations/main.pdf](docs/whitepaper/ecommerce_flash_pricing_operations/main.pdf)
  - Monograph III — Mathematical, Statistical & Economic Foundations: [docs/whitepaper/mathematics_statistics_and_economics/main.pdf](docs/whitepaper/mathematics_statistics_and_economics/main.pdf)

## Repository Layout

```text
src/kallisto_flash_pricing/
  core/domain/            # Entities, topology, pricing, water-filling, shield, policies, UMF
  core/ports/             # Abstract ports (parser, gateways, analytics repository)
  core/services/          # GAAP, CRN evaluation & parity, checkout saga, SRE/chaos, offline diagnostics
  application/            # Campaign orchestrator, CRN tournament harness, CLI simulator
  infrastructure/         # Pydantic/order parser, DuckDB adapter, ETL, Starlette API, fakes
  _kernels/               # Vendored pure-Python primitives (numpy + scipy only)
scripts/                  # Dataset fetcher, DuckDB migrations (001–003), calibration ETL
tests/                    # 90 unit, integration, contract, chaos, and Hypothesis property tests
data/fixtures/            # Committed benchmark results and SHA-256 ingestion manifest
docs/                     # Architecture docs, 13-diagram atlas, and 3 LaTeX monographs
```

## Dataset Attribution & License

- **Code:** Copyright (c) 2026 Claudio Cabrera. Available under the [PolyForm Noncommercial License 1.0.0](LICENSE) for personal, academic, research, and evaluation use. Commercial use is not permitted under this license; for commercial licensing or consulting inquiries, contact `cld.config@gmail.com`.
- **Third-Party Empirical Datasets (not redistributed in this repo):**
  - *JD.com MSOM 2020 Data-Driven Challenge* (Shen, Tang, Wu, Yuan, & Zhou, 2024, *Manufacturing & Service Operations Management*, 26(1), 2–10; published online Dec 2020). Fetched directly from Hugging Face via `scripts/fetch_empirical_datasets.py`; subject to upstream academic dataset terms.
  - *FreshRetailNet-50K* (Dingdong-Inc, 2025). Fetched directly from Hugging Face via `scripts/fetch_empirical_datasets.py`; subject to upstream dataset license terms.

If you deploy pricing or inventory optimization under real traffic, I'm always happy to compare notes on where boundary hygiene, concurrency, or solver latency show up first.
