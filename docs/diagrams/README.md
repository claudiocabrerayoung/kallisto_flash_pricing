# Project Kallisto — 13-Diagram Architectural Atlas

Every diagram file in this directory is designed to be read on its own. Each file pairs a strict base-theme Mermaid blueprint (`'htmlLabels': false`, zero `<br>` / `\n` / bare `&`, quoted special-character labels) with three short sections: **Why this matters**, **Legend & key terms**, and **Where to read the code**.

For a fast side-by-side overview before diving into individual diagrams, start with the Excalifont whiteboard diagram: [kallisto_architecture_overview.png](kallisto_architecture_overview.png).

| # | File | Diagram Type | Scope |
| :--- | :--- | :--- | :--- |
| 01 | [01_system_context_and_runtime_boundaries.md](01_system_context_and_runtime_boundaries.md) | `flowchart TB` | System context, Starlette reference API, 45-table DuckDB spine, vendored `_kernels/`, readiness gate |
| 02 | [02_hexagonal_architecture_and_ports.md](02_hexagonal_architecture_and_ports.md) | `flowchart LR` | Hexagonal isolation across `core/`, `application/`, `infrastructure/`, and empirical ETL |
| 03 | [03_perimeter_defense_parse_dont_validate.md](03_perimeter_defense_parse_dont_validate.md) | `flowchart TD` | Input parsing gates, closed Pydantic schema, SQLi/bool/NaN rejection |
| 04 | [04_two_timescale_macro_micro_loop.md](04_two_timescale_macro_micro_loop.md) | `sequenceDiagram` | Hourly macro (`t=0..23`) and micro arrival (`n=1..N_t`) loop with single-accrual holding |
| 05 | [05_umf_five_tuple_and_epistemic_stack.md](05_umf_five_tuple_and_epistemic_stack.md) | `flowchart TD` | Powell 5-tuple separating control-loop, SRE/API, offline diagnostics, and ETL modules |
| 06 | [06_action_shield_and_monotonic_guard.md](06_action_shield_and_monotonic_guard.md) | `flowchart TD` | `FlashActionShield`, `margin_safe_markdown_tiers`, monotonic ladder, `[0, 250]` dual clipping |
| 07 | [07_harel_orthogonal_flash_statecharts.md](07_harel_orthogonal_flash_statecharts.md) | `stateDiagram-v2` | Orthogonal Campaign, Inventory Shard (`Dispatched --> AvailableATP`), and Checkout/ASC 606 |
| 08 | [08_four_step_saga_and_fenced_outbox.md](08_four_step_saga_and_fenced_outbox.md) | `sequenceDiagram` | 4-step Garcia-Molina Saga, `C3->C2->C1` compensation, fenced outbox, hash chain |
| 09 | [09_policy_class_hierarchy.md](09_policy_class_hierarchy.md) | `classDiagram` | 4 Powell policy classes, equal tuning parameters, and vendored solvers |
| 10 | [10_duckdb_spine_erd_and_metric_pyramid.md](10_duckdb_spine_erd_and_metric_pyramid.md) | `erDiagram` + `flowchart TD` + `xychart-beta` | 45-table DuckDB spine (`001+002+003`), metric hierarchy, empirical 5-SKU benchmark |
| 11 | [11_wuhan_colocation_topology.md](11_wuhan_colocation_topology.md) | `flowchart TB` | Wuhan co-location surjection (`phi(0)=phi(3)=2`, `D_{0,3}=0.00 km`) and 5 regional zones |
| 12 | [12_sre_burn_rate_and_chap_chaos.md](12_sre_burn_rate_and_chap_chaos.md) | `flowchart LR` | 27-field SRE multi-window burn-rate gates (`1.5x/6.0x/14.4x`) and 4-scenario chaos runner |
| 13 | [13_decision_factory_empirical_pipeline.md](13_decision_factory_empirical_pipeline.md) | `flowchart TD` | Parity-first evaluation, Medallion ETL, equal 4-point tuning, complexity gate, 5-world stress, frontier |

Color classes used across flowcharts: **Blue** = pure core/solvers · **Green** = I/O adapters & runtime monitors · **Amber** = storage/events/calibration · **Red** = guards & failure paths · **Slate** = external actors · **Dashed violet** = offline-only utilities or gated live production inputs.

All 13 diagrams are mirrored verbatim in [../architecture/system_design.md](../architecture/system_design.md).
