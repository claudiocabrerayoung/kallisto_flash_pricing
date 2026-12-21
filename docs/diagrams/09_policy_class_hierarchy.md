# 09 — Powell Policy Meta-Class Hierarchy & Vendored Solvers

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
classDiagram
    class PFAPolicy {
        <<Abstract Base>>
        +policy_class() PolicyClass
        +get_action(state, feasible_actions, t)
    }
    class CFAPolicy {
        <<Abstract Base>>
        +policy_class() PolicyClass
        +modified_contribution(state, action, t) float
        +get_action(state, feasible_actions, t)
    }
    class VFAPolicy {
        <<Abstract Base>>
        +policy_class() PolicyClass
        +approximate_value(post_state, t) float
        +get_action(state, feasible_actions, t)
    }
    class DLAPolicy {
        <<Abstract Base>>
        +policy_class() PolicyClass
        +solve_lookahead_model(state, feasible_actions, t)
    }
    class StaticMarkdownPFA {
        +initial_total_by_sku dict
        +enforce_margin_shield bool
        +tariff KallistoTariffSchedule
        +get_action(state, feasible_actions, t) KallistoMacroAction
    }
    class ParametricMarkupCFA {
        +theta tuple
        +lambda_overhang float
        +lambda_brand float
        +enforce_margin_shield bool
        +action_shield FlashActionShield
        +modified_contribution(state, action, t) float
        +calibrate_with_boed(candidate_thetas, evaluator_fn) tuple
    }
    class CaveInventoryVFA {
        +approximators dict~PiecewiseLinearCaveApproximator~
        +init_slope_scale float
        +release_fraction float
        +update_alpha float
        +lambda_overhang float
        +lambda_brand float
        +enforce_margin_shield bool
        +verify_all_concave() bool
        +expected_continuation_value(post_state, t) float
        +observe_and_update_slopes(zone, sku, stock, pi_minus, pi_plus) bool
    }
    class RollingHorizonDLA {
        +lookahead_horizon int
        +theta_buffer float
        +lambda_overhang float
        +lambda_brand float
        +enforce_margin_shield bool
        +last_shadow_prices dict
        +solve_lookahead_model(state, feasible_actions, t) KallistoMacroAction
    }
    class PiecewiseLinearCaveApproximator {
        <<Vendored adp_solvers>>
        +evaluate(s) float
        +evaluate_separable(approximators, counts) float
        +update(s, pi_minus, pi_plus, alpha)
        +is_concave() bool
    }
    class CFABayesianOEDOptimizer {
        <<Vendored optimal_experimental_design>>
        +select_next_experiment_optimality(criterion) tuple
        +record_simulation_outcome(arm_idx, perf)
    }
    class SciPyHiGHSSolver {
        <<Vendored optimization_solvers>>
        +build_model(name)
        +add_variable(name, lb, ub)
        +add_constraint(expr, sense, rhs)
        +solve() dict
    }

    PFAPolicy <|-- StaticMarkdownPFA
    CFAPolicy <|-- ParametricMarkupCFA
    VFAPolicy <|-- CaveInventoryVFA
    DLAPolicy <|-- RollingHorizonDLA
    ParametricMarkupCFA ..> CFABayesianOEDOptimizer : D-optimal BOED
    CaveInventoryVFA *-- PiecewiseLinearCaveApproximator : Godfrey-Powell concave slopes
    RollingHorizonDLA ..> SciPyHiGHSSolver : LP-CFA when theta_buffer > 0
```

### Why this matters
Comparing a tuned optimizer against an untuned heuristic teaches very little. Giving all four Powell policy families a shared abstract contract, identical action-shield rules, and equal 4-point train-split tuning budgets turns policy choice into an honest engineering trade-off between revenue, sell-through, brand erosion, and macro latency (`161 µs` PFA up to `198 ms` 20-SKU LP-CFA). Both `CFA` and `VFA` exploit per-SKU separability so 20-SKU scoring stays `O(|I|)` rather than quadratic `O(|I|^2)`.

### Legend & key terms
- **`PFA` (`StaticMarkdownPFA`)**: Fast velocity-threshold rule ladder used as baseline and SRE safe fallback.
- **`CFA` (`ParametricMarkupCFA`)**: Parametric markup tuned via Bayesian Optimal Experimental Design (`BOED`, D-optimal = maximizing log-determinant information gain), scoring each SKU independently in `O(|I|)`.
- **`VFA` (`CaveInventoryVFA`)**: Separable piecewise-linear concave value curves (`CAVE`), preserving monotonically non-increasing marginal value of extra stock.
- **`DLA` / `LP-CFA` (`RollingHorizonDLA`)**: Receding 6-hour HiGHS linear program; becomes a tuned hybrid `LP-CFA` when `theta_buffer > 0`.
- **`lambda_overhang`, `lambda_brand`**: Optional Lagrangian penalties balancing midnight unsold overhang against reference-price erosion.

### Where to read the code
- Policies: [`src/kallisto_flash_pricing/core/domain/policies/`](../../src/kallisto_flash_pricing/core/domain/policies/)
- Vendored solvers: [`src/kallisto_flash_pricing/_kernels/domains/optimization_solvers.py`](../../src/kallisto_flash_pricing/_kernels/domains/optimization_solvers.py)
- Separability & policy tests: [`tests/test_decision_factory_integration.py`](../../tests/test_decision_factory_integration.py)
