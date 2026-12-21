from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


class AbstractOptimizationSolver(ABC):
    """
    Hexagonal port interface for continuous and discrete optimization engines.

    This interface obeys Domain-Driven Design (Evans) by isolating the construction of the
    mathematical AST (A, b, c, x) from the physical execution mechanics of third-party
    algorithmic solvers (e.g., SciPy HiGHS, PuLP, Gurobi).
    """

    @abstractmethod
    def build_model(self, name: str = "EnterpriseOptimizationModel") -> None:
        """
        Initializes the abstract mathematical model or the underlying solver environment.
        """

    @abstractmethod
    def add_variable(
        self,
        name: str,
        lower_bound: float | None = 0.0,
        upper_bound: float | None = None,
        is_integer: bool = False,
    ) -> Any:
        """
        Registers a mathematical decision variable (x_t) in the model space.
        Returns an abstract representation of the variable to be used in expressions.
        """

    @abstractmethod
    def set_objective(self, expression: Any, maximize: bool = True) -> None:
        """
        Defines the canonical objective function: max/min c^T x.
        """

    @abstractmethod
    def add_constraint(self, expression: Any, sense: str, rhs: float, name: str = "") -> None:
        """
        Injects a structural inequality or equality constraint into the model:
        A x <= b, or A_eq x = b_eq.

        Args:
            expression: The left-hand side mathematical expression (A x).
            sense: The canonical operator ('<=', '>=', '==').
            rhs: The right-hand side scalar bound (b).
            name: Optional constraint identifier for shadow price retrieval.
        """

    @abstractmethod
    def solve(self) -> dict[str, Any]:
        """
        Executes the algorithmic mechanics (e.g., Simplex, Interior Point).

        Returns:
            A standardized payload containing:
            - 'status': The solver status string (e.g., 'OPTIMAL', 'INFEASIBLE')
            - 'objective_value': The optimal value of the objective function.
            - 'variables': A dictionary mapping variable names to their optimal values (x*).
            - 'shadow_prices': (Optional) Dual values for the structural constraints.
        """


@dataclass(frozen=True, slots=True)
class _VariableSpec:
    name: str
    index: int
    lower_bound: float
    upper_bound: float
    is_integer: bool


@dataclass(frozen=True, slots=True)
class _ConstraintSpec:
    name: str
    coefficients: dict[str, float]
    sense: str
    rhs: float


class SciPyHiGHSSolver(AbstractOptimizationSolver):
    """
    Concrete HiGHS-backed LP and MILP adapter implementing `AbstractOptimizationSolver`.

    Grounded in Huangfu & Hall (2018, *Math. Prog. Comp.* 10:119-142, published online 2017,
    PAMI/SIP parallel dual revised simplex underlying HiGHS) and Virtanen et al. (2020, *Nature Methods*
    / arXiv:1907.10121, SciPy `linprog`/`milp`).

    Solves continuous Linear Programs via `scipy.optimize.linprog(..., method=...)` (`highs`, `highs-ds`,
    or `highs-ipm`) with exact dual shadow prices (`dZ*/db_i` in the configured maximize/minimize
    direction), and Mixed-Integer Linear Programs via `scipy.optimize.milp` (HiGHS branch-and-cut).
    """

    def __init__(self, method: Literal["highs", "highs-ds", "highs-ipm"] = "highs") -> None:
        self._method: Literal["highs", "highs-ds", "highs-ipm"] = method
        self._model_name: str = "EnterpriseOptimizationModel"
        self._vars: dict[str, _VariableSpec] = {}
        self._var_order: list[str] = []
        self._objective: dict[str, float] = {}
        self._maximize: bool = True
        self._constraints: list[_ConstraintSpec] = []
        self._used_constraint_names: set[str] = set()

    def build_model(self, name: str = "EnterpriseOptimizationModel") -> None:
        """Reset solver buffers and initialize a fresh optimization model."""
        self._model_name = name
        self._vars.clear()
        self._var_order.clear()
        self._objective.clear()
        self._maximize = True
        self._constraints.clear()
        self._used_constraint_names.clear()

    def add_variable(
        self,
        name: str,
        lower_bound: float | None = 0.0,
        upper_bound: float | None = None,
        is_integer: bool = False,
    ) -> str:
        """Register a named continuous, integer, or binary variable and return its handle."""
        if not name or not name.strip():
            raise ValueError("Variable name must be non-empty.")
        if name in self._vars:
            raise ValueError(f"Duplicate variable name: '{name}'.")
        lb = -np.inf if lower_bound is None else float(lower_bound)
        ub = np.inf if upper_bound is None else float(upper_bound)
        if lb > ub:
            raise ValueError(f"Variable '{name}' has lower_bound {lb} > upper_bound {ub}.")
        spec = _VariableSpec(
            name=name,
            index=len(self._var_order),
            lower_bound=lb,
            upper_bound=ub,
            is_integer=bool(is_integer),
        )
        self._vars[name] = spec
        self._var_order.append(name)
        return name

    def set_objective(self, expression: Mapping[str, float], maximize: bool = True) -> None:
        """Set affine objective mapping `{var_name: coefficient}` and optimization direction."""
        cleaned: dict[str, float] = {}
        for var_name, coeff in expression.items():
            if var_name not in self._vars:
                raise KeyError(f"Unknown variable '{var_name}' in objective expression.")
            cleaned[var_name] = float(coeff)
        self._objective = cleaned
        self._maximize = bool(maximize)

    def add_constraint(
        self,
        expression: Mapping[str, float],
        sense: str,
        rhs: float,
        name: str = "",
    ) -> None:
        """Add linear constraint `sum(coeff_i * x_i) <sense> rhs` where sense in `<=`, `>=`, `==`."""
        if sense not in {"<=", ">=", "=="}:
            raise ValueError(
                f"Unsupported constraint sense '{sense}'; expected '<=', '>=', or '=='."
            )
        cleaned: dict[str, float] = {}
        for var_name, coeff in expression.items():
            if var_name not in self._vars:
                raise KeyError(f"Unknown variable '{var_name}' in constraint expression.")
            val = float(coeff)
            if val != 0.0:
                cleaned[var_name] = val
        c_name = name.strip() or f"c_{len(self._constraints)}"
        if c_name in self._used_constraint_names:
            raise ValueError(f"Duplicate constraint name: '{c_name}'.")
        self._used_constraint_names.add(c_name)
        self._constraints.append(
            _ConstraintSpec(
                name=c_name,
                coefficients=cleaned,
                sense=sense,
                rhs=float(rhs),
            )
        )

    def _compile_vectors(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[tuple[str, str, int, np.ndarray, float]],
    ]:
        n_vars = len(self._var_order)
        if n_vars == 0:
            raise ValueError("Cannot solve optimization model with zero variables.")
        c_vec = np.zeros(n_vars, dtype=np.float64)
        obj_sign = -1.0 if self._maximize else 1.0
        for var_name, coeff in self._objective.items():
            c_vec[self._vars[var_name].index] = obj_sign * coeff

        lb = np.array([self._vars[v].lower_bound for v in self._var_order], dtype=np.float64)
        ub = np.array([self._vars[v].upper_bound for v in self._var_order], dtype=np.float64)
        integrality = np.array(
            [1 if self._vars[v].is_integer else 0 for v in self._var_order],
            dtype=np.int64,
        )

        compiled_rows: list[tuple[str, str, int, np.ndarray, float]] = []
        for idx, con in enumerate(self._constraints):
            row = np.zeros(n_vars, dtype=np.float64)
            for var_name, coeff in con.coefficients.items():
                row[self._vars[var_name].index] = coeff
            compiled_rows.append((con.name, con.sense, idx, row, con.rhs))
        return c_vec, lb, ub, integrality, compiled_rows

    def _solve_continuous_lp(
        self,
        c_vec: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        compiled_rows: list[tuple[str, str, int, np.ndarray, float]],
        t0: float,
    ) -> dict[str, Any]:
        ub_rows: list[np.ndarray] = []
        ub_rhs: list[float] = []
        ub_meta: list[tuple[str, str]] = []
        eq_rows: list[np.ndarray] = []
        eq_rhs: list[float] = []
        eq_meta: list[str] = []

        for c_name, sense, _idx, row, rhs in compiled_rows:
            if sense == "<=":
                ub_rows.append(row)
                ub_rhs.append(rhs)
                ub_meta.append((c_name, "<="))
            elif sense == ">=":
                ub_rows.append(-row)
                ub_rhs.append(-rhs)
                ub_meta.append((c_name, ">="))
            else:
                eq_rows.append(row)
                eq_rhs.append(rhs)
                eq_meta.append(c_name)

        bounds = [(float(lo), float(hi)) for lo, hi in zip(lb, ub, strict=True)]
        res = linprog(
            c=c_vec,
            A_ub=np.vstack(ub_rows) if ub_rows else None,
            b_ub=np.array(ub_rhs, dtype=np.float64) if ub_rhs else None,
            A_eq=np.vstack(eq_rows) if eq_rows else None,
            b_eq=np.array(eq_rhs, dtype=np.float64) if eq_rhs else None,
            bounds=bounds,
            method=self._method,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        if res.status == 2:
            return {
                "status": "INFEASIBLE",
                "objective_value": None,
                "variables": {},
                "shadow_prices": {},
                "wall_time_ms": wall_ms,
            }
        if res.status == 3:
            return {
                "status": "UNBOUNDED",
                "objective_value": None,
                "variables": {},
                "shadow_prices": {},
                "wall_time_ms": wall_ms,
            }
        if not res.success or res.x is None or res.fun is None:
            return {
                "status": "ERROR",
                "objective_value": None,
                "variables": {},
                "shadow_prices": {},
                "wall_time_ms": wall_ms,
                "message": str(getattr(res, "message", "LP solver failed")),
            }

        raw_fun = float(res.fun)
        obj_val = float(-raw_fun if self._maximize else raw_fun)
        if abs(obj_val) < 1e-12:
            obj_val = 0.0
        var_map = {
            var_name: (0.0 if abs(float(res.x[i])) < 1e-12 else float(res.x[i]))
            for i, var_name in enumerate(self._var_order)
        }

        shadow_prices: dict[str, float] = {}
        obj_sign = -1.0 if self._maximize else 1.0
        if (
            ub_rows
            and getattr(res, "ineqlin", None) is not None
            and res.ineqlin.marginals is not None
        ):
            for (c_name, sense), marg in zip(ub_meta, res.ineqlin.marginals, strict=True):
                rhs_sign = -1.0 if sense == ">=" else 1.0
                dual = obj_sign * rhs_sign * float(marg)
                shadow_prices[c_name] = 0.0 if abs(dual) < 1e-12 else dual
        if eq_rows and getattr(res, "eqlin", None) is not None and res.eqlin.marginals is not None:
            for c_name, marg in zip(eq_meta, res.eqlin.marginals, strict=True):
                dual = obj_sign * float(marg)
                shadow_prices[c_name] = 0.0 if abs(dual) < 1e-12 else dual

        return {
            "status": "OPTIMAL",
            "objective_value": obj_val,
            "variables": var_map,
            "shadow_prices": shadow_prices,
            "wall_time_ms": wall_ms,
        }

    def solve_lp_relaxation_shadow_prices(self) -> dict[str, float]:
        """Solve the continuous LP relaxation to extract constraint shadow prices."""
        c_vec, lb, ub, _integrality, compiled_rows = self._compile_vectors()
        lp_payload = self._solve_continuous_lp(c_vec, lb, ub, compiled_rows, time.perf_counter())
        return dict(lp_payload.get("shadow_prices", {}))

    def solve(self) -> dict[str, Any]:
        """Solve the compiled LP or MILP via HiGHS and return standardized status, vars & duals."""
        t0 = time.perf_counter()
        c_vec, lb, ub, integrality, compiled_rows = self._compile_vectors()
        if not bool(np.any(integrality > 0)):
            return self._solve_continuous_lp(c_vec, lb, ub, compiled_rows, t0)

        constraints_arg: LinearConstraint | None = None
        if compiled_rows:
            a_rows: list[np.ndarray] = []
            c_lb: list[float] = []
            c_ub: list[float] = []
            for _c_name, sense, _idx, row, rhs in compiled_rows:
                a_rows.append(row)
                if sense == "<=":
                    c_lb.append(-np.inf)
                    c_ub.append(rhs)
                elif sense == ">=":
                    c_lb.append(rhs)
                    c_ub.append(np.inf)
                else:
                    c_lb.append(rhs)
                    c_ub.append(rhs)
            constraints_arg = LinearConstraint(np.vstack(a_rows), c_lb, c_ub)

        res = milp(
            c=c_vec,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=constraints_arg,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        if res.status == 1 and res.x is None:
            return {
                "status": "ERROR",
                "objective_value": None,
                "variables": {},
                "shadow_prices": {},
                "wall_time_ms": wall_ms,
                "message": str(getattr(res, "message", "MILP iteration limit")),
            }
        if res.status == 2:
            return {
                "status": "INFEASIBLE",
                "objective_value": None,
                "variables": {},
                "shadow_prices": {},
                "wall_time_ms": wall_ms,
            }
        if res.status == 3:
            return {
                "status": "UNBOUNDED",
                "objective_value": None,
                "variables": {},
                "shadow_prices": {},
                "wall_time_ms": wall_ms,
            }
        if not res.success or res.x is None or res.fun is None:
            return {
                "status": "ERROR",
                "objective_value": None,
                "variables": {},
                "shadow_prices": {},
                "wall_time_ms": wall_ms,
                "message": str(getattr(res, "message", "MILP solver failed")),
            }

        raw_fun = float(res.fun)
        obj_val = float(-raw_fun if self._maximize else raw_fun)
        if abs(obj_val) < 1e-12:
            obj_val = 0.0
        var_map: dict[str, float] = {}
        for i, var_name in enumerate(self._var_order):
            val = float(res.x[i])
            if self._vars[var_name].is_integer:
                val = float(round(val))
            var_map[var_name] = 0.0 if abs(val) < 1e-12 else val

        return {
            "status": "OPTIMAL",
            "objective_value": obj_val,
            "variables": var_map,
            "shadow_prices": {},
            "wall_time_ms": wall_ms,
        }
