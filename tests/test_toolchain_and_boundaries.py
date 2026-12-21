"""Toolchain, package metadata, vendored-kernel, and hexagonal boundary tests."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import kallisto_flash_pricing

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_version_metadata() -> None:
    """Verify package imports cleanly and exposes expected version."""
    assert kallisto_flash_pricing.__version__ == "0.1.0"


def test_vendored_kernels_are_self_contained() -> None:
    """Verify vendored kernels import cleanly and zero private external imports remain."""
    solvers = importlib.import_module(
        "kallisto_flash_pricing._kernels.domains.optimization_solvers"
    )
    assert hasattr(solvers, "SciPyHiGHSSolver")

    powell = importlib.import_module("kallisto_flash_pricing._kernels.core.powell_core")
    assert hasattr(powell, "SystemModel")

    offenders: list[str] = []
    for folder in ("src", "tests", "scripts"):
        root = REPO_ROOT / folder
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "enterprise_engine" or alias.name.startswith(
                            "enterprise_engine."
                        ):
                            offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}")
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and (
                        node.module == "enterprise_engine"
                        or node.module.startswith("enterprise_engine.")
                    )
                ):
                    offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not offenders, f"External private imports found: {offenders}"


def test_hexagonal_core_and_application_isolation() -> None:
    """Verify core/ and application/ never import DB, HTTP, or infrastructure adapters."""
    pkg_dir = REPO_ROOT / "src" / "kallisto_flash_pricing"
    core_dir = pkg_dir / "core"
    app_dir = pkg_dir / "application"

    assert (core_dir / "domain").exists()
    assert (core_dir / "ports").exists()
    assert (core_dir / "services").exists()
    assert app_dir.exists()

    banned = (
        "duckdb",
        "starlette",
        "fastapi",
        "httpx",
        "requests",
        "urllib",
        "kallisto_flash_pricing.infrastructure",
    )

    violations: list[str] = []
    for root in (core_dir, app_dir):
        for py_file in sorted(root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                    lineno = node.lineno
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                    lineno = node.lineno
                else:
                    continue
                for mod in mods:
                    if any(mod == b or mod.startswith(f"{b}.") for b in banned):
                        violations.append(
                            f"{py_file.relative_to(REPO_ROOT)}:{lineno} imports {mod}"
                        )

    assert not violations, f"Hexagonal boundary violations: {violations}"
