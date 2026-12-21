# Vendored Core Kernels (`_kernels/`)

This directory vendors the 37 pure-Python leaf modules used by `kallisto_flash_pricing` (optimization, econometric estimation, stochastic decision abstractions, GAAP accounting helpers, concurrency, SRE, and storage protocols). They depend only on the Python standard library, `numpy`, and `scipy`.

They are bundled directly inside the package so a fresh clone installs, type-checks, and runs all tests offline with zero external private-repository dependencies. Every module under `src/kallisto_flash_pricing/`, including all 37 vendored modules in `_kernels/`, runs under `mypy --strict` and Ruff checks.
