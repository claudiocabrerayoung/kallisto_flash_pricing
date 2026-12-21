# ==============================================================================
# KALLISTO_FLASH_PRICING - MAKEFILE
# ==============================================================================

PYTHON ?= $(if $(wildcard .venv/bin/python3),.venv/bin/python3,python3)
PIP ?= $(if $(wildcard .venv/bin/pip),.venv/bin/pip,pip)
SRC_DIR := src/kallisto_flash_pricing
CORE_DIR := $(SRC_DIR)/core
APP_DIR := $(SRC_DIR)/application
TEST_DIR := tests/
SCRIPTS_DIR := scripts/
WHITEPAPER_DIRS := docs/whitepaper docs/whitepaper/ecommerce_flash_pricing_operations docs/whitepaper/mathematics_statistics_and_economics

.PHONY: help install install-dev test lint format typecheck check audit ingest fetch-data ingest-empirical simulate simulate-empirical simulate-empirical-20sku simulate-frontier freeze whitepaper whitepaper-clean

.DEFAULT_GOAL := help

help:
	@echo '======================================================================'
	@echo ' kallisto_flash_pricing - Development & Benchmark Commands'
	@echo '======================================================================'
	@echo 'Installation:'
	@echo '  make install                - Install runtime package (editable)'
	@echo '  make install-dev            - Install package with dev/test extras'
	@echo ''
	@echo 'Validation & Testing:'
	@echo '  make test                   - Run pytest suite'
	@echo '  make lint                   - Run Ruff lint and format checks'
	@echo '  make format                 - Auto-format and fix via Ruff'
	@echo '  make typecheck              - Run strict MyPy checks'
	@echo '  make check                  - Run lint, typecheck, and pytest'
	@echo '  make audit                  - Verify hexagonal isolation, no builtin hash(), no external private imports'
	@echo ''
	@echo 'Data & Benchmarks:'
	@echo '  make ingest                 - Apply DuckDB migrations 001+002+003 and verify ledger'
	@echo '  make fetch-data             - Download & SHA-256 verify JD.com MSOM 2020 + FreshRetailNet-50K'
	@echo '  make ingest-empirical       - Run Bronze -> Silver -> Gold calibration ETL into DuckDB'
	@echo '  make simulate               - Run synthetic paired 6x24h CRN tournament'
	@echo '  make simulate-empirical     - Run 31x24h empirical 5-SKU tournament'
	@echo '  make simulate-empirical-20sku - Run 10x24h empirical 20-SKU tournament'
	@echo '  make simulate-frontier      - Run Guardrail Efficient Frontier sweep'
	@echo ''
	@echo 'Documentation & Packaging:'
	@echo '  make whitepaper             - Compile all 3 APA 7th LaTeX monographs'
	@echo '  make whitepaper-clean       - Remove LaTeX intermediates (.tex/.bib/.pdf kept)'
	@echo '  make freeze                 - Regenerate PEP-508 runtime requirements.txt via AST scan'
	@echo '======================================================================'

install:
	$(PIP) install --upgrade pip
	$(PIP) install -e .

install-dev:
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"

test:
	PYTHONPATH=src $(PYTHON) -m pytest $(TEST_DIR) -v -W ignore

lint:
	$(PYTHON) -m ruff check src/ tests/ $(SCRIPTS_DIR)
	$(PYTHON) -m ruff format --check src/ tests/ $(SCRIPTS_DIR)

format:
	$(PYTHON) -m ruff format src/ tests/ $(SCRIPTS_DIR)
	$(PYTHON) -m ruff check --fix src/ tests/ $(SCRIPTS_DIR)

typecheck:
	PYTHONPATH=src $(PYTHON) -m mypy src/ tests/ $(SCRIPTS_DIR)

check: lint typecheck test

audit:
	@PYTHONPATH=src $(PYTHON) -c 'import ast, sys; from pathlib import Path; \
banned = {"duckdb", "starlette", "fastapi", "httpx", "requests", "urllib", "kallisto_flash_pricing.infrastructure"}; \
hex_errs = []; hash_errs = []; priv_errs = []; \
[hex_errs.append(f"{p}:{n.lineno}: {m}") for root in (Path("$(CORE_DIR)"), Path("$(APP_DIR)")) for p in sorted(root.rglob("*.py")) if "_kernels" not in p.parts for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))) for m in ([a.name for a in n.names] if isinstance(n, ast.Import) else ([n.module] if isinstance(n, ast.ImportFrom) and n.module else [])) if any(m == b or m.startswith(b + ".") for b in banned)]; \
[hash_errs.append(f"{p}:{n.lineno}") for p in sorted(Path("src").rglob("*.py")) for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hash"]; \
[priv_errs.append(f"{p}:{n.lineno}: {m}") for root in (Path("src"), Path("tests"), Path("scripts")) for p in sorted(root.rglob("*.py")) for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))) for m in ([a.name for a in n.names] if isinstance(n, ast.Import) else ([n.module] if isinstance(n, ast.ImportFrom) and n.module else [])) if m == "enterprise_engine" or m.startswith("enterprise_engine.")]; \
print(f"Hexagonal isolation violations: {len(hex_errs)}"); \
print(f"Built-in hash() calls in src/: {len(hash_errs)}"); \
print(f"External private imports: {len(priv_errs)}"); \
errs = hex_errs + hash_errs + priv_errs; \
(print("\n".join(errs), file=sys.stderr), sys.exit(1)) if errs else print("AUDIT PASSED.")'

ingest:
	@echo 'Applying DuckDB flash pricing migrations...'
	@PYTHONPATH=src $(PYTHON) scripts/ingest_flash_pricing_spine.py

fetch-data:
	@echo 'Fetching & SHA-256 verifying empirical open-benchmark datasets...'
	@$(PYTHON) scripts/fetch_empirical_datasets.py

ingest-empirical:
	@echo 'Running Bronze -> Silver -> Gold calibration ETL...'
	@PYTHONPATH=src $(PYTHON) scripts/ingest_empirical_benchmarks.py

simulate:
	@echo 'Running synthetic paired CRN tournament (6x24h, seed 2026, 5 SKUs)...'
	@PYTHONPATH=src $(PYTHON) -m kallisto_flash_pricing.application.simulator --campaigns 6 --seed 2026 --skus 5 --output-json data/fixtures/synthetic_crn_tournament_v1.json

simulate-empirical:
	@echo 'Running 31x24h empirical 5-SKU tournament (10 train paths)...'
	@PYTHONPATH=src $(PYTHON) -m kallisto_flash_pricing.application.simulator --campaigns 31 --train-campaigns 10 --seed 2026 --skus 5 --calibration-json data/fixtures/empirical_calibration_profile_v1.json --dataset-label EMPIRICAL_OPEN_BENCHMARK_JD_MSOM_2020_FRN50K --output-json data/fixtures/empirical_crn_tournament_v1.json

simulate-empirical-20sku:
	@echo 'Running 10x24h 20-SKU empirical tournament (4 train paths)...'
	@PYTHONPATH=src $(PYTHON) -m kallisto_flash_pricing.application.simulator --campaigns 10 --train-campaigns 4 --seed 2026 --skus 20 --calibration-json data/fixtures/empirical_calibration_profile_v1.json --dataset-label EMPIRICAL_OPEN_BENCHMARK_JD_MSOM_2020_FRN50K --output-json data/fixtures/empirical_crn_tournament_20sku_v1.json

simulate-frontier:
	@echo 'Running Guardrail Efficient Frontier sweep (5-SKU empirical)...'
	@PYTHONPATH=src $(PYTHON) -m kallisto_flash_pricing.application.simulator --campaigns 10 --train-campaigns 10 --seed 2026 --skus 5 --calibration-json data/fixtures/empirical_calibration_profile_v1.json --dataset-label EMPIRICAL_OPEN_BENCHMARK_JD_MSOM_2020_FRN50K --frontier-json data/fixtures/empirical_guardrail_frontier_v1.json

freeze:
	@$(PYTHON) -c 'import ast, sys; from pathlib import Path; \
stdlib = set(sys.stdlib_module_names); \
dev = {"pytest", "hypothesis", "anyio", "ruff", "mypy", "pypdf", "httpx", "uvicorn", "kallisto_flash_pricing"}; \
mods = set(); \
[mods.add(a.name.split(".")[0]) if isinstance(n, ast.Import) else mods.add(n.module.split(".")[0]) for p in Path("src").rglob("*.py") for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))) for a in (n.names if isinstance(n, ast.Import) else ([n] if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module else []))]; \
pkgs = sorted(m for m in mods if m not in stdlib and m.lower() not in dev); \
Path("requirements.txt").write_text("\n".join(pkgs) + "\n", encoding="utf-8"); \
print("\n".join(pkgs))'
	@echo 'PEP-508 runtime dependencies written to requirements.txt.'

whitepaper:
	@set -e; for d in $(WHITEPAPER_DIRS); do \
		echo "=== Compiling $$d ==="; \
		(cd "$$d" && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && biber main >/dev/null && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null); \
		ls -lh "$$d/main.pdf"; \
	done

whitepaper-clean:
	@for d in $(WHITEPAPER_DIRS); do \
		rm -f "$$d"/*.aux "$$d"/*.bbl "$$d"/*.bcf "$$d"/*.blg "$$d"/*.log "$$d"/*.out "$$d"/*.run.xml "$$d"/*.toc "$$d"/*.fdb_latexmk "$$d"/*.fls "$$d"/*.synctex.gz; \
	done
	@echo 'LaTeX intermediates cleaned (.tex, .bib, .pdf preserved).'
