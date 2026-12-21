# 03 — Input Perimeter Defense (Parse, Don't Validate)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TD
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef adapter fill:#ECFDF5,stroke:#047857,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A
    classDef actor fill:#F1F5F9,stroke:#334155,stroke-width:2px,color:#0F172A
    classDef guard fill:#FEF2F2,stroke:#B91C1C,stroke-width:2px,color:#0F172A

    RAW["Untrusted External JSON Payload"]:::actor
    G1["Gate 1: Pydantic extra=forbid Closed Schema"]:::guard
    G2["Gate 2: ASCII ID Sanitizer (SQLi, Null, CRLF, Formula)"]:::guard
    G3["Gate 3: Reject bool-as-int, float-as-int, NaN, Inf"]:::guard
    G4["Gate 4: ASCII 5-Digit Postal, China Geo-Box, Qty 1..10"]:::guard
    G5["Gate 5: MarkdownTier Set and Effective Price Integrity"]:::guard
    ERR["Fail-Closed HTTP 422 ParseError"]:::guard
    VAL["Immutable FlashSaleOrder or CompetitorPriceScrape"]:::core

    RAW --> G1
    G1 -->|"Pass"| G2
    G1 -->|"Fail"| ERR
    G2 -->|"Pass"| G3
    G2 -->|"Fail"| ERR
    G3 -->|"Pass"| G4
    G3 -->|"Fail"| ERR
    G4 -->|"Pass"| G5
    G4 -->|"Fail"| ERR
    G5 -->|"Pass"| VAL
    G5 -->|"Fail"| ERR
```

### Why this matters
Just like noisy catalog attributes corrupt downstream embeddings, malformed checkout payloads silently corrupt revenue models and inventory counts. Python makes it easy for subtle edge cases like `True` passing as `1`, `NaN` slipping past comparisons, or extra unexpected keys drifting through dicts. Parsing strictly at the outer edge guarantees that once a `FlashSaleOrder` or `CompetitorPriceScrape` exists in memory, domain code never has to re-check types or sanitize strings again.

### Legend & key terms
- **Closed schema (`extra="forbid"`)**: Unknown JSON keys are rejected immediately rather than silently ignored.
- **ASCII ID sanitizer**: Blocks null bytes, `CRLF` (Carriage Return / Line Feed), ANSI escapes, `SQLi` (SQL injection) tokens (`;`, `'`, `"`, `--`, `/*`), and spreadsheet formula prefixes (`=`, `+`, `@`).
- **`bool-as-int` / `NaN` / `Inf`**: Explicit checks reject Python booleans in numeric slots and non-finite floats before arithmetic happens.
- **Effective price integrity**: Ensures `effective_unit_price` equals `round(listed_base_price * (1 - applied_markdown), 2)` for an allowed tier in `{0.0, 0.1, 0.2, 0.3, 0.4}`.
- **Fail-closed `HTTP 422`**: Any gate failure raises `ParseError` and maps deterministically to HTTP `422`.

### Where to read the code
- Domain entities: [`src/kallisto_flash_pricing/core/domain/order.py`](../../src/kallisto_flash_pricing/core/domain/order.py)
- Concrete parser: [`src/kallisto_flash_pricing/infrastructure/adapters/order_parser.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/order_parser.py)
- Regression tests: [`tests/test_perimeter_and_action_shield.py`](../../tests/test_perimeter_and_action_shield.py)
