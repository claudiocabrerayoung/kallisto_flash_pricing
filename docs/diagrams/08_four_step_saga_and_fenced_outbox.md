# 08 — 4-Step Checkout Saga, Fenced Outbox & Hash Ledger

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'sequence': {'htmlLabels': false}}}%%
sequenceDiagram
    autonumber
    participant Client as "Shopper / HTTP Adapter"
    participant Saga as "KallistoCheckoutSagaService"
    participant Idem as "SHA-256 Idempotency Gate"
    participant OCC as "KallistoShardStore (CAS)"
    participant Pay as "PaymentGatewayPort"
    participant WMS as "WarehousePickSlotPort"
    participant Car as "CarrierManifestPort"
    participant Outbox as "FencedTransactionalOutbox"
    participant Ledger as "HaberStornettaHashChain"

    Client->>Saga: POST /v1/orders/checkout (order, key, fencing_token)
    Saga->>Idem: Check SHA-256 digest BEFORE shard hydration
    alt Digest mismatch
        Idem-->>Client: 409 IDEMPOTENCY_CONFLICT
    else Matching digest replay
        Idem-->>Client: 200 REPLAYED (cached outcome)
    end
    Saga->>OCC: T1 try_reserve_cas(target_zone, sku, qty)
    alt Soft-hold exhausted
        OCC-->>Client: 200 REJECTED_CENSORED (0 dangling holds)
    end
    Saga->>Pay: T2 authorize_hold(order_id, amount_cents, key)
    alt Payment auth fails
        Saga->>OCC: C1 rollback_soft_hold_cas(target_zone, sku, qty)
        Saga-->>Client: 200 COMPENSATED [C1]
    end
    Saga->>WMS: T3 reserve_pick_slot(order_id, target_zone, sku, qty, key)
    alt WMS pick slot fails
        Saga->>Pay: C2 void_or_refund(order_id, auth_token, key)
        Saga->>OCC: C1 rollback_soft_hold_cas(target_zone, sku, qty)
        Saga-->>Client: 200 COMPENSATED [C2, C1]
    end
    Saga->>Car: T4 book_manifest(order_id, zone, postal, sku, qty, key)
    alt Carrier manifest fails
        Saga->>WMS: C3 release_pick_slot(slot_id, target_zone, key)
        Saga->>Pay: C2 void_or_refund(order_id, auth_token, key)
        Saga->>OCC: C1 rollback_soft_hold_cas(target_zone, sku, qty)
        Saga-->>Client: 200 COMPENSATED [C3, C2, C1]
    end
    Saga->>OCC: commit_dispatch_cas (ASC 606 transfer of control)
    Saga->>Outbox: enqueue + publish with monotonic fencing_token
    Saga->>Ledger: append tip-bound SHA-256 entry
    Saga-->>Client: 200 COMMITTED (ledger_sequence, latency_us)
```

### Why this matters
Under real flash-sale bursts, a payment or carrier call will eventually time out halfway through checkout. Without checksum-first idempotency and exact reverse-order compensation, retries either double-charge shoppers or permanently strand soft-held stock inside dead carts. Running `C3 -> C2 -> C1` in strict reverse order ensures every partial failure unwinds back to zero leaked units while the fenced outbox and SHA-256 chain keep downstream events ordered and tamper-evident.

### Legend & key terms
- **Checksum-first idempotency**: Same key + same payload SHA-256 replays the cached result (`200`); same key + altered payload fails loudly (`409`).
- **Forward steps (`T1..T4`)**: Soft-hold stock (`T1`), authorize payment (`T2`), reserve warehouse pick slot (`T3`), book carrier manifest (`T4`).
- **Reverse compensation (`C3 -> C2 -> C1`)**: Releases WMS pick slot (`C3`), payment authorization (`C2`), and soft-hold stock (`C1`) in exact LIFO (Last-In, First-Out) order whenever a later step fails (`T4` carrier failed and was never booked).
- **Monotonic `fencing_token`**: Blocks stale or zombie workers from writing out-of-order outbox events.
- **Tip-bound SHA-256 ledger**: Each entry hashes the prior tip hash, so mutating any historical row breaks verification.
- **Additional terms**: `HTTP` (Hypertext Transfer Protocol), `OCC` (Optimistic Concurrency Control), `CAS` (Compare-And-Swap), `WMS` (Warehouse Management System), and `ASC 606` (GAAP revenue recognition upon transfer of control).

### Where to read the code
- Checkout saga: [`src/kallisto_flash_pricing/core/services/checkout_saga_service.py`](../../src/kallisto_flash_pricing/core/services/checkout_saga_service.py)
- Chaos & rollback tests: [`tests/test_saga_occ_sre_and_chap.py`](../../tests/test_saga_occ_sre_and_chap.py)
- DuckDB ledger: [`src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py`](../../src/kallisto_flash_pricing/infrastructure/adapters/duckdb_adapter.py)
