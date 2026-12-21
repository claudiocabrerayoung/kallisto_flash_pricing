# 07 — Orthogonal Flash-Sale Statecharts

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
stateDiagram-v2
    state "Project Kallisto Orthogonal Runtime" as KallistoRuntime {
        state "Campaign Macro Lifecycle (t = 0..23)" as Campaign {
            [*] --> PreLaunch
            PreLaunch --> LaunchSpike : "t=0 commit d_0"
            LaunchSpike --> MiddayControl : "t=3"
            MiddayControl --> RivalShockMode : "p_comp < p_eff"
            RivalShockMode --> MiddayControl : "anchor stabilized"
            MiddayControl --> TerminalCountdown : "t=20"
            LaunchSpike --> SafeFallbackPFA : "SRE 14.4x burn"
            MiddayControl --> SafeFallbackPFA : "SRE 14.4x burn"
            RivalShockMode --> SafeFallbackPFA : "SRE 14.4x burn"
            TerminalCountdown --> SafeFallbackPFA : "SRE 14.4x burn"
            SafeFallbackPFA --> MiddayControl : "budget recovered"
            TerminalCountdown --> CampaignClosed : "t=24 NRV writedown"
            SafeFallbackPFA --> CampaignClosed : "t=24 NRV writedown"
            CampaignClosed --> [*]
        }
        --
        state "Inventory Shard Conservation (z = 0..5)" as Inventory {
            [*] --> AvailableATP
            AvailableATP --> SoftHoldCAS : "T1 CAS reserve"
            SoftHoldCAS --> Dispatched : "T4 carrier manifest"
            SoftHoldCAS --> AvailableATP : "C1 rollback soft-hold"
            AvailableATP --> Rebalanced : "KKT Hamilton water-fill"
            Rebalanced --> AvailableATP
            Dispatched --> AvailableATP : "stock decremented, remaining ATP active"
            AvailableATP --> [*] : "t=24 campaign closed"
        }
        --
        state "Checkout Saga and ASC 606 State" as Checkout {
            [*] --> PerimeterParse
            PerimeterParse --> Rejected422 : "ParseError or Shield"
            PerimeterParse --> IdempotencyCheck : "SHA-256 digest"
            IdempotencyCheck --> Conflict409 : "digest mismatch"
            IdempotencyCheck --> Replayed200 : "digest match"
            IdempotencyCheck --> SagaActive : "fresh key"
            SagaActive --> RecognizedASC606 : "T1-T4 committed"
            SagaActive --> Compensated : "reverse C3-C2-C1"
            RecognizedASC606 --> [*]
            Compensated --> [*]
            Rejected422 --> [*]
            Conflict409 --> [*]
            Replayed200 --> [*]
        }
    }
```

### Why this matters
A single flat state machine cannot represent a live flash sale without combinatorial state explosion. Separating the campaign clock, per-warehouse inventory shards, and individual checkout sagas into three orthogonal regions (following Harel's statechart formalism) makes it clear how an SRE burn-rate trip can safely fall back to `StaticMarkdownPFA` without ever interrupting in-flight stock reservations or leaving checkout compensations half-finished.

### Legend & key terms
- **Dashed divider (`--`)**: Concurrent orthogonal regions evolving simultaneously.
- **`SafeFallbackPFA`**: Automatic degraded-mode fallback triggered at `14.4x` multi-window error-budget burn rate; returns to normal control once budget recovers.
- **`AvailableATP` / `SoftHoldCAS`**: Available-to-promise units (`on_hand - allocated`) modified strictly via optimistic `CompareAndSet`.
- **`Dispatched --> AvailableATP`**: Once a manifest succeeds, dispatched units leave inventory permanently and remaining ATP returns to serve the next shopper until `t = 24`.
- **HTTP outcomes**: `422` invalid payload, `409` idempotency-key digest mismatch, `200` replayed/committed/compensated.
- **Additional terms**: `CAS` (Compare-And-Swap atomic shard update), `KKT` (Karush-Kuhn-Tucker water-filling), `ASC 606` (GAAP revenue recognition upon transfer of control), `NRV` (Net Realizable Value write-down), `SHA-256` (Secure Hash Algorithm 256-bit), `T1-T4` (forward four-step checkout transactions), and `C3-C2-C1` (reverse LIFO compensation).

### Where to read the code
- Checkout saga & shards: [`src/kallisto_flash_pricing/core/services/checkout_saga_service.py`](../../src/kallisto_flash_pricing/core/services/checkout_saga_service.py)
- SRE burn-rate gate: [`src/kallisto_flash_pricing/core/services/sre_chaos_service.py`](../../src/kallisto_flash_pricing/core/services/sre_chaos_service.py)
- Allotment state: [`src/kallisto_flash_pricing/core/domain/allotment_domain.py`](../../src/kallisto_flash_pricing/core/domain/allotment_domain.py)
