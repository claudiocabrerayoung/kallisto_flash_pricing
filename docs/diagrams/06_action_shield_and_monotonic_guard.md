# 06 — Action Shield, Monotonic Ladder & Dual Clipping

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#EFF6FF', 'primaryBorderColor': '#1D4ED8', 'lineColor': '#475569', 'fontFamily': 'Inter, Arial, sans-serif'}, 'flowchart': {'htmlLabels': false}}}%%
flowchart TD
    classDef core fill:#EFF6FF,stroke:#1D4ED8,stroke-width:2px,color:#0F172A
    classDef adapter fill:#ECFDF5,stroke:#047857,stroke-width:2px,color:#0F172A
    classDef event fill:#FFFBEB,stroke:#B45309,stroke-width:2px,color:#0F172A
    classDef guard fill:#FEF2F2,stroke:#B91C1C,stroke-width:2px,color:#0F172A

    Prop["Proposed Macro Action (d_t, Rebalance Requests)"]:::core
    Tier["Discrete MarkdownTier Membership in {0.0, 0.1, 0.2, 0.3, 0.4}"]:::guard
    Mono["MarkdownLadderCommitment: d_t >= d_{t-1} and step <= 0.20"]:::guard
    DualClip["FlashActionShield.clip_shadow_dual: Dual in [0, 250 CNY]"]:::guard
    Margin["margin_safe_markdown_tiers + verify_macro_commitment (Margin >= 0)"]:::guard
    Ham["compute_hamilton_water_filling: Exact KKT + Integer Mass Conservation"]:::core
    Checkout["verify_checkout_order: Local Zone z or Pool 0 Fallback Routing"]:::guard
    Audit["DualClippingAuditRecord Log and ActionShieldViolationError"]:::event
    Commit["Post-Decision State S^x_t Committed to OCC Shards"]:::adapter

    Prop --> Tier
    Tier --> Mono
    Mono --> Margin
    Prop --> DualClip
    DualClip --> Audit
    Margin --> Ham
    Ham --> Commit
    Commit --> Checkout
    Margin -->|"Reject if breached"| Audit
    Mono -->|"Reject if price increase"| Audit
    Checkout -->|"Censored if stockout"| Audit
```

### Why this matters
Even strong optimization policies will occasionally pick a deeply discounted tier that turns unit margin negative on a low-price SKU, or emit an extreme shadow price on a constrained stock bucket. Putting a deterministic, policy-agnostic shield between policy proposals and state updates guarantees that all four policies share identical commercial, legal, and mass-conservation guardrails — while logging every clipped dual transparently rather than silently hiding negative margins.

### Legend & key terms
- **Monotonic ladder**: Markdown depth `d_t` can only stay flat or deepen (`d_t >= d_{t-1}`), capped at `0.20` per hour so flash prices never bounce back upward mid-campaign.
- **`margin_safe_markdown_tiers`**: Filters out discount tiers yielding negative unclamped local unit contribution (while preserving the current locked tier `d_{t-1}` if already active).
- **Dual clipping `[0, 250 CNY]`**: Bounds LP/CFA scarcity shadow prices so extreme solver spikes never distort replenishment priority.
- **KKT Hamilton water-filling**: Projects continuous weighted allocations onto exact integer units summing to `min(pool_stock, sum(requested))` using `KKT` (Karush-Kuhn-Tucker) optimality conditions.
- **`OCC`**: Optimistic Concurrency Control on sharded inventory buckets (updates proceed only when the shard version matches).

### Where to read the code
- Action shield: [`src/kallisto_flash_pricing/core/domain/action_shield.py`](../../src/kallisto_flash_pricing/core/domain/action_shield.py)
- Pricing ladder: [`src/kallisto_flash_pricing/core/domain/pricing_domain.py`](../../src/kallisto_flash_pricing/core/domain/pricing_domain.py)
- Water-filling: [`src/kallisto_flash_pricing/core/domain/allotment_domain.py`](../../src/kallisto_flash_pricing/core/domain/allotment_domain.py)
