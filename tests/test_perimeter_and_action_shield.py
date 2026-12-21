"""Adversarial regression & property-based tests for perimeter parsing and Action Shield.

Encodes permanent regression tests for order parsing, competitor scrapes, service-fake fault
injection, market-anchored reference pricing, deterministic hashing, and FlashActionShield.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from kallisto_flash_pricing.core.domain.action_shield import (
    ActionShieldViolationError,
    FlashActionShield,
)
from kallisto_flash_pricing.core.domain.allotment_domain import AllotmentRebalancePlan
from kallisto_flash_pricing.core.domain.constants import DEFAULT_TARIFF_SCHEDULE
from kallisto_flash_pricing.core.domain.operational_framing import KallistoOperationalFraming
from kallisto_flash_pricing.core.domain.order import (
    CompetitorPriceScrape,
    FlashSaleOrder,
    ParseError,
)
from kallisto_flash_pricing.core.domain.pricing_domain import (
    MarkdownLadderCommitment,
    ReferencePriceState,
)
from kallisto_flash_pricing.infrastructure.adapters.order_parser import (
    CompetitorPriceScrapeParser,
    FlashSaleOrderParser,
)
from kallisto_flash_pricing.infrastructure.adapters.service_fakes import (
    FakeCarrierManifestAdapter,
    FakePaymentGatewayAdapter,
    FakeWarehousePickSlotAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _base_order_payload() -> dict[str, Any]:
    return {
        "order_id": "ORD-001",
        "customer_id": "CUST-001",
        "campaign_id": "CAMP-01",
        "macro_hour": 5,
        "micro_step": 1,
        "sku_id": "SKU_01",
        "category_id": "audio",
        "zone_id": 1,
        "quantity": 2,
        "listed_base_price": 100.0,
        "applied_markdown": 0.1,
        "customer_lat": 39.9,
        "customer_lng": 116.4,
        "postal_prefix": "10000",
        "accepts_pool_fallback_hint": True,
    }


def test_domain_order_rejects_nan_and_non_tier_markdown() -> None:
    with pytest.raises(ParseError, match="finite"):
        FlashSaleOrder(
            order_id="ORD-1",
            customer_id="C-1",
            campaign_id="CMP-1",
            macro_hour=0,
            micro_step=1,
            sku_id="SKU_1",
            category_id="audio",
            zone_id=1,
            quantity=1,
            listed_base_price=100.0,
            applied_markdown=0.1,
            effective_unit_price=float("nan"),
            customer_lat=39.9,
            customer_lng=116.4,
            postal_prefix="10000",
            accepts_pool_fallback_hint=True,
        )
    with pytest.raises(ParseError, match="Invalid markdown depth"):
        FlashSaleOrder(
            order_id="ORD-1",
            customer_id="C-1",
            campaign_id="CMP-1",
            macro_hour=0,
            micro_step=1,
            sku_id="SKU_1",
            category_id="audio",
            zone_id=1,
            quantity=1,
            listed_base_price=100.0,
            applied_markdown=0.17,
            effective_unit_price=83.0,
            customer_lat=39.9,
            customer_lng=116.4,
            postal_prefix="10000",
            accepts_pool_fallback_hint=True,
        )


def test_competitor_scrape_rejects_bad_hour_and_blank_id() -> None:
    parser = CompetitorPriceScrapeParser()
    with pytest.raises(ParseError, match="macro_hour"):
        CompetitorPriceScrape("S-1", "SKU_1", "JD", 99, 80.0, 0.9)
    with pytest.raises(ParseError, match="competitor_id"):
        CompetitorPriceScrape("S-1", "SKU_1", "   ", 5, 80.0, 0.9)
    with pytest.raises(ParseError, match="macro_hour"):
        parser.parse(
            {
                "scrape_id": "S-1",
                "sku_id": "SKU_1",
                "competitor_id": "JD",
                "macro_hour": 99,
                "competitor_price": 80.0,
            }
        )


def test_parser_rejects_bool_float_unicode_and_formula_injection() -> None:
    parser = FlashSaleOrderParser()

    for field in ("macro_hour", "micro_step", "zone_id", "quantity"):
        p = _base_order_payload()
        p[field] = True
        with pytest.raises(ParseError, match="boolean"):
            parser.parse(p)

    p_float_int = _base_order_payload()
    p_float_int["quantity"] = 2.5
    with pytest.raises(ParseError, match="exact integer"):
        parser.parse(p_float_int)

    p_unicode_postal = _base_order_payload()
    p_unicode_postal["postal_prefix"] = "\u0661\u0660\u0660\u0660\u0660"
    with pytest.raises(ParseError, match="5 numeric digits"):
        parser.parse(p_unicode_postal)

    for id_field in ("order_id", "customer_id", "campaign_id", "category_id", "sku_id"):
        p_blank = _base_order_payload()
        p_blank[id_field] = "   "
        with pytest.raises(ParseError, match="empty"):
            parser.parse(p_blank)
        p_formula = _base_order_payload()
        p_formula[id_field] = "=CMD|' /C calc'!A0"
        with pytest.raises(ParseError, match="formula"):
            parser.parse(p_formula)


def test_service_fakes_honor_failure_rate_and_latency() -> None:
    pay = FakePaymentGatewayAdapter(failure_rate=1.0, simulated_latency_ms=2.5, seed=7)
    auth = pay.authorize_hold("ORD-1", 1000, "IDEM-1")
    assert auth.success is False
    assert pay.recorded_latencies_ms == [2.5]

    wms = FakeWarehousePickSlotAdapter(failure_rate=1.0, simulated_latency_ms=1.0, seed=7)
    assert wms.reserve_pick_slot("ORD-1", 1, "SKU_1", 1, "IDEM-1").success is False
    assert wms.recorded_latencies_ms == [1.0]

    car = FakeCarrierManifestAdapter(failure_rate=1.0, simulated_latency_ms=3.0, seed=7)
    assert car.book_manifest("ORD-1", 1, "10000", "SKU_1", 1, "IDEM-1").success is False
    assert car.recorded_latencies_ms == [3.0]


def test_market_anchored_reference_price_activates_loss_aversion_kink() -> None:
    ref = ReferencePriceState("SKU_01", 0, reference_price=100.0, base_price=100.0)
    # Rival severely undercuts to 60.0 while we hold at 100.0
    updated = ref.update_with_market_observation(
        effective_price=100.0,
        next_hour=1,
        competitor_price=60.0,
        competitor_weight=0.50,
    )
    assert updated.reference_price < 100.0
    # Perceived gain/loss at our unchanged price is now NEGATIVE (loss kink lambda=2.25 active!)
    loss = updated.compute_perceived_gain_loss(offered_price=100.0, loss_aversion_lambda=2.25)
    expected = -2.25 * (100.0 - updated.reference_price)
    assert loss < 0.0
    assert math.isclose(loss, expected, rel_tol=1e-9)


def test_zero_python_builtin_hash_in_src() -> None:
    """AST guard guaranteeing zero non-deterministic built-in hash() calls in src/."""
    src_dir = REPO_ROOT / "src" / "kallisto_flash_pricing"
    violations: list[str] = []
    for py_file in src_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "hash"
            ):
                violations.append(f"{py_file}:{node.lineno}")
    assert not violations, f"Non-deterministic hash() calls detected: {violations}"


def test_action_shield_dual_clipping_and_honest_negative_margin_rejection() -> None:
    shield = FlashActionShield()
    clip = shield.clip_shadow_dual("SKU_01", 1, raw_dual_cny=999.0, ceiling_cny=250.0)
    assert clip.clipped_dual_cny == 250.0
    assert clip.was_clipped is True

    comm = MarkdownLadderCommitment(1, "SKU_01", 0.2, 0.4, 60.0, 100.0)
    # 60*(1-0.04) - 55 - 1.5 - 8.0 = 57.6 - 64.5 = -6.90 (honest negative margin!)
    with pytest.raises(ActionShieldViolationError, match="unclamped margin"):
        shield.verify_macro_commitment(comm, unit_cogs=55.0, zone_pick_cost=1.5, zone_ship_cost=8.0)

    margin = shield.verify_macro_commitment(
        comm,
        unit_cogs=55.0,
        zone_pick_cost=1.5,
        zone_ship_cost=8.0,
        allow_negative_margin_clearance=True,
    )
    assert math.isclose(margin, -6.90, abs_tol=1e-9)

    plan = AllotmentRebalancePlan(1, "SKU_01", 10, (5, 5, 0, 0, 0), (5, 5, 0, 0, 0), 0)
    shield.verify_rebalance_plan(plan, pool_atp=10)
    bad_plan = AllotmentRebalancePlan(1, "SKU_01", 12, (6, 6, 0, 0, 0), (5, 5, 0, 0, 0), 2)
    with pytest.raises(ActionShieldViolationError, match="Hamilton conservation"):
        shield.verify_rebalance_plan(bad_plan, pool_atp=12)

    assert DEFAULT_TARIFF_SCHEDULE.zone_holding_per_hour > (
        DEFAULT_TARIFF_SCHEDULE.pool_holding_per_hour
    )


def test_decision_framing_contract_is_complete() -> None:
    contract = KallistoOperationalFraming.create_canonical_framing().to_framing_contract()
    assert contract.verify_completeness() is True
    assert len(contract.uncertainty_classifications) == 12


@given(
    quantity=st.integers(min_value=1, max_value=10),
    zone_id=st.integers(min_value=1, max_value=5),
    base_price=st.floats(min_value=20.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
    tier=st.sampled_from([0.0, 0.1, 0.2, 0.3, 0.4]),
)
def test_property_parser_accepts_all_valid_domain_ranges(
    quantity: int, zone_id: int, base_price: float, tier: float
) -> None:
    parser = FlashSaleOrderParser()
    payload = _base_order_payload()
    payload["quantity"] = quantity
    payload["zone_id"] = zone_id
    payload["listed_base_price"] = round(base_price, 2)
    payload["applied_markdown"] = tier
    order = parser.parse(payload)
    assert order.quantity == quantity
    assert order.zone_id == zone_id
    assert math.isfinite(order.effective_unit_price)
