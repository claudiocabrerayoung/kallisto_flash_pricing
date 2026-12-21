"""Verification suite for Sharded OCC, 4-Step Saga, SRE, ChAP, ReleaseGate & Starlette API."""

from __future__ import annotations

import json
from typing import Any

import anyio
import pytest
from pydantic import ValidationError

from kallisto_flash_pricing.core.domain.allotment_domain import ZoneAllotmentState
from kallisto_flash_pricing.core.domain.order import FlashSaleOrder
from kallisto_flash_pricing.core.ports.analytics_repository import IdempotencyConflictError
from kallisto_flash_pricing.core.services.checkout_saga_service import (
    KallistoCheckoutSagaService,
    KallistoShardStore,
)
from kallisto_flash_pricing.core.services.gaap_accounting_service import (
    KallistoGAAPAccountingService,
)
from kallisto_flash_pricing.core.services.sre_chaos_service import (
    KallistoChAPChaosRunner,
    KallistoModelReleaseGate,
    KallistoModelReleaseSpec,
    KallistoSREBurnRateGate,
    KallistoTelemetryEvent,
)
from kallisto_flash_pricing.infrastructure.adapters.api import (
    KallistoRuntimeConfig,
    create_kallisto_api_app,
)
from kallisto_flash_pricing.infrastructure.adapters.service_fakes import (
    FakeCarrierManifestAdapter,
    FakePaymentGatewayAdapter,
    FakeWarehousePickSlotAdapter,
)


def _sample_order(order_id: str = "ORD-SAGA-1", qty: int = 2) -> FlashSaleOrder:
    return FlashSaleOrder(
        order_id=order_id,
        customer_id="CUST-1",
        campaign_id="CAMP-1",
        macro_hour=10,
        micro_step=1,
        sku_id="SKU_01",
        category_id="audio",
        zone_id=1,
        quantity=qty,
        listed_base_price=100.0,
        applied_markdown=0.1,
        effective_unit_price=90.0,
        customer_lat=39.9,
        customer_lng=116.4,
        postal_prefix="10000",
        accepts_pool_fallback_hint=True,
    )


async def _asgi_request(
    app: Any, method: str, path: str, body: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    raw = json.dumps(body).encode("utf-8") if body is not None else b""
    sent = False
    status_code = 500
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            chunks.append(bytes(message.get("body", b"")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    await app(scope, receive, send)
    payload = json.loads(b"".join(chunks).decode("utf-8"))
    return status_code, payload


def test_occ_shard_zero_overselling_under_burst() -> None:
    store = KallistoShardStore(
        {
            (z, "SKU_01"): ZoneAllotmentState(z, "SKU_01", 0, 15 if z == 1 else 0, 0)
            for z in range(6)
        }
    )
    accepted = sum(1 for _ in range(100) if store.try_reserve_cas(1, "SKU_01", 1)[0])
    assert accepted == 15
    assert store.get_state(1, "SKU_01").allocated_units == 15
    assert store.get_state(1, "SKU_01").atp_units == 0


def test_saga_commit_reverse_compensation_idempotency_and_fencing() -> None:
    store = KallistoShardStore(
        {
            (z, "SKU_01"): ZoneAllotmentState(z, "SKU_01", 10, 20 if z == 1 else 0, 0)
            for z in range(6)
        }
    )
    pay = FakePaymentGatewayAdapter()
    wms = FakeWarehousePickSlotAdapter()
    car = FakeCarrierManifestAdapter()
    saga = KallistoCheckoutSagaService(
        shard_store=store,
        payment_gateway=pay,
        warehouse_gateway=wms,
        carrier_gateway=car,
        gaap_service=KallistoGAAPAccountingService(),
    )

    # 1. Happy path commit
    o1 = _sample_order("ORD-OK", qty=2)
    res1 = saga.execute_checkout(
        order=o1, unit_cogs=45.0, idempotency_key="IDEM-OK", fencing_token=10
    )
    assert res1.status == "COMMITTED"
    assert res1.recognized_revenue_cny > 0.0
    assert store.get_state(1, "SKU_01").on_hand_units == 18
    assert store.get_state(1, "SKU_01").allocated_units == 0

    # 2. Idempotent replay
    replay = saga.execute_checkout(
        order=o1, unit_cogs=45.0, idempotency_key="IDEM-OK", fencing_token=10
    )
    assert replay.status == "REPLAYED"
    assert store.get_state(1, "SKU_01").on_hand_units == 18

    # 3. Conflict on mismatched payload (409)
    with pytest.raises(IdempotencyConflictError):
        saga.execute_checkout(
            order=_sample_order("ORD-OK", qty=3),
            unit_cogs=45.0,
            idempotency_key="IDEM-OK",
            fencing_token=11,
        )

    # 4. Carrier failure -> exact reverse compensation C3 -> C2 -> C1 (0 leaked holds!)
    car.set_order_failure("ORD-FAIL-CAR")
    res_fail = saga.execute_checkout(
        order=_sample_order("ORD-FAIL-CAR", qty=4),
        unit_cogs=45.0,
        idempotency_key="IDEM-FAIL-CAR",
        fencing_token=12,
    )
    assert res_fail.status == "COMPENSATED"
    assert res_fail.compensated_steps == (
        "C3_RELEASE_PICK_SLOT",
        "C2_VOID_PAYMENT_AUTH",
        "C1_ROLLBACK_SOFT_HOLD",
    )
    assert res_fail.recognized_revenue_cny == 0.0
    assert store.get_state(1, "SKU_01").on_hand_units == 18
    assert store.get_state(1, "SKU_01").allocated_units == 0

    # 5. Stale zombie fencing token rejected & fully compensated
    res_stale = saga.execute_checkout(
        order=_sample_order("ORD-STALE", qty=1),
        unit_cogs=45.0,
        idempotency_key="IDEM-STALE",
        fencing_token=5,  # < highest seen 10
    )
    assert res_stale.status == "COMPENSATED"
    assert "C4_CANCEL_MANIFEST" in res_stale.compensated_steps
    assert store.get_state(1, "SKU_01").allocated_units == 0

    ok, bad_seq = saga.verify_ledger_integrity()
    assert ok is True
    assert bad_seq is None


def test_sre_burn_rate_gate_release_gate_and_chap_chaos() -> None:
    gate = KallistoSREBurnRateGate(slo_target=0.999, max_p99_latency_us=1500.0)
    bad_events = [
        KallistoTelemetryEvent.create(
            trace_id="t1",
            span_id="s1",
            campaign_id="c1",
            macro_hour=10,
            micro_step=i,
            order_id=f"O-{i}",
            sku_id="SKU_01",
            zone_index=1,
            geo_cluster=0,
            policy_name="ParametricMarkupCFA",
            markdown_depth=0.1,
            effective_price=90.0,
            reference_price=95.0,
            competitor_price=92.0,
            quantity=1,
            fulfilled_zone=1,
            saga_status="COMPENSATED",
            cas_retries=0,
            fencing_token=1,
            duration_us=2500.0,
            asc606_dispatched=False,
            recognized_revenue_cny=0.0,
            net_contribution_cny=0.0,
            smc_ess=150.0,
            circuit_open=True,
            error_code="ERR",
        )
        for i in range(10)
    ]
    struct_ev = bad_events[0].to_structured_event()
    assert struct_ev is not None
    status = gate.evaluate(long_window_events=bad_events, short_window_events=bad_events)
    assert status.circuit_open is True
    assert status.active_fallback_policy == "StaticMarkdownPFA"

    # Model release gate
    rel_gate = KallistoModelReleaseGate(
        expected_model_name="kallisto",
        expected_model_version="2.2.0",
        expected_policy_version="v1",
        expected_feature_schema_version="v1",
        expected_configuration_version="v1",
    )
    ok_rel, _ = rel_gate.verify(
        KallistoModelReleaseSpec(
            release_id="R1",
            model_name="kallisto",
            model_version="2.2.0",
            policy_version="v1",
            feature_schema_version="v1",
            configuration_version="v1",
            artifact_sha256="a" * 64,
            status="approved",
            approved_by="claudio",
            approved_at_utc="2026-12-14T00:00:00Z",
        )
    )
    assert ok_rel is True
    bad_sha, _ = rel_gate.verify(
        KallistoModelReleaseSpec(
            release_id="R2",
            model_name="kallisto",
            model_version="2.2.0",
            policy_version="v1",
            feature_schema_version="v1",
            configuration_version="v1",
            artifact_sha256="not-a-sha",
            status="approved",
            approved_by="claudio",
            approved_at_utc="2026-12-14T00:00:00Z",
        )
    )
    assert bad_sha is False

    # 4-Scenario ChAP Chaos Runner vs 0/4 unmitigated negative control
    report = KallistoChAPChaosRunner().run_all_scenarios(
        payment_factory=FakePaymentGatewayAdapter,
        warehouse_factory=FakeWarehousePickSlotAdapter,
        carrier_factory=FakeCarrierManifestAdapter,
    )
    assert report.resilience_ratio == 1.0
    assert report.negative_control_ratio == 0.0
    assert report.dangling_holds_detected == 0
    assert report.ledger_tamper_caught is True
    assert report.drift_detected is True


def test_starlette_api_endpoints_and_fail_closed_config() -> None:
    with pytest.raises(ValidationError, match="Protected environments"):
        KallistoRuntimeConfig(environment="production", database_path=":memory:")

    app = create_kallisto_api_app()

    async def _run() -> None:
        code, body = await _asgi_request(app, "GET", "/health/live")
        assert code == 200 and body["status"] == "alive"

        code, body = await _asgi_request(app, "GET", "/health/ready")
        assert code == 200 and body["status"] == "ready"

        order_dict = {
            "order_id": "API-ORD-1",
            "customer_id": "CUST-API",
            "campaign_id": "CAMP-API",
            "macro_hour": 5,
            "micro_step": 1,
            "sku_id": "SKU_01",
            "category_id": "audio",
            "zone_id": 2,
            "quantity": 1,
            "listed_base_price": 120.0,
            "applied_markdown": 0.1,
            "customer_lat": 31.23,
            "customer_lng": 121.47,
            "postal_prefix": "20000",
            "accepts_pool_fallback_hint": True,
        }
        code, body = await _asgi_request(
            app,
            "POST",
            "/v1/orders/checkout",
            {"order": order_dict, "unit_cogs": 54.0, "idempotency_key": "API-IDEM-1"},
        )
        assert code == 200 and body["status"] == "COMMITTED"

        # 409 conflict on reused key with modified quantity
        bad_order = dict(order_dict, quantity=5)
        code, body = await _asgi_request(
            app,
            "POST",
            "/v1/orders/checkout",
            {"order": bad_order, "unit_cogs": 54.0, "idempotency_key": "API-IDEM-1"},
        )
        assert code == 409 and body["error"] == "IDEMPOTENCY_CONFLICT"

        # 422 extra="forbid"
        code, body = await _asgi_request(
            app,
            "POST",
            "/v1/orders/checkout",
            {"order": order_dict, "unit_cogs": 54.0, "unexpected": 1},
        )
        assert code == 422

        # Counterfactual endpoint
        code, body = await _asgi_request(
            app,
            "POST",
            "/v1/counterfactual/evaluate",
            {
                "reference_price": 100.0,
                "positive_monetary_drivers": 25.0,
                "negative_monetary_drivers": 5.0,
                "promo_price": 70.0,
                "regular_price": 100.0,
                "unit_variable_cost": 45.0,
                "observed_censored_mean": 80.0,
                "uncensored_prob": 0.7,
                "demand_min": 0.0,
                "demand_max": 120.0,
            },
        )
        assert code == 200 and body["eve_price"] == 120.0

        code, body = await _asgi_request(app, "GET", "/v1/ledger/verify")
        assert code == 200 and body["valid"] is True

    anyio.run(_run)
