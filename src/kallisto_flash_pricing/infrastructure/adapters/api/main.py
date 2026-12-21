"""Starlette + Pydantic v2 HTTP Driving Adapter for Project Kallisto (zero extra deps).

Implements 8 operational, counterfactual, tournament, SRE, and ledger verification routes
using strict closed-schema validation (ConfigDict(extra="forbid")), _json_safe serialization,
and unified Domain-to-HTTP error mapping (200 / 409 / 422 / 503).
"""

from __future__ import annotations

import json
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from kallisto_flash_pricing._kernels.infrastructure.hexagonal_architecture import DrivingAdapter
from kallisto_flash_pricing.application.flash_campaign_orchestrator import (
    KallistoGrandTournamentHarness,
)
from kallisto_flash_pricing.core.domain.action_shield import ActionShieldViolationError
from kallisto_flash_pricing.core.domain.allotment_domain import ZoneAllotmentState
from kallisto_flash_pricing.core.domain.order import ParseError
from kallisto_flash_pricing.core.domain.pricing_domain import MarkdownMonotonicityViolationError
from kallisto_flash_pricing.core.domain.topology import FlashAllotmentTopology
from kallisto_flash_pricing.core.ports.analytics_repository import IdempotencyConflictError
from kallisto_flash_pricing.core.services.checkout_saga_service import (
    KallistoCheckoutSagaService,
    KallistoShardStore,
)
from kallisto_flash_pricing.core.services.epistemic_belief_service import (
    KallistoEpistemicBeliefService,
)
from kallisto_flash_pricing.core.services.flash_pricing_service import FlashPricingService
from kallisto_flash_pricing.core.services.gaap_accounting_service import (
    KallistoGAAPAccountingService,
)
from kallisto_flash_pricing.core.services.sre_chaos_service import (
    KallistoSREBurnRateGate,
    KallistoTelemetryEvent,
)
from kallisto_flash_pricing.infrastructure.adapters.api.config import KallistoRuntimeConfig
from kallisto_flash_pricing.infrastructure.adapters.order_parser import FlashSaleOrderParser
from kallisto_flash_pricing.infrastructure.adapters.service_fakes import (
    FakeCarrierManifestAdapter,
    FakePaymentGatewayAdapter,
    FakeWarehousePickSlotAdapter,
)


def _json_safe(value: Any) -> Any:
    """Recursively replace non-finite floats so JSON responses never emit NaN/Infinity."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


class StrictKallistoCheckoutRequest(BaseModel):
    """Closed-schema checkout request payload."""

    model_config = ConfigDict(extra="forbid")

    order: dict[str, Any]
    unit_cogs: float
    idempotency_key: str | None = None
    fencing_token: int = 1

    @field_validator("unit_cogs")
    @classmethod
    def _finite_positive(cls, v: float) -> float:
        if isinstance(v, bool) or not math.isfinite(v) or v <= 0.0:
            raise ValueError("unit_cogs must be finite and > 0")
        return v


class StrictKallistoMacroRequest(BaseModel):
    """Closed-schema hourly markdown commitment request."""

    model_config = ConfigDict(extra="forbid")

    macro_hour: int
    sku_id: str
    previous_markdown: float
    proposed_markdown: float
    base_price: float


class StrictTournamentRequest(BaseModel):
    """Closed-schema CRN tournament request."""

    model_config = ConfigDict(extra="forbid")

    campaigns: int = 2
    seed: int = 2026
    sku_subset: int = 3
    dataset_label: str = "SYNTHETIC_CALIBRATION_CATALOG_V1"


class StrictCounterfactualRequest(BaseModel):
    """Closed-schema EVE + Manski + Switchback counterfactual query."""

    model_config = ConfigDict(extra="forbid")

    reference_price: float
    positive_monetary_drivers: float
    negative_monetary_drivers: float
    promo_price: float
    regular_price: float
    unit_variable_cost: float
    observed_censored_mean: float
    uncensored_prob: float
    demand_min: float
    demand_max: float
    switchback_horizon_hours: int = 24
    switchback_carryover_m: int = 2


class KallistoHTTPDrivingAdapter(DrivingAdapter):
    """Hexagonal DrivingAdapter exposing 8 Starlette HTTP endpoints."""

    def __init__(
        self,
        *,
        config: KallistoRuntimeConfig | None = None,
        pricing_service: FlashPricingService | None = None,
        sre_gate: KallistoSREBurnRateGate | None = None,
    ) -> None:
        self.config = config or KallistoRuntimeConfig()
        self.sre_gate = sre_gate or KallistoSREBurnRateGate(
            max_p99_latency_us=self.config.max_p99_latency_us
        )
        self.epistemic = KallistoEpistemicBeliefService()
        self.telemetry_events: list[KallistoTelemetryEvent] = []
        if pricing_service is not None:
            self.pricing_service = pricing_service
        else:
            init_states = {
                (z, f"SKU_{i:02d}"): ZoneAllotmentState(z, f"SKU_{i:02d}", 0, 50, 0)
                for z in range(6)
                for i in range(1, 21)
            }
            shard_store = KallistoShardStore(init_states)
            gaap = KallistoGAAPAccountingService()
            saga = KallistoCheckoutSagaService(
                shard_store=shard_store,
                payment_gateway=FakePaymentGatewayAdapter(),
                warehouse_gateway=FakeWarehousePickSlotAdapter(),
                carrier_gateway=FakeCarrierManifestAdapter(),
                gaap_service=gaap,
            )
            self.pricing_service = FlashPricingService(
                topology=FlashAllotmentTopology.create_canonical_topology(),
                order_parser=FlashSaleOrderParser(),
                gaap_service=gaap,
                saga_service=saga,
            )

    def _sre_status(self) -> dict[str, Any]:
        st = self.sre_gate.evaluate(
            long_window_events=self.telemetry_events,
            short_window_events=self.telemetry_events[-20:],
        )
        return {
            "sli_ratio": st.sli_ratio,
            "error_budget_remaining": st.error_budget_remaining,
            "page_alert_triggered": st.page_alert_triggered,
            "ticket_alert_triggered": st.ticket_alert_triggered,
            "hardened_6h_triggered": st.hardened_6h_triggered,
            "p99_latency_us": st.p99_latency_us,
            "circuit_open": st.circuit_open,
            "active_fallback_policy": st.active_fallback_policy,
        }

    async def health_live(self, _request: Request) -> JSONResponse:
        return JSONResponse({"status": "alive", "service": "kallisto_flash_pricing"})

    async def health_ready(self, _request: Request) -> JSONResponse:
        sre = self._sre_status()
        code = 503 if sre["circuit_open"] else 200
        return JSONResponse(
            {"status": "degraded" if sre["circuit_open"] else "ready", "sre": _json_safe(sre)},
            status_code=code,
        )

    async def health_sre(self, _request: Request) -> JSONResponse:
        return JSONResponse(_json_safe(self._sre_status()))

    async def checkout_order(self, request: Request) -> JSONResponse:
        sre = self._sre_status()
        if sre["circuit_open"]:
            return JSONResponse(
                {"error": "SRE_CIRCUIT_OPEN", "fallback": "StaticMarkdownPFA"},
                status_code=503,
            )
        try:
            raw = await request.json()
            req = StrictKallistoCheckoutRequest.model_validate(raw)
            outcome = self.pricing_service.process_customer_order(
                req.order,
                unit_cogs=req.unit_cogs,
                idempotency_key=req.idempotency_key,
                fencing_token=req.fencing_token,
            )
        except IdempotencyConflictError as exc:
            return JSONResponse(
                {"error": "IDEMPOTENCY_CONFLICT", "detail": str(exc)}, status_code=409
            )
        except (
            ValidationError,
            ParseError,
            ActionShieldViolationError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            return JSONResponse(
                {"error": "PERIMETER_REJECTED", "detail": str(exc)}, status_code=422
            )

        return JSONResponse(
            _json_safe(
                {
                    "order_id": outcome.order_id,
                    "status": outcome.status,
                    "fulfilled_zone": outcome.fulfilled_zone,
                    "recognized_revenue_cny": outcome.recognized_revenue_cny,
                    "net_contribution_cny": outcome.net_contribution_cny,
                    "saga_steps_executed": list(outcome.saga_steps_executed),
                    "compensated_steps": list(outcome.compensated_steps),
                    "cas_retries": outcome.cas_retries,
                    "fencing_token": outcome.fencing_token,
                    "latency_us": outcome.latency_us,
                    "ledger_sequence": outcome.ledger_sequence,
                    "error_message": outcome.error_message,
                }
            )
        )

    async def commit_macro(self, request: Request) -> JSONResponse:
        try:
            raw = await request.json()
            req = StrictKallistoMacroRequest.model_validate(raw)
            commitment = self.pricing_service.commit_hourly_markdown(
                macro_hour=req.macro_hour,
                sku_id=req.sku_id,
                previous_markdown=req.previous_markdown,
                proposed_markdown=req.proposed_markdown,
                base_price=req.base_price,
            )
        except (
            ValidationError,
            ParseError,
            MarkdownMonotonicityViolationError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            return JSONResponse({"error": "MACRO_REJECTED", "detail": str(exc)}, status_code=422)

        return JSONResponse(
            _json_safe(
                {
                    "macro_hour": commitment.macro_hour,
                    "sku_id": commitment.sku_id,
                    "previous_markdown": commitment.previous_markdown,
                    "committed_markdown": commitment.committed_markdown,
                    "effective_price": commitment.effective_price,
                    "base_price": commitment.base_price,
                }
            )
        )

    async def run_tournament(self, request: Request) -> JSONResponse:
        try:
            raw = await request.json()
            req = StrictTournamentRequest.model_validate(raw)
            harness = KallistoGrandTournamentHarness()
            summary = harness.run_tournament(
                campaigns=max(1, min(20, req.campaigns)),
                seed=req.seed,
                sku_subset=max(1, min(20, req.sku_subset)),
                dataset_label=req.dataset_label,
            )
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            return JSONResponse(
                {"error": "TOURNAMENT_REJECTED", "detail": str(exc)}, status_code=422
            )
        return JSONResponse(_json_safe(summary.to_dict()))

    async def evaluate_counterfactual(self, request: Request) -> JSONResponse:
        try:
            raw = await request.json()
            req = StrictCounterfactualRequest.model_validate(raw)
            eve, be_delta, churn_ratio, is_risky = self.epistemic.evaluate_eve_and_promo_churn(
                reference_price=req.reference_price,
                positive_monetary_drivers=req.positive_monetary_drivers,
                negative_monetary_drivers=req.negative_monetary_drivers,
                promo_price=req.promo_price,
                regular_price=req.regular_price,
                unit_variable_cost=req.unit_variable_cost,
            )
            bounds = self.epistemic.compute_censored_demand_partial_bounds(
                observed_mean=req.observed_censored_mean,
                uncensored_prob=req.uncensored_prob,
                y_min=req.demand_min,
                y_max=req.demand_max,
            )
            sw = self.epistemic.design_and_infer_flash_switchback(
                horizon_t=req.switchback_horizon_hours,
                carryover_m=req.switchback_carryover_m,
            )
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            return JSONResponse(
                {"error": "COUNTERFACTUAL_REJECTED", "detail": str(exc)}, status_code=422
            )

        return JSONResponse(
            _json_safe(
                {
                    "eve_price": eve.total_economic_value,
                    "breakeven_sales_change": be_delta,
                    "renewal_churn_ratio": churn_ratio,
                    "renewal_churn_risky": is_risky,
                    "manski_lower": bounds.worst_case_lower,
                    "manski_upper": bounds.worst_case_upper,
                    "switchback_design_risk": sw.design.worst_case_risk_normalized,
                    "switchback_randomization_points": list(sw.design.randomization_points),
                }
            )
        )

    async def verify_ledger(self, _request: Request) -> JSONResponse:
        if self.pricing_service.saga_service is None:
            return JSONResponse({"valid": True, "bad_sequence": None})
        valid, bad_seq = self.pricing_service.saga_service.verify_ledger_integrity()
        return JSONResponse(
            {"valid": valid, "bad_sequence": bad_seq},
            status_code=200 if valid else 500,
        )


def create_kallisto_api_app(
    *,
    config: KallistoRuntimeConfig | None = None,
    pricing_service: FlashPricingService | None = None,
    sre_gate: KallistoSREBurnRateGate | None = None,
) -> Starlette:
    """Factory creating the 8-route Starlette ASGI application for Project Kallisto."""
    adapter = KallistoHTTPDrivingAdapter(
        config=config,
        pricing_service=pricing_service,
        sre_gate=sre_gate,
    )
    routes = [
        Route("/health/live", adapter.health_live, methods=["GET"]),
        Route("/health/ready", adapter.health_ready, methods=["GET"]),
        Route("/v1/health/sre", adapter.health_sre, methods=["GET"]),
        Route("/v1/orders/checkout", adapter.checkout_order, methods=["POST"]),
        Route("/v1/macro/commit", adapter.commit_macro, methods=["POST"]),
        Route("/v1/tournament/run", adapter.run_tournament, methods=["POST"]),
        Route("/v1/counterfactual/evaluate", adapter.evaluate_counterfactual, methods=["POST"]),
        Route("/v1/ledger/verify", adapter.verify_ledger, methods=["GET"]),
    ]
    return Starlette(routes=routes)
