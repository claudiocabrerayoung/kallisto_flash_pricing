"""Service fakes and deterministic chaos fault injection adapters for distributed services.

Implements test doubles and chaos injection for:
1. FakePaymentGatewayAdapter (PaymentGatewayPort)
2. FakeWarehousePickSlotAdapter (WarehousePickSlotPort)
3. FakeCarrierManifestAdapter (CarrierManifestPort)
Honors seeded `failure_rate` and records `simulated_latency_ms`
deterministically using explicit random.Random(seed) (zero Python hash() non-determinism).
"""

from __future__ import annotations

import datetime
import math
import random
from typing import Any

from kallisto_flash_pricing.core.ports.gateway_ports import (
    CarrierManifestPort,
    CarrierManifestResult,
    PaymentAuthResult,
    PaymentCaptureResult,
    PaymentGatewayPort,
    PickSlotResult,
    WarehousePickSlotPort,
)


def _validate_fake_params(failure_rate: float, simulated_latency_ms: float) -> None:
    if isinstance(failure_rate, bool) or not math.isfinite(failure_rate):
        raise ValueError(f"failure_rate must be finite, got {failure_rate!r}")
    if not (0.0 <= failure_rate <= 1.0):
        raise ValueError(f"failure_rate must be in [0.0, 1.0], got {failure_rate}")
    if isinstance(simulated_latency_ms, bool) or not math.isfinite(simulated_latency_ms):
        raise ValueError(f"simulated_latency_ms must be finite, got {simulated_latency_ms!r}")
    if simulated_latency_ms < 0.0:
        raise ValueError(f"simulated_latency_ms must be >= 0.0, got {simulated_latency_ms}")


class FakePaymentGatewayAdapter(PaymentGatewayPort):
    """In-memory test double and deterministic chaos harness for payment gateway."""

    def __init__(
        self,
        failure_rate: float = 0.0,
        simulated_latency_ms: float = 0.0,
        seed: int = 42,
    ) -> None:
        _validate_fake_params(failure_rate, simulated_latency_ms)
        self.failure_rate = failure_rate
        self.simulated_latency_ms = simulated_latency_ms
        self._rng = random.Random(seed)
        self.recorded_latencies_ms: list[float] = []
        self.fail_orders: dict[str, str] = {}
        self.auth_records: dict[str, dict[str, Any]] = {}
        self.captured_records: dict[str, dict[str, Any]] = {}
        self.voided_tokens: set[str] = set()

    def set_order_failure(
        self, order_id: str, error_message: str = "504_PAYMENT_GATEWAY_TIMEOUT"
    ) -> None:
        """Inject targeted deterministic chaos failure for a specific order."""
        self.fail_orders[order_id] = error_message

    def clear_failures(self) -> None:
        """Reset all configured targeted chaos failures."""
        self.fail_orders.clear()

    def _should_fail_probabilistically(self) -> bool:
        return self.failure_rate > 0.0 and (
            self.failure_rate >= 1.0 or self._rng.random() < self.failure_rate
        )

    def authorize_hold(
        self,
        order_id: str,
        amount_cents: int,
        idempotency_token: str,
    ) -> PaymentAuthResult:
        """Place pre-authorization hold or trigger targeted/probabilistic simulated failure."""
        self.recorded_latencies_ms.append(self.simulated_latency_ms)
        if order_id in self.fail_orders:
            return PaymentAuthResult(
                success=False,
                auth_token="",
                authorized_amount_cents=0,
                idempotency_token=idempotency_token,
                error_message=self.fail_orders[order_id],
            )
        if self._should_fail_probabilistically():
            return PaymentAuthResult(
                success=False,
                auth_token="",
                authorized_amount_cents=0,
                idempotency_token=idempotency_token,
                error_message="504_PAYMENT_GATEWAY_PROBABILISTIC_FAULT",
            )

        auth_token = f"AUTH_{order_id[:8]}_{idempotency_token[:8]}"
        self.auth_records[auth_token] = {
            "order_id": order_id,
            "amount_cents": amount_cents,
            "idempotency_token": idempotency_token,
            "status": "AUTHORIZED",
        }
        return PaymentAuthResult(
            success=True,
            auth_token=auth_token,
            authorized_amount_cents=amount_cents,
            idempotency_token=idempotency_token,
        )

    def capture_payment(
        self,
        order_id: str,
        auth_token: str,
        amount_cents: int,
        idempotency_token: str,
    ) -> PaymentCaptureResult:
        """Capture pre-authorized funds and confirm ASC 606 revenue transfer."""
        self.recorded_latencies_ms.append(self.simulated_latency_ms)
        if auth_token in self.voided_tokens:
            return PaymentCaptureResult(
                success=False,
                capture_id="",
                captured_amount_cents=0,
                settled_at_iso="",
                error_message="CANNOT_CAPTURE_VOIDED_AUTH",
            )
        capture_id = f"CAP_{order_id[:8]}_{auth_token[:8]}"
        settled_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.captured_records[capture_id] = {
            "order_id": order_id,
            "amount_cents": amount_cents,
            "auth_token": auth_token,
            "settled_at": settled_iso,
        }
        return PaymentCaptureResult(
            success=True,
            capture_id=capture_id,
            captured_amount_cents=amount_cents,
            settled_at_iso=settled_iso,
        )

    def void_or_refund(
        self,
        order_id: str,
        auth_token: str,
        idempotency_token: str,
    ) -> bool:
        """Compensating action: void pre-authorization hold."""
        self.voided_tokens.add(auth_token)
        if auth_token in self.auth_records:
            self.auth_records[auth_token]["status"] = "VOIDED"
        return True


class FakeWarehousePickSlotAdapter(WarehousePickSlotPort):
    """In-memory test double for warehouse WMS picking slot reservation."""

    def __init__(
        self,
        failure_rate: float = 0.0,
        simulated_latency_ms: float = 0.0,
        seed: int = 42,
    ) -> None:
        _validate_fake_params(failure_rate, simulated_latency_ms)
        self.failure_rate = failure_rate
        self.simulated_latency_ms = simulated_latency_ms
        self._rng = random.Random(seed)
        self.recorded_latencies_ms: list[float] = []
        self.reserved_slots: dict[str, dict[str, Any]] = {}
        self.fail_orders: dict[str, str] = {}

    def set_order_failure(
        self, order_id: str, error_message: str = "WMS_PICK_SLOT_EXHAUSTED"
    ) -> None:
        """Inject targeted failure for WMS slot allocation."""
        self.fail_orders[order_id] = error_message

    def clear_failures(self) -> None:
        """Reset targeted failures."""
        self.fail_orders.clear()

    def _should_fail_probabilistically(self) -> bool:
        return self.failure_rate > 0.0 and (
            self.failure_rate >= 1.0 or self._rng.random() < self.failure_rate
        )

    def reserve_pick_slot(
        self,
        order_id: str,
        zone_index: int,
        sku_id: str,
        quantity: int,
        idempotency_token: str,
    ) -> PickSlotResult:
        """Reserve picking station slot or trigger targeted/probabilistic failure."""
        self.recorded_latencies_ms.append(self.simulated_latency_ms)
        if order_id in self.fail_orders:
            return PickSlotResult(
                success=False,
                slot_id="",
                zone_index=zone_index,
                sku_id=sku_id,
                quantity=quantity,
                error_message=self.fail_orders[order_id],
            )
        if self._should_fail_probabilistically():
            return PickSlotResult(
                success=False,
                slot_id="",
                zone_index=zone_index,
                sku_id=sku_id,
                quantity=quantity,
                error_message="WMS_PICK_SLOT_PROBABILISTIC_FAULT",
            )
        slot_id = f"SLOT_Z{zone_index}_{order_id[:8]}"
        self.reserved_slots[slot_id] = {
            "order_id": order_id,
            "zone_index": zone_index,
            "sku_id": sku_id,
            "quantity": quantity,
            "status": "RESERVED",
        }
        return PickSlotResult(
            success=True,
            slot_id=slot_id,
            zone_index=zone_index,
            sku_id=sku_id,
            quantity=quantity,
        )

    def release_pick_slot(
        self,
        slot_id: str,
        zone_index: int,
        idempotency_token: str,
    ) -> bool:
        """Compensating action: release reserved picking slot."""
        if slot_id in self.reserved_slots:
            self.reserved_slots[slot_id]["status"] = "RELEASED"
        return True


class FakeCarrierManifestAdapter(CarrierManifestPort):
    """In-memory test double for freight carrier logistics booking and parcel dispatch."""

    def __init__(
        self,
        failure_rate: float = 0.0,
        simulated_latency_ms: float = 0.0,
        seed: int = 42,
    ) -> None:
        _validate_fake_params(failure_rate, simulated_latency_ms)
        self.failure_rate = failure_rate
        self.simulated_latency_ms = simulated_latency_ms
        self._rng = random.Random(seed)
        self.recorded_latencies_ms: list[float] = []
        self.manifests: dict[str, dict[str, Any]] = {}
        self.fail_orders: dict[str, str] = {}

    def set_order_failure(
        self, order_id: str, error_message: str = "503_CARRIER_SERVICE_UNAVAILABLE"
    ) -> None:
        """Inject targeted carrier failure."""
        self.fail_orders[order_id] = error_message

    def clear_failures(self) -> None:
        """Reset targeted failures."""
        self.fail_orders.clear()

    def _should_fail_probabilistically(self) -> bool:
        return self.failure_rate > 0.0 and (
            self.failure_rate >= 1.0 or self._rng.random() < self.failure_rate
        )

    def book_manifest(
        self,
        order_id: str,
        origin_zone: int,
        destination_postal_prefix: str,
        sku_id: str,
        quantity: int,
        idempotency_token: str,
    ) -> CarrierManifestResult:
        """Book shipping manifest or trigger targeted/probabilistic simulated failure."""
        self.recorded_latencies_ms.append(self.simulated_latency_ms)
        if order_id in self.fail_orders:
            return CarrierManifestResult(
                success=False,
                manifest_id="",
                carrier_id="SF_EXPRESS",
                tracking_number="",
                estimated_transit_hours=0.0,
                error_message=self.fail_orders[order_id],
            )
        if self._should_fail_probabilistically():
            return CarrierManifestResult(
                success=False,
                manifest_id="",
                carrier_id="SF_EXPRESS",
                tracking_number="",
                estimated_transit_hours=0.0,
                error_message="503_CARRIER_PROBABILISTIC_FAULT",
            )

        manifest_id = f"MAN_{origin_zone}_{order_id[:8]}"
        tracking_number = f"SF{origin_zone}99{destination_postal_prefix}"
        self.manifests[manifest_id] = {
            "order_id": order_id,
            "origin_zone": origin_zone,
            "destination_postal_prefix": destination_postal_prefix,
            "status": "BOOKED",
        }
        return CarrierManifestResult(
            success=True,
            manifest_id=manifest_id,
            carrier_id="SF_EXPRESS",
            tracking_number=tracking_number,
            estimated_transit_hours=24.0,
        )

    def cancel_manifest(
        self,
        manifest_id: str,
        idempotency_token: str,
    ) -> bool:
        """Compensating action: cancel carrier manifest."""
        if manifest_id in self.manifests:
            self.manifests[manifest_id]["status"] = "CANCELLED"
        return True
