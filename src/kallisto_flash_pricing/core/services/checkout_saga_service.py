"""Sharded OCC Soft-Hold Store, 4-Step Garcia-Molina Checkout Saga & Tip-Bound Hash Ledger.

Implements:
- INV-09: Consistent-hash sharded OCC CompareAndSet preventing overselling under burst traffic.
- INV-10: 4-step Garcia-Molina & Salem (1987) Checkout Saga with deterministic reverse-order
  compensating actions (C3 Release Pick -> C2 Void Auth -> C1 Rollback Soft-Hold), guaranteeing
  zero dangling inventory holds.
- INV-12: Tip-bound Haber-Stornetta SHA-256 timestamp chain + DDIA 2026 fenced transactional
  outbox preventing zombie-leader overwrites.
- Idempotency-first SHA-256 digest lookup BEFORE shard hydration (409 on conflict).
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from typing import Any

from kallisto_flash_pricing._kernels.infrastructure.concurrency_control import CompareAndSet
from kallisto_flash_pricing._kernels.infrastructure.data_intensive_architecture import (
    ConsistentHashPartitioner,
    FencedTransactionalOutboxCoordinator,
    HaberStornettaHashChainLedger,
)
from kallisto_flash_pricing.core.domain.action_shield import (
    ActionShieldViolationError,
    FlashActionShield,
)
from kallisto_flash_pricing.core.domain.allotment_domain import ZoneAllotmentState
from kallisto_flash_pricing.core.domain.order import FlashSaleOrder
from kallisto_flash_pricing.core.ports.analytics_repository import IdempotencyConflictError
from kallisto_flash_pricing.core.ports.gateway_ports import (
    CarrierManifestPort,
    PaymentGatewayPort,
    WarehousePickSlotPort,
)
from kallisto_flash_pricing.core.services.gaap_accounting_service import (
    KallistoGAAPAccountingService,
)


@dataclasses.dataclass(frozen=True, slots=True)
class KallistoCheckoutOutcome:
    """Immutable outcome of a single micro-step checkout Saga execution."""

    order_id: str
    status: str  # COMMITTED | COMPENSATED | REJECTED_CENSORED | REPLAYED
    fulfilled_zone: int | None
    recognized_revenue_cny: float
    net_contribution_cny: float
    saga_steps_executed: tuple[str, ...]
    compensated_steps: tuple[str, ...]
    cas_retries: int
    fencing_token: int
    latency_us: float
    ledger_sequence: int | None
    error_message: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _VersionedZoneCell:
    state: ZoneAllotmentState
    version: int


class KallistoShardStore:
    """Hash-partitioned OCC CompareAndSet inventory store preventing overselling (INV-09)."""

    def __init__(self, initial_states: dict[tuple[int, str], ZoneAllotmentState]) -> None:
        self._partitioner = ConsistentHashPartitioner(num_partitions=6)
        self._cells: dict[tuple[int, str], CompareAndSet[_VersionedZoneCell]] = {
            key: CompareAndSet(_VersionedZoneCell(state=st, version=0))
            for key, st in initial_states.items()
        }

    def shard_id(self, sku_id: str, zone_index: int) -> int:
        """Return deterministic partition index via vendored ConsistentHashPartitioner."""
        return self._partitioner.get_partition(f"{zone_index}:{sku_id}")

    def get_state(self, zone_index: int, sku_id: str) -> ZoneAllotmentState:
        """Read current immutable ZoneAllotmentState for (zone_index, sku_id)."""
        return self._cells[(zone_index, sku_id)].state.state

    def try_reserve_cas(
        self,
        zone_index: int,
        sku_id: str,
        quantity: int,
        *,
        max_retries: int = 5,
    ) -> tuple[bool, int]:
        """Atomically acquire soft-hold lease via CAS; returns (succeeded, retries)."""
        cell = self._cells[(zone_index, sku_id)]
        for attempt in range(max_retries):
            expected = cell.state
            if expected.state.atp_units < quantity:
                return False, attempt
            candidate = _VersionedZoneCell(
                state=expected.state.reserve(quantity),
                version=expected.version + 1,
            )
            if cell.update(expected, candidate):
                return True, attempt
        return False, max_retries

    def commit_dispatch_cas(self, zone_index: int, sku_id: str, quantity: int) -> None:
        """Physically decrement both on_hand and allocated units upon carrier dispatch."""
        cell = self._cells[(zone_index, sku_id)]
        while True:
            expected = cell.state
            candidate = _VersionedZoneCell(
                state=expected.state.commit_dispatch(quantity),
                version=expected.version + 1,
            )
            if cell.update(expected, candidate):
                return

    def rollback_soft_hold_cas(self, zone_index: int, sku_id: str, quantity: int) -> None:
        """Release soft-hold lease upon Saga compensation, leaving on_hand untouched."""
        cell = self._cells[(zone_index, sku_id)]
        while True:
            expected = cell.state
            candidate = _VersionedZoneCell(
                state=expected.state.rollback_soft_hold(quantity),
                version=expected.version + 1,
            )
            if cell.update(expected, candidate):
                return


class KallistoCheckoutSagaService:
    """Idempotency-first 4-step Garcia-Molina Checkout Saga with fenced outbox & hash ledger."""

    def __init__(
        self,
        *,
        shard_store: KallistoShardStore,
        payment_gateway: PaymentGatewayPort,
        warehouse_gateway: WarehousePickSlotPort,
        carrier_gateway: CarrierManifestPort,
        gaap_service: KallistoGAAPAccountingService,
        action_shield: FlashActionShield | None = None,
    ) -> None:
        self.shard_store = shard_store
        self.payment_gateway = payment_gateway
        self.warehouse_gateway = warehouse_gateway
        self.carrier_gateway = carrier_gateway
        self.gaap_service = gaap_service
        self.action_shield = action_shield or FlashActionShield()
        self.outbox_coordinator = FencedTransactionalOutboxCoordinator()
        self.hash_ledger = HaberStornettaHashChainLedger()
        self._idempotency_cache: dict[str, tuple[str, KallistoCheckoutOutcome]] = {}

    @staticmethod
    def compute_order_digest(order: FlashSaleOrder) -> str:
        """Compute canonical SHA-256 request digest (zero Python hash() non-determinism)."""
        canonical = json.dumps(
            {
                "order_id": order.order_id,
                "customer_id": order.customer_id,
                "sku_id": order.sku_id,
                "zone_id": order.zone_id,
                "quantity": order.quantity,
                "effective_unit_price": order.effective_unit_price,
                "macro_hour": order.macro_hour,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def verify_ledger_integrity(self) -> tuple[bool, int | None]:
        """Verify tip-bound Haber-Stornetta SHA-256 timestamp chain integrity."""
        return self.hash_ledger.verify_chain()

    def execute_checkout(
        self,
        *,
        order: FlashSaleOrder,
        unit_cogs: float,
        idempotency_key: str | None = None,
        fencing_token: int = 1,
    ) -> KallistoCheckoutOutcome:
        """Execute 4-step Saga with idempotency-first check and exact reverse compensation."""
        t_start = time.perf_counter()
        idem_key = idempotency_key or order.order_id
        req_digest = self.compute_order_digest(order)

        # Idempotency-first lookup BEFORE touching inventory shards
        if idem_key in self._idempotency_cache:
            stored_digest, stored_outcome = self._idempotency_cache[idem_key]
            if stored_digest != req_digest:
                raise IdempotencyConflictError(
                    f"Idempotency key '{idem_key}' reused with mismatched order payload digest"
                )
            elapsed_us = (time.perf_counter() - t_start) * 1e6
            return dataclasses.replace(stored_outcome, status="REPLAYED", latency_us=elapsed_us)

        # Route selection via FlashActionShield
        zone_atp = self.shard_store.get_state(order.zone_id, order.sku_id).atp_units
        pool_atp = self.shard_store.get_state(0, order.sku_id).atp_units
        try:
            target_zone = self.action_shield.verify_checkout_order(order, zone_atp, pool_atp)
        except ActionShieldViolationError as exc:
            outcome = KallistoCheckoutOutcome(
                order_id=order.order_id,
                status="REJECTED_CENSORED",
                fulfilled_zone=None,
                recognized_revenue_cny=0.0,
                net_contribution_cny=0.0,
                saga_steps_executed=(),
                compensated_steps=(),
                cas_retries=0,
                fencing_token=fencing_token,
                latency_us=(time.perf_counter() - t_start) * 1e6,
                ledger_sequence=None,
                error_message=str(exc),
            )
            self._idempotency_cache[idem_key] = (req_digest, outcome)
            return outcome

        executed: list[str] = []
        compensated: list[str] = []

        # Step T1: Reserve OCC soft-hold lease
        reserved, cas_retries = self.shard_store.try_reserve_cas(
            target_zone, order.sku_id, order.quantity
        )
        if not reserved:
            outcome = KallistoCheckoutOutcome(
                order_id=order.order_id,
                status="REJECTED_CENSORED",
                fulfilled_zone=None,
                recognized_revenue_cny=0.0,
                net_contribution_cny=0.0,
                saga_steps_executed=(),
                compensated_steps=(),
                cas_retries=cas_retries,
                fencing_token=fencing_token,
                latency_us=(time.perf_counter() - t_start) * 1e6,
                ledger_sequence=None,
                error_message="OCC_CAS_SOFT_HOLD_EXHAUSTED",
            )
            self._idempotency_cache[idem_key] = (req_digest, outcome)
            return outcome
        executed.append("T1_RESERVE_SOFT_HOLD")

        amount_cents = round(order.effective_unit_price * float(order.quantity) * 100.0)

        # Step T2: Authorize Payment Hold
        auth = self.payment_gateway.authorize_hold(order.order_id, amount_cents, idem_key)
        if not auth.success:
            self.shard_store.rollback_soft_hold_cas(target_zone, order.sku_id, order.quantity)
            compensated.append("C1_ROLLBACK_SOFT_HOLD")
            return self._record_compensated(
                order,
                target_zone,
                executed,
                compensated,
                cas_retries,
                fencing_token,
                t_start,
                idem_key,
                req_digest,
                auth.error_message or "PAYMENT_AUTH_FAILED",
            )
        executed.append("T2_AUTHORIZE_PAYMENT")

        # Step T3: Reserve Warehouse Pick Slot
        pick = self.warehouse_gateway.reserve_pick_slot(
            order.order_id, target_zone, order.sku_id, order.quantity, idem_key
        )
        if not pick.success:
            self.payment_gateway.void_or_refund(order.order_id, auth.auth_token, idem_key)
            compensated.append("C2_VOID_PAYMENT_AUTH")
            self.shard_store.rollback_soft_hold_cas(target_zone, order.sku_id, order.quantity)
            compensated.append("C1_ROLLBACK_SOFT_HOLD")
            return self._record_compensated(
                order,
                target_zone,
                executed,
                compensated,
                cas_retries,
                fencing_token,
                t_start,
                idem_key,
                req_digest,
                pick.error_message or "WMS_PICK_FAILED",
            )
        executed.append("T3_LOCK_PICK_SLOT")

        # Step T4: Emit Carrier Manifest (ASC 606 Transfer of Control trigger)
        manifest = self.carrier_gateway.book_manifest(
            order.order_id, target_zone, order.postal_prefix, order.sku_id, order.quantity, idem_key
        )
        if not manifest.success:
            self.warehouse_gateway.release_pick_slot(pick.slot_id, target_zone, idem_key)
            compensated.append("C3_RELEASE_PICK_SLOT")
            self.payment_gateway.void_or_refund(order.order_id, auth.auth_token, idem_key)
            compensated.append("C2_VOID_PAYMENT_AUTH")
            self.shard_store.rollback_soft_hold_cas(target_zone, order.sku_id, order.quantity)
            compensated.append("C1_ROLLBACK_SOFT_HOLD")
            return self._record_compensated(
                order,
                target_zone,
                executed,
                compensated,
                cas_retries,
                fencing_token,
                t_start,
                idem_key,
                req_digest,
                manifest.error_message or "CARRIER_MANIFEST_FAILED",
            )
        executed.append("T4_EMIT_CARRIER_MANIFEST")

        # Fenced transactional outbox write (rejects stale/zombie fencing tokens!)
        resource_key = f"zone:{target_zone}:sku:{order.sku_id}"
        outbox_payload: dict[str, Any] = {
            "order_id": order.order_id,
            "manifest_id": manifest.manifest_id,
            "sku_id": order.sku_id,
            "zone": target_zone,
            "quantity": order.quantity,
            "asc606_dispatched": True,
        }
        fenced_res = self.outbox_coordinator.fenced_idempotent_write(
            resource_key=resource_key,
            fencing_token=fencing_token,
            idempotency_key=idem_key,
            new_state={"last_order_id": order.order_id, "manifest_id": manifest.manifest_id},
            outbox_payload=outbox_payload,
        )
        if not fenced_res.accepted:
            self.carrier_gateway.cancel_manifest(manifest.manifest_id, idem_key)
            compensated.append("C4_CANCEL_MANIFEST")
            self.warehouse_gateway.release_pick_slot(pick.slot_id, target_zone, idem_key)
            compensated.append("C3_RELEASE_PICK_SLOT")
            self.payment_gateway.void_or_refund(order.order_id, auth.auth_token, idem_key)
            compensated.append("C2_VOID_PAYMENT_AUTH")
            self.shard_store.rollback_soft_hold_cas(target_zone, order.sku_id, order.quantity)
            compensated.append("C1_ROLLBACK_SOFT_HOLD")
            return self._record_compensated(
                order,
                target_zone,
                executed,
                compensated,
                cas_retries,
                fencing_token,
                t_start,
                idem_key,
                req_digest,
                "STALE_FENCING_TOKEN_REJECTED",
            )

        # Commit dispatch & ASC 606 Principal revenue recognition
        self.payment_gateway.capture_payment(
            order.order_id, auth.auth_token, amount_cents, idem_key
        )
        self.shard_store.commit_dispatch_cas(target_zone, order.sku_id, order.quantity)
        recognized_rev, _liab, net_contrib = self.gaap_service.evaluate_micro_checkout_contribution(
            unit_price=order.effective_unit_price,
            unit_cogs=unit_cogs,
            quantity=order.quantity,
            fulfilled_zone=target_zone,
            is_carrier_dispatched_asc606=True,
        )

        cert = self.hash_ledger.append_record(
            client_id=order.customer_id,
            document_payload={
                "order_id": order.order_id,
                "zone": target_zone,
                "qty": order.quantity,
                "recognized_revenue": round(recognized_rev, 4),
                "fencing_token": fencing_token,
            },
            timestamp=time.time(),
        )
        outcome = KallistoCheckoutOutcome(
            order_id=order.order_id,
            status="COMMITTED",
            fulfilled_zone=target_zone,
            recognized_revenue_cny=recognized_rev,
            net_contribution_cny=net_contrib,
            saga_steps_executed=tuple(executed),
            compensated_steps=(),
            cas_retries=cas_retries,
            fencing_token=fencing_token,
            latency_us=(time.perf_counter() - t_start) * 1e6,
            ledger_sequence=cert.sequence_number,
        )
        self._idempotency_cache[idem_key] = (req_digest, outcome)
        return outcome

    def _record_compensated(
        self,
        order: FlashSaleOrder,
        target_zone: int,
        executed: list[str],
        compensated: list[str],
        cas_retries: int,
        fencing_token: int,
        t_start: float,
        idem_key: str,
        req_digest: str,
        error_message: str,
    ) -> KallistoCheckoutOutcome:
        cert = self.hash_ledger.append_record(
            client_id=order.customer_id,
            document_payload={
                "order_id": order.order_id,
                "status": "COMPENSATED",
                "zone": target_zone,
                "compensated": compensated,
                "error": error_message,
            },
            timestamp=time.time(),
        )
        outcome = KallistoCheckoutOutcome(
            order_id=order.order_id,
            status="COMPENSATED",
            fulfilled_zone=None,
            recognized_revenue_cny=0.0,
            net_contribution_cny=0.0,
            saga_steps_executed=tuple(executed),
            compensated_steps=tuple(compensated),
            cas_retries=cas_retries,
            fencing_token=fencing_token,
            latency_us=(time.perf_counter() - t_start) * 1e6,
            ledger_sequence=cert.sequence_number,
            error_message=error_message,
        )
        self._idempotency_cache[idem_key] = (req_digest, outcome)
        return outcome
