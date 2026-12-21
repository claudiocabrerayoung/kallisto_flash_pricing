"""Hexagonal port interfaces for external infrastructure services.

Supports Garcia-Molina & Salem (1987) 4-step distributed flash-checkout sagas:
Step 1: Inventory Soft-Hold (OCC CAS Shards)
Step 2: Payment Gateway (Pre-Auth, Capture ASC 606, Void/Refund)
Step 3: Warehouse WMS Pick-Slot Allocation
Step 4: Freight Carrier Logistics Manifest Dispatch
"""

from __future__ import annotations

import dataclasses
from typing import Protocol, runtime_checkable


@dataclasses.dataclass(frozen=True, slots=True)
class PaymentAuthResult:
    """Result of credit card / payment pre-authorization hold."""

    success: bool
    auth_token: str
    authorized_amount_cents: int
    idempotency_token: str
    error_message: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class PaymentCaptureResult:
    """Result of payment capture triggering GAAP ASC 606 revenue recognition."""

    success: bool
    capture_id: str
    captured_amount_cents: int
    settled_at_iso: str
    error_message: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class PickSlotResult:
    """Result of warehouse WMS picking labor slot reservation."""

    success: bool
    slot_id: str
    zone_index: int
    sku_id: str
    quantity: int
    error_message: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class CarrierManifestResult:
    """Result of carrier logistics shipping manifest generation."""

    success: bool
    manifest_id: str
    carrier_id: str
    tracking_number: str
    estimated_transit_hours: float
    error_message: str | None = None


@runtime_checkable
class PaymentGatewayPort(Protocol):
    """Port for customer payment authorization, capture, and compensating rollback."""

    def authorize_hold(
        self,
        order_id: str,
        amount_cents: int,
        idempotency_token: str,
    ) -> PaymentAuthResult:
        """Place pre-authorization hold on customer funds."""
        ...

    def capture_payment(
        self,
        order_id: str,
        auth_token: str,
        amount_cents: int,
        idempotency_token: str,
    ) -> PaymentCaptureResult:
        """Capture pre-authorized funds and confirm ASC 606 revenue transfer."""
        ...

    def void_or_refund(
        self,
        order_id: str,
        auth_token: str,
        idempotency_token: str,
    ) -> bool:
        """Compensating action: void pre-authorization hold upon downstream saga failure."""
        ...


@runtime_checkable
class WarehousePickSlotPort(Protocol):
    """Port for warehouse WMS physical picking station slot allocation."""

    def reserve_pick_slot(
        self,
        order_id: str,
        zone_index: int,
        sku_id: str,
        quantity: int,
        idempotency_token: str,
    ) -> PickSlotResult:
        """Reserve physical picking labor slot at regional fulfillment center."""
        ...

    def release_pick_slot(
        self,
        slot_id: str,
        zone_index: int,
        idempotency_token: str,
    ) -> bool:
        """Compensating action: release reserved picking slot."""
        ...


@runtime_checkable
class CarrierManifestPort(Protocol):
    """Port for freight carrier dispatch and shipping manifest creation."""

    def book_manifest(
        self,
        order_id: str,
        origin_zone: int,
        destination_postal_prefix: str,
        sku_id: str,
        quantity: int,
        idempotency_token: str,
    ) -> CarrierManifestResult:
        """Generate carrier dispatch label and book logistics parcel."""
        ...

    def cancel_manifest(
        self,
        manifest_id: str,
        idempotency_token: str,
    ) -> bool:
        """Compensating action: cancel carrier shipping manifest."""
        ...
