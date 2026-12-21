"""Domain entity and invariant tests for Project Kallisto."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from kallisto_flash_pricing.core.domain.allotment_domain import (
    ZoneAllotmentState,
    compute_hamilton_water_filling,
)
from kallisto_flash_pricing.core.domain.order import (
    FlashSaleOrder,
    ParseError,
)
from kallisto_flash_pricing.core.domain.pricing_domain import (
    MarkdownLadderCommitment,
    MarkdownMonotonicityViolationError,
    ReferencePriceState,
)
from kallisto_flash_pricing.core.domain.topology import (
    FlashAllotmentTopology,
    echelon_to_geodesic_index,
)


class TestDomainOrderEntities:
    """Test FlashSaleOrder and CompetitorPriceScrape immutability and invariants."""

    def test_valid_flash_sale_order_instantiation(self) -> None:
        """Verify clean creation of valid FlashSaleOrder."""
        order = FlashSaleOrder(
            order_id="ORD-001",
            customer_id="CUST-100",
            campaign_id="CAMP-24H-01",
            macro_hour=5,
            micro_step=12,
            sku_id="SKU_AUDIO_01",
            category_id="electronics_audio",
            zone_id=2,
            quantity=2,
            listed_base_price=200.0,
            applied_markdown=0.20,
            effective_unit_price=160.0,
            customer_lat=31.23,
            customer_lng=121.47,
            postal_prefix="20000",
            accepts_pool_fallback_hint=True,
        )
        assert order.effective_unit_price == 160.0
        assert order.quantity == 2

    def test_invalid_macro_hour_raises_parse_error(self) -> None:
        """macro_hour out of [0, 23] must fail."""
        with pytest.raises(ParseError, match="macro_hour must be in"):
            FlashSaleOrder(
                order_id="ORD-001",
                customer_id="CUST-100",
                campaign_id="CAMP-01",
                macro_hour=24,  # Invalid
                micro_step=1,
                sku_id="SKU-01",
                category_id="cat",
                zone_id=1,
                quantity=1,
                listed_base_price=100.0,
                applied_markdown=0.0,
                effective_unit_price=100.0,
                customer_lat=30.0,
                customer_lng=120.0,
                postal_prefix="10000",
                accepts_pool_fallback_hint=True,
            )

    def test_invalid_price_mismatch_raises_parse_error(self) -> None:
        """effective_unit_price mismatch must fail."""
        with pytest.raises(ParseError, match="does not match base"):
            FlashSaleOrder(
                order_id="ORD-001",
                customer_id="CUST-100",
                campaign_id="CAMP-01",
                macro_hour=0,
                micro_step=1,
                sku_id="SKU-01",
                category_id="cat",
                zone_id=1,
                quantity=1,
                listed_base_price=100.0,
                applied_markdown=0.20,
                effective_unit_price=50.0,  # Expected 80.0
                customer_lat=30.0,
                customer_lng=120.0,
                postal_prefix="10000",
                accepts_pool_fallback_hint=True,
            )


class TestPricingAndReferenceAnchor:
    """Test Daniel Kahneman & Amos Tversky (1979) Prospect Theory loss-aversion & monotonicity."""

    def test_prospect_theory_asymmetric_loss_aversion(self) -> None:
        """Gain vs Loss kink around reference price anchor with lambda = 2.25."""
        ref_state = ReferencePriceState(
            sku_id="SKU_AUDIO_01",
            macro_hour=0,
            reference_price=100.0,
            base_price=100.0,
        )
        # Bargain: price is 80 (20 below ref) -> perceived gain = +20.0
        gain = ref_state.compute_perceived_gain_loss(offered_price=80.0)
        assert gain == pytest.approx(20.0)

        # Sticker shock: price is 120 (20 above ref) -> perceived loss = -2.25 * 20 = -45.0
        loss = ref_state.compute_perceived_gain_loss(offered_price=120.0)
        assert loss == pytest.approx(-45.0)

    def test_exponential_smoothing_reference_price_update(self) -> None:
        """r_{t+1} = 0.85 * r_t + 0.15 * p_t."""
        ref_state = ReferencePriceState(
            sku_id="SKU_01",
            macro_hour=0,
            reference_price=100.0,
            base_price=100.0,
            smoothing_factor=0.85,
        )
        next_state = ref_state.update_with_price(effective_price=80.0, next_hour=1)
        expected = round(0.85 * 100.0 + 0.15 * 80.0, 2)
        assert next_state.reference_price == expected
        assert next_state.macro_hour == 1

    def test_monotonic_markdown_guard_rejects_price_increase(self) -> None:
        """Markdown ladder cannot decrease during a 24h flash sale (d_t >= d_{t-1})."""
        with pytest.raises(MarkdownMonotonicityViolationError, match="Markdown rollback rejected"):
            MarkdownLadderCommitment(
                macro_hour=5,
                sku_id="SKU_01",
                previous_markdown=0.20,
                committed_markdown=0.10,  # Rollback attempted!
                effective_price=90.0,
                base_price=100.0,
            )

    def test_monotonic_markdown_guard_rejects_excessive_step(self) -> None:
        """Markdown step cannot exceed 0.20 in a single hourly jump."""
        with pytest.raises(MarkdownMonotonicityViolationError, match="exceeds max allowed drop"):
            MarkdownLadderCommitment(
                macro_hour=1,
                sku_id="SKU_01",
                previous_markdown=0.00,
                committed_markdown=0.30,  # Jump of 0.30 > 0.20!
                effective_price=70.0,
                base_price=100.0,
            )


class TestAllotmentAndHamiltonRationing:
    """Test physical state transitions and Hamilton water-filling projection."""

    def test_zone_allotment_lifecycle(self) -> None:
        """Verify reserve, commit_dispatch, and rollback_soft_hold."""
        state = ZoneAllotmentState(
            zone_index=1,
            sku_id="SKU_01",
            macro_hour=0,
            on_hand_units=50,
            allocated_units=0,
        )
        assert state.atp_units == 50

        # 1. Reserve 10 units
        reserved = state.reserve(10)
        assert reserved.on_hand_units == 50
        assert reserved.allocated_units == 10
        assert reserved.atp_units == 40

        # 2. Commit dispatch 5 units
        dispatched = reserved.commit_dispatch(5)
        assert dispatched.on_hand_units == 45
        assert dispatched.allocated_units == 5
        assert dispatched.atp_units == 40

        # 3. Rollback remaining 5 units
        rolled_back = dispatched.rollback_soft_hold(5)
        assert rolled_back.on_hand_units == 45
        assert rolled_back.allocated_units == 0
        assert rolled_back.atp_units == 45

    def test_hamilton_water_filling_exact_sum_conservation(self) -> None:
        """When total requests exceed pool stock, sum of rationed allocations equals pool stock."""
        pool_stock = 17
        requests = (8, 6, 10, 5, 4)  # sum = 33 > 17
        allocations = compute_hamilton_water_filling(pool_stock, requests)
        assert sum(allocations) == pool_stock
        assert all(a >= 0 for a in allocations)
        assert all(a <= r for a, r in zip(allocations, requests, strict=True))

    @given(
        pool_stock=st.integers(min_value=0, max_value=500),
        r1=st.integers(min_value=0, max_value=100),
        r2=st.integers(min_value=0, max_value=100),
        r3=st.integers(min_value=0, max_value=100),
        r4=st.integers(min_value=0, max_value=100),
        r5=st.integers(min_value=0, max_value=100),
    )
    def test_property_hamilton_invariants(
        self, pool_stock: int, r1: int, r2: int, r3: int, r4: int, r5: int
    ) -> None:
        """Property-based invariant proof of Hamilton water-filling."""
        requests = (r1, r2, r3, r4, r5)
        allocations = compute_hamilton_water_filling(pool_stock, requests)
        total_req = sum(requests)
        if total_req <= pool_stock:
            assert allocations == requests
        else:
            assert sum(allocations) == pool_stock
            assert all(a <= r for a, r in zip(allocations, requests, strict=True))

    def test_hamilton_priority_weights_kkt_direction_and_validation(self) -> None:
        """Higher priority weight w_z must protect zone z from cuts (a_z = Q_z - nu/w_z)."""
        assert compute_hamilton_water_filling(8, (10, 10), (2.0, 1.0)) == (6, 2)
        assert compute_hamilton_water_filling(2, (10, 10), (2.0, 1.0)) == (2, 0)
        with pytest.raises(ValueError, match="length"):
            compute_hamilton_water_filling(5, (10, 10), (1.0,))
        with pytest.raises(ValueError, match="strictly positive"):
            compute_hamilton_water_filling(5, (10, 10), (0.0, 1.0))
        with pytest.raises(ValueError, match="strictly positive"):
            compute_hamilton_water_filling(5, (10, 10), (-1.0, 2.0))

    @given(
        pool_stock=st.integers(min_value=0, max_value=200),
        q=st.integers(min_value=1, max_value=100),
        w_low=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
        delta_w=st.floats(min_value=0.05, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_property_hamilton_higher_priority_receives_at_least_as_much(
        self, pool_stock: int, q: int, w_low: float, delta_w: float
    ) -> None:
        """For equal requests Q_1 == Q_2 and w_1 > w_2, exact KKT enforces A_1 >= A_2."""
        w_high = w_low + delta_w
        allocs = compute_hamilton_water_filling(pool_stock, (q, q), (w_high, w_low))
        assert allocs[0] >= allocs[1]
        assert sum(allocs) == min(pool_stock, 2 * q)


class TestTopologyAndSurjection:
    """Test 1 Virtual Pool + 5 Regional Zones topology invariants."""

    def test_canonical_surjection_and_colocation_identity(self) -> None:
        """Verify phi(0) == phi(3) == 2 and D_{0,3} == 0.00 km."""
        assert echelon_to_geodesic_index(0) == 2
        assert echelon_to_geodesic_index(3) == 2
        assert echelon_to_geodesic_index(1) == 0

        topology = FlashAllotmentTopology.create_canonical_topology()
        assert len(topology.nodes) == 6
        assert topology.is_colocated(0, 3)
        assert topology.is_colocated(3, 0)
        assert topology.get_distance(0, 3) == 0.0
        assert topology.get_distance(3, 0) == 0.0

    def test_holding_cost_hierarchy(self) -> None:
        """Holding cost in regional zones must exceed central pool storage (h_z > h_0)."""
        topology = FlashAllotmentTopology.create_canonical_topology()
        pool_holding = topology.nodes[0].hourly_holding_cost
        for z in range(1, 6):
            zone_holding = topology.nodes[z].hourly_holding_cost
            assert zone_holding > pool_holding, (
                f"Zone {z} holding cost {zone_holding} not > pool {pool_holding}"
            )
