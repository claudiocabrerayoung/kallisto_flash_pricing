"""Physical and virtual network topology for flash-sale allocation and regional zones.

Formalizes the 1 Virtual Pool + 5 Regional Zones topology and the canonical
surjection phi: {0..5}_zone -> {0..4}_geo.
Zero external infrastructure dependencies.
"""

from __future__ import annotations

import dataclasses
import math


def echelon_to_geodesic_index(zone_index: int) -> int:
    """Canonical index surjection phi: {0..5}_zone -> {0..4}_geo.

    Maps logical zone nodes to physical geographic fulfillment centroids.
    Node 0 (POOL_0_NATIONAL) is co-located with Wuhan regional campus (g=2).
    """
    if zone_index == 0:
        return 2  # Co-located at Wuhan regional campus (g=2)
    if 1 <= zone_index <= 5:
        return zone_index - 1
    raise ValueError(f"Zone index must be in [0, 5], got {zone_index}")


@dataclasses.dataclass(frozen=True, slots=True)
class FlashNode:
    """Immutable representation of a flash fulfillment node in the network."""

    zone_index: int
    node_name: str
    is_virtual_pool: bool
    geo_cluster: int
    latitude: float
    longitude: float
    hourly_holding_cost: float
    picking_cost_per_unit: float
    base_shipping_cost: float

    def __post_init__(self) -> None:
        """Validate topological invariants."""
        if not (0 <= self.zone_index <= 5):
            raise ValueError(f"zone_index must be in [0, 5], got {self.zone_index}")
        expected_geo = echelon_to_geodesic_index(self.zone_index)
        if self.geo_cluster != expected_geo:
            raise ValueError(
                f"Surjection violation: node {self.zone_index} has geo_cluster {self.geo_cluster}, "
                f"expected {expected_geo}"
            )
        if self.hourly_holding_cost < 0.0:
            raise ValueError("hourly_holding_cost cannot be negative")


@dataclasses.dataclass(frozen=True, slots=True)
class FlashAllotmentTopology:
    """Master network topology governing the 1 Virtual Pool + 5 Regional Zones fleet."""

    nodes: tuple[FlashNode, ...]
    distance_matrix_km: tuple[tuple[float, ...], ...]

    @classmethod
    def create_canonical_topology(cls) -> FlashAllotmentTopology:
        """Construct the canonical 6-node topology with verified co-location identity."""
        # 5 Physical Centroids:
        # g=0: Beijing (North) - (39.9042, 116.4074)
        # g=1: Shanghai (East) - (31.2304, 121.4737)
        # g=2: Wuhan (Central Co-located Hub) - (30.5928, 114.3055)
        # g=3: Shenzhen (South) - (22.5431, 114.0579)
        # g=4: Chengdu (West) - (30.5728, 104.0668)
        geo_coords: dict[int, tuple[float, float]] = {
            0: (39.9042, 116.4074),
            1: (31.2304, 121.4737),
            2: (30.5928, 114.3055),
            3: (22.5431, 114.0579),
            4: (30.5728, 104.0668),
        }

        nodes = (
            FlashNode(
                zone_index=0,
                node_name="POOL_0_NATIONAL",
                is_virtual_pool=True,
                geo_cluster=2,
                latitude=geo_coords[2][0],
                longitude=geo_coords[2][1],
                hourly_holding_cost=0.08,  # Lower bulk central storage cost
                picking_cost_per_unit=1.20,
                base_shipping_cost=15.00,
            ),
            FlashNode(
                zone_index=1,
                node_name="ZONE_1_NORTH_BEIJING",
                is_virtual_pool=False,
                geo_cluster=0,
                latitude=geo_coords[0][0],
                longitude=geo_coords[0][1],
                hourly_holding_cost=0.15,  # Higher forward edge-staging cost
                picking_cost_per_unit=1.50,
                base_shipping_cost=8.00,
            ),
            FlashNode(
                zone_index=2,
                node_name="ZONE_2_EAST_SHANGHAI",
                is_virtual_pool=False,
                geo_cluster=1,
                latitude=geo_coords[1][0],
                longitude=geo_coords[1][1],
                hourly_holding_cost=0.15,
                picking_cost_per_unit=1.50,
                base_shipping_cost=8.00,
            ),
            FlashNode(
                zone_index=3,
                node_name="ZONE_3_CENTRAL_WUHAN",
                is_virtual_pool=False,
                geo_cluster=2,
                latitude=geo_coords[2][0],
                longitude=geo_coords[2][1],
                hourly_holding_cost=0.15,
                picking_cost_per_unit=1.50,
                base_shipping_cost=8.00,
            ),
            FlashNode(
                zone_index=4,
                node_name="ZONE_4_SOUTH_SHENZHEN",
                is_virtual_pool=False,
                geo_cluster=3,
                latitude=geo_coords[3][0],
                longitude=geo_coords[3][1],
                hourly_holding_cost=0.15,
                picking_cost_per_unit=1.50,
                base_shipping_cost=8.00,
            ),
            FlashNode(
                zone_index=5,
                node_name="ZONE_5_WEST_CHENGDU",
                is_virtual_pool=False,
                geo_cluster=4,
                latitude=geo_coords[4][0],
                longitude=geo_coords[4][1],
                hourly_holding_cost=0.15,
                picking_cost_per_unit=1.50,
                base_shipping_cost=8.00,
            ),
        )

        # Haversine distance matrix between nodes (6x6)
        def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
            r = 6371.0
            phi1, phi2 = math.radians(lat1), math.radians(lat2)
            dphi = math.radians(lat2 - lat1)
            dlambda = math.radians(lon2 - lon1)
            a = (
                math.sin(dphi / 2.0) ** 2
                + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
            )
            return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

        matrix: list[tuple[float, ...]] = []
        for n1 in nodes:
            row: list[float] = []
            for n2 in nodes:
                if n1.zone_index == n2.zone_index or (n1.geo_cluster == n2.geo_cluster):
                    row.append(0.0)
                else:
                    d = haversine_km(n1.latitude, n1.longitude, n2.latitude, n2.longitude)
                    row.append(round(d, 2))
            matrix.append(tuple(row))

        return cls(nodes=nodes, distance_matrix_km=tuple(matrix))

    def get_distance(self, z1: int, z2: int) -> float:
        """Look up geodesic distance in km between two zone nodes."""
        return self.distance_matrix_km[z1][z2]

    def is_colocated(self, z1: int, z2: int) -> bool:
        """Verify exact co-location identity between two nodes."""
        return (
            z1 == z2
            or (z1 == 0 and z2 == 3)
            or (z1 == 3 and z2 == 0)
            or (self.nodes[z1].geo_cluster == self.nodes[z2].geo_cluster)
        )
