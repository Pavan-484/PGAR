"""
Network topology definitions for PGR simulation.
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple


class TopologyGenerator:
    """Generate various network topologies for simulation."""

    @staticmethod
    def fat_tree(k: int) -> nx.Graph:
        """
        Generate a Fat-Tree topology with k pods.

        Args:
            k: Number of pods (must be even)

        Returns:
            NetworkX Graph representing Fat-Tree topology
        """
        if k % 2 != 0:
            raise ValueError("k must be even for Fat-Tree")

        G = nx.Graph()

        # Number of core switches = (k/2)^2
        num_core = (k // 2) ** 2

        # Create core switches
        for i in range(num_core):
            G.add_node(f"core_{i}", type="switch", level="core")

        # Create pods
        for pod in range(k):
            # Edge and aggregation switches in each pod
            for i in range(k // 2):
                G.add_node(f"pod{pod}_edge_{i}", type="switch", level="edge")
                G.add_node(f"pod{pod}_agg_{i}", type="switch", level="agg")

                # Connect edge to aggregation
                G.add_edge(f"pod{pod}_edge_{i}", f"pod{pod}_agg_{i}",
                          capacity=10.0, delay=0.001)

            # Connect aggregation to core
            for agg in range(k // 2):
                for core in range(num_core):
                    if core % (k // 2) == agg:
                        G.add_edge(f"pod{pod}_agg_{agg}", f"core_{core}",
                                  capacity=10.0, delay=0.01)

        # Add hosts (simplified - connect to edge switches)
        host_id = 0
        for pod in range(k):
            for edge in range(k // 2):
                for h in range(k // 2):
                    host_name = f"host_{host_id}"
                    G.add_node(host_name, type="host")
                    G.add_edge(host_name, f"pod{pod}_edge_{edge}",
                              capacity=1.0, delay=0.0001)
                    host_id += 1

        # Add inter-core connections for full connectivity
        for i in range(num_core):
            for j in range(i + 1, num_core):
                G.add_edge(f"core_{i}", f"core_{j}",
                          capacity=20.0, delay=0.005)

        return G

    @staticmethod
    def random_graph(num_nodes: int, edge_prob: float = 0.3,
                     seed: int = None) -> nx.Graph:
        """
        Generate a random graph topology.

        Args:
            num_nodes: Number of nodes
            edge_prob: Probability of edge creation
            seed: Random seed for reproducibility

        Returns:
            NetworkX Graph representing random topology
        """
        G = nx.erdos_renyi_graph(num_nodes, edge_prob, seed=seed)

        # Ensure connectivity
        while not nx.is_connected(G):
            G = nx.erdos_renyi_graph(num_nodes, edge_prob, seed=seed)

        # Add attributes
        for u, v in G.edges():
            G.edges[u, v]['capacity'] = np.random.uniform(5.0, 20.0)
            G.edges[u, v]['delay'] = np.random.uniform(0.001, 0.01)

        for node in G.nodes():
            G.nodes[node]['type'] = 'switch'

        return G

    @staticmethod
    def grid(rows: int, cols: int) -> nx.Graph:
        """
        Generate a grid topology.

        Args:
            rows: Number of rows
            cols: Number of columns

        Returns:
            NetworkX Graph representing grid topology
        """
        G = nx.grid_2d_graph(rows, cols)

        # Relabel nodes for easier handling
        mapping = {(i, j): f"node_{i}_{j}" for i in range(rows) for j in range(cols)}
        G = nx.relabel_nodes(G, mapping)

        # Add attributes
        for u, v in G.edges():
            G.edges[u, v]['capacity'] = 10.0
            G.edges[u, v]['delay'] = 0.001

        for node in G.nodes():
            G.nodes[node]['type'] = 'switch'

        return G

    @staticmethod
    def scale_free(num_nodes: int, m: int = 2, seed: int = None) -> nx.Graph:
        """
        Generate a scale-free topology using Barabási-Albert model.

        Args:
            num_nodes: Number of nodes
            m: Number of edges to attach from a new node to existing nodes
            seed: Random seed for reproducibility

        Returns:
            NetworkX Graph representing scale-free topology
        """
        G = nx.barabasi_albert_graph(num_nodes, m, seed=seed)

        # Relabel nodes for easier handling
        mapping = {i: f"node_{i}" for i in range(num_nodes)}
        G = nx.relabel_nodes(G, mapping)

        # Add attributes
        for u, v in G.edges():
            G.edges[u, v]['capacity'] = np.random.uniform(5.0, 20.0)
            G.edges[u, v]['delay'] = np.random.uniform(0.001, 0.01)

        for node in G.nodes():
            G.nodes[node]['type'] = 'switch'

        return G

    @staticmethod
    def _build_geo(coords: Dict[str, Tuple[float, float]],
                   edges: List[Tuple[str, str]],
                   capacity: float = 10.0) -> nx.Graph:
        """
        Build a graph from real geographic coordinates (lon, lat) and an edge list.

        Node positions are stored (normalised to [0, 1]) so the dashboard can lay
        the network out like a map. Link delay is derived from geographic distance
        (≈ propagation delay), giving realistic, non-uniform link costs.
        """
        G = nx.Graph()
        lons = [c[0] for c in coords.values()]
        lats = [c[1] for c in coords.values()]
        minx, maxx = min(lons), max(lons)
        miny, maxy = min(lats), max(lats)
        dx = (maxx - minx) or 1.0
        dy = (maxy - miny) or 1.0
        for name, (lon, lat) in coords.items():
            G.add_node(name, type="router", label=name,
                       x=(lon - minx) / dx, y=1.0 - (lat - miny) / dy)  # flip lat for screen
        for u, v in edges:
            lon1, lat1 = coords[u]
            lon2, lat2 = coords[v]
            # Rough great-circle-ish distance (degrees -> km) -> propagation seconds.
            km = ((lon1 - lon2) ** 2 + (lat1 - lat2) ** 2) ** 0.5 * 111.0
            delay = max(0.001, km / 200000.0 * 1000.0)  # fibre ~200,000 km/s, seconds
            G.add_edge(u, v, capacity=capacity, delay=round(delay, 4))
        return G

    @staticmethod
    def abilene() -> nx.Graph:
        """The Abilene (Internet2) US research backbone — 11 nodes, 14 links.

        A canonical traffic-engineering benchmark topology.
        """
        coords = {
            "Seattle": (-122.3, 47.6), "Sunnyvale": (-122.0, 37.4),
            "LosAngeles": (-118.2, 34.0), "Denver": (-105.0, 39.7),
            "KansasCity": (-94.6, 39.1), "Houston": (-95.4, 29.8),
            "Indianapolis": (-86.1, 39.8), "Chicago": (-87.6, 41.9),
            "Atlanta": (-84.4, 33.7), "Washington": (-77.0, 38.9),
            "NewYork": (-74.0, 40.7),
        }
        edges = [
            ("Seattle", "Sunnyvale"), ("Seattle", "Denver"),
            ("Sunnyvale", "LosAngeles"), ("Sunnyvale", "Denver"),
            ("LosAngeles", "Houston"), ("Denver", "KansasCity"),
            ("KansasCity", "Houston"), ("KansasCity", "Indianapolis"),
            ("Houston", "Atlanta"), ("Indianapolis", "Atlanta"),
            ("Indianapolis", "Chicago"), ("Atlanta", "Washington"),
            ("Chicago", "NewYork"), ("Washington", "NewYork"),
        ]
        return TopologyGenerator._build_geo(coords, edges, capacity=10.0)

    @staticmethod
    def geant() -> nx.Graph:
        """A representative GÉANT European research backbone (major PoPs).

        Approximates the GÉANT topology (Internet Topology Zoo) with its main
        European points of presence and core links — used to show GPAR on a
        larger, irregular, real-world-style network.
        """
        coords = {
            "Dublin": (-6.3, 53.3), "London": (-0.1, 51.5), "Paris": (2.3, 48.9),
            "Amsterdam": (4.9, 52.4), "Brussels": (4.4, 50.8), "Frankfurt": (8.7, 50.1),
            "Geneva": (6.1, 46.2), "Madrid": (-3.7, 40.4), "Lisbon": (-9.1, 38.7),
            "Milan": (9.2, 45.5), "Rome": (12.5, 41.9), "Zurich": (8.5, 47.4),
            "Vienna": (16.4, 48.2), "Prague": (14.4, 50.1), "Berlin": (13.4, 52.5),
            "Copenhagen": (12.6, 55.7), "Stockholm": (18.1, 59.3), "Oslo": (10.7, 59.9),
            "Warsaw": (21.0, 52.2), "Budapest": (19.0, 47.5), "Athens": (23.7, 38.0),
            "Helsinki": (24.9, 60.2),
        }
        edges = [
            ("Dublin", "London"), ("London", "Paris"), ("London", "Amsterdam"),
            ("Paris", "Brussels"), ("Paris", "Madrid"), ("Paris", "Geneva"),
            ("Brussels", "Amsterdam"), ("Amsterdam", "Frankfurt"),
            ("Frankfurt", "Berlin"), ("Frankfurt", "Zurich"), ("Frankfurt", "Prague"),
            ("Madrid", "Lisbon"), ("Madrid", "Geneva"), ("Geneva", "Milan"),
            ("Zurich", "Milan"), ("Milan", "Rome"), ("Rome", "Athens"),
            ("Prague", "Vienna"), ("Vienna", "Budapest"), ("Vienna", "Warsaw"),
            ("Berlin", "Warsaw"), ("Berlin", "Copenhagen"),
            ("Copenhagen", "Stockholm"), ("Stockholm", "Oslo"),
            ("Stockholm", "Helsinki"), ("Budapest", "Athens"), ("Warsaw", "Helsinki"),
        ]
        return TopologyGenerator._build_geo(coords, edges, capacity=10.0)

    @staticmethod
    def get_link_capacities(G: nx.Graph) -> Dict[Tuple[str, str], float]:
        """Get all link capacities from topology."""
        return {(u, v): G.edges[u, v].get('capacity', 10.0)
                for u, v in G.edges()}

    @staticmethod
    def get_link_delays(G: nx.Graph) -> Dict[Tuple[str, str], float]:
        """Get all link delays from topology."""
        return {(u, v): G.edges[u, v].get('delay', 0.001)
                for u, v in G.edges()}
