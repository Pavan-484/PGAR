"""
Baseline routing algorithms: Dijkstra, Bellman-Ford, ECMP, and Random routing.
"""

import networkx as nx
from typing import Dict, List, Tuple, Optional
import heapq
import random
import numpy as np


class DijkstraRouting:
    """Dijkstra's shortest path routing algorithm."""

    def __init__(self, G: nx.Graph, weight: str = 'delay'):
        """
        Initialize Dijkstra routing.

        Args:
            G: Network topology graph
            weight: Edge attribute to use as weight
        """
        self.G = G
        self.weight = weight
        self.paths: Dict[Tuple[str, str], List[str]] = {}

    def compute_all_paths(self):
        """Precompute shortest paths between all node pairs."""
        nodes = list(self.G.nodes())
        for source in nodes:
            for target in nodes:
                if source != target:
                    try:
                        path = nx.shortest_path(self.G, source, target,
                                                weight=self.weight)
                        self.paths[(source, target)] = path
                    except nx.NetworkXNoPath:
                        self.paths[(source, target)] = []

    def get_path(self, source: str, target: str) -> List[str]:
        """Get shortest path from source to target."""
        if (source, target) not in self.paths:
            try:
                path = nx.shortest_path(self.G, source, target,
                                        weight=self.weight)
                self.paths[(source, target)] = path
            except nx.NetworkXNoPath:
                return []
        return self.paths[(source, target)]

    def get_path_cost(self, source: str, target: str) -> float:
        """Get total cost of shortest path."""
        path = self.get_path(source, target)
        if len(path) < 2:
            return 0.0

        total_cost = 0.0
        for i in range(len(path) - 1):
            total_cost += self.G.edges[path[i], path[i+1]].get(self.weight, 1.0)

        return total_cost

    def compute_path(self, source: str, target: str) -> List[str]:
        """Compute shortest path from source to target (alias for get_path)."""
        return self.get_path(source, target)

    def find_path(self, source: str, target: str) -> List[str]:
        """Find shortest path from source to target (alias for get_path)."""
        return self.get_path(source, target)


class BellmanFordRouting:
    """Bellman-Ford routing algorithm."""

    def __init__(self, G: nx.Graph, weight: str = 'delay'):
        """
        Initialize Bellman-Ford routing.

        Args:
            G: Network topology graph
            weight: Edge attribute to use as weight
        """
        self.G = G
        self.weight = weight
        self.distances: Dict[str, Dict[str, float]] = {}
        self.predecessor: Dict[str, Dict[str, Optional[str]]] = {}

    def compute_all_paths(self):
        """Compute shortest paths using Bellman-Ford for all nodes."""
        nodes = list(self.G.nodes())

        for source in nodes:
            self._run_bellman_ford(source, nodes)

    def _run_bellman_ford(self, source: str, nodes: List[str]):
        """Run Bellman-Ford from a single source."""
        # Initialize distances and predecessors
        self.distances[source] = {node: float('inf') for node in nodes}
        self.distances[source][source] = 0
        self.predecessor[source] = {node: None for node in nodes}

        # Relax edges |V| - 1 times
        for _ in range(len(nodes) - 1):
            for u, v in self.G.edges():
                edge_weight = self.G.edges[u, v].get(self.weight, 1.0)

                # Process both directions (u -> v and v -> u)
                # Direction 1: u -> v
                if self.distances[source][u] != float('inf'):
                    if self.distances[source][u] + edge_weight < self.distances[source][v]:
                        self.distances[source][v] = self.distances[source][u] + edge_weight
                        self.predecessor[source][v] = u

                # Direction 2: v -> u
                if self.distances[source][v] != float('inf'):
                    if self.distances[source][v] + edge_weight < self.distances[source][u]:
                        self.distances[source][u] = self.distances[source][v] + edge_weight
                        self.predecessor[source][u] = v

    def get_path(self, source: str, target: str) -> List[str]:
        """Get shortest path from source to target."""
        if source not in self.distances:
            self._run_bellman_ford(source, list(self.G.nodes()))

        if self.distances[source][target] == float('inf'):
            return []

        # Reconstruct path using predecessor map
        path = []
        current = target

        while current is not None:
            path.append(current)
            current = self.predecessor[source].get(current)

        path.reverse()

        # Verify path starts at source
        if not path or path[0] != source:
            return []

        return path

    def get_path_cost(self, source: str, target: str) -> float:
        """Get total cost of shortest path."""
        if source not in self.distances:
            self._run_bellman_ford(source, list(self.G.nodes()))

        cost = self.distances[source].get(target, float('inf'))
        return cost if cost != float('inf') else 0.0

    def get_routing_table(self, source: str) -> Dict[str, Optional[str]]:
        """Get routing table for a source node (next hop for each destination)."""
        if source not in self.predecessor:
            self._run_bellman_ford(source, list(self.G.nodes()))

        routing_table = {}
        for dest in self.G.nodes():
            if dest == source:
                routing_table[dest] = source
                continue

            # Find next hop by tracing back from destination
            path = self.get_path(source, dest)
            if len(path) >= 2:
                routing_table[dest] = path[1]
            else:
                routing_table[dest] = None

        return routing_table

    def compute_path(self, source: str, target: str) -> List[str]:
        """Compute shortest path from source to target (alias for get_path)."""
        return self.get_path(source, target)

    def find_path(self, source: str, target: str) -> List[str]:
        """Find shortest path from source to target (alias for get_path)."""
        return self.get_path(source, target)


class RoutingAlgorithm:
    """Base class for routing algorithms."""

    def __init__(self, G: nx.Graph):
        self.G = G

    def get_path(self, source: str, target: str) -> List[str]:
        """Get path from source to target."""
        raise NotImplementedError

    def get_path_cost(self, source: str, target: str) -> float:
        """Get path cost."""
        raise NotImplementedError


def compare_algorithms(G: nx.Graph, source: str, target: str) -> Dict:
    """Compare Dijkstra and Bellman-Ford results."""
    dijkstra = DijkstraRouting(G)
    bellman = BellmanFordRouting(G)

    dijkstra_path = dijkstra.get_path(source, target)
    bellman_path = bellman.get_path(source, target)

    dijkstra_cost = dijkstra.get_path_cost(source, target)
    bellman_cost = bellman.get_path_cost(source, target)

    return {
        'dijkstra': {'path': dijkstra_path, 'cost': dijkstra_cost},
        'bellman_ford': {'path': bellman_path, 'cost': bellman_cost},
        'paths_equal': dijkstra_path == bellman_path,
        'costs_equal': abs(dijkstra_cost - bellman_cost) < 1e-6
    }


class ECMPRouting:
    """
    Equal-Cost Multi-Path (ECMP) routing algorithm.

    ECMP distributes traffic across multiple equal-cost shortest paths,
    providing load balancing without requiring complex path computation.
    """

    def __init__(self, G: nx.Graph, weight: str = 'delay', num_paths: int = 3):
        """
        Initialize ECMP routing.

        Args:
            G: Network topology graph
            weight: Edge attribute to use as weight
            num_paths: Maximum number of equal-cost paths to consider
        """
        self.G = G
        self.weight = weight
        self.num_paths = num_paths
        self.paths: Dict[Tuple[str, str], List[List[str]]] = {}
        self.current_path_index: Dict[Tuple[str, str], int] = {}

    def _find_k_shortest_paths(self, source: str, target: str) -> List[List[str]]:
        """
        Find k shortest paths using Yen's algorithm.

        Args:
            source: Source node
            target: Target node

        Returns:
            List of k shortest paths
        """
        try:
            # Use NetworkX's k_shortest_paths if available
            paths = list(nx.shortest_simple_paths(self.G, source, target, weight=self.weight))
            return paths[:self.num_paths]
        except (nx.NetworkXNoPath, AttributeError):
            # Fallback to single shortest path
            try:
                path = nx.shortest_path(self.G, source, target, weight=self.weight)
                return [path] if path else []
            except nx.NetworkXNoPath:
                return []

    def get_all_paths(self, source: str, target: str) -> List[List[str]]:
        """
        Get all equal-cost paths from source to target.

        Args:
            source: Source node
            target: Target node

        Returns:
            List of paths
        """
        if (source, target) not in self.paths:
            self.paths[(source, target)] = self._find_k_shortest_paths(source, target)
            self.current_path_index[(source, target)] = 0

        return self.paths[(source, target)]

    def get_path(self, source: str, target: str) -> List[str]:
        """
        Get a path from source to target using round-robin load balancing.

        Args:
            source: Source node
            target: Target node

        Returns:
            Selected path
        """
        all_paths = self.get_all_paths(source, target)

        if not all_paths:
            return []

        # Round-robin selection
        idx = self.current_path_index[(source, target)]
        path = all_paths[idx]

        # Update index for next call
        self.current_path_index[(source, target)] = (idx + 1) % len(all_paths)

        return path

    def get_random_path(self, source: str, target: str) -> List[str]:
        """
        Get a random path from source to target.

        Args:
            source: Source node
            target: Target node

        Returns:
            Randomly selected path
        """
        all_paths = self.get_all_paths(source, target)

        if not all_paths:
            return []

        return random.choice(all_paths)

    def get_path_cost(self, source: str, target: str) -> float:
        """
        Get cost of the shortest path.

        Args:
            source: Source node
            target: Target node

        Returns:
            Path cost
        """
        all_paths = self.get_all_paths(source, target)

        if not all_paths:
            return 0.0

        # Return cost of first (shortest) path
        path = all_paths[0]
        if len(path) < 2:
            return 0.0

        total_cost = 0.0
        for i in range(len(path) - 1):
            total_cost += self.G.edges[path[i], path[i+1]].get(self.weight, 1.0)

        return total_cost

    def compute_path(self, source: str, target: str) -> List[str]:
        """Compute path from source to target (alias for get_path)."""
        return self.get_path(source, target)

    def find_path(self, source: str, target: str) -> List[str]:
        """Find path from source to target (alias for get_path)."""
        return self.get_path(source, target)


class RandomRouting:
    """
    Random routing algorithm.

    Random routing selects paths randomly from all possible paths,
    providing a simple baseline for comparison.
    """

    def __init__(self, G: nx.Graph, max_hops: int = 10):
        """
        Initialize random routing.

        Args:
            G: Network topology graph
            max_hops: Maximum number of hops for a path
        """
        self.G = G
        self.max_hops = max_hops
        self.paths: Dict[Tuple[str, str], List[str]] = {}

    def _find_random_path(self, source: str, target: str) -> List[str]:
        """
        Find a random path using random walk.

        Args:
            source: Source node
            target: Target node

        Returns:
            Random path
        """
        if source == target:
            return [source]

        path = [source]
        current = source
        visited = {source}

        for _ in range(self.max_hops):
            if current == target:
                return path

            # Get unvisited neighbors
            neighbors = [n for n in self.G.neighbors(current) if n not in visited]

            if not neighbors:
                # Dead end, try to backtrack
                if len(path) > 1:
                    visited.remove(current)
                    path.pop()
                    current = path[-1]
                    continue
                else:
                    return []

            # Randomly select next hop
            current = random.choice(neighbors)
            path.append(current)
            visited.add(current)

        return path if current == target else []

    def get_path(self, source: str, target: str) -> List[str]:
        """
        Get a random path from source to target.

        Args:
            source: Source node
            target: Target node

        Returns:
            Random path
        """
        # Try multiple times to find a valid path
        for _ in range(10):
            path = self._find_random_path(source, target)
            if path and path[-1] == target:
                return path

        # Fallback to shortest path if random walk fails
        try:
            return nx.shortest_path(self.G, source, target)
        except nx.NetworkXNoPath:
            return []

    def get_path_cost(self, source: str, target: str) -> float:
        """
        Get cost of a path (number of hops).

        Args:
            source: Source node
            target: Target node

        Returns:
            Path cost (number of hops)
        """
        path = self.get_path(source, target)
        return max(0, len(path) - 1)

    def compute_path(self, source: str, target: str) -> List[str]:
        """Compute path from source to target (alias for get_path)."""
        return self.get_path(source, target)

    def find_path(self, source: str, target: str) -> List[str]:
        """Find path from source to target (alias for get_path)."""
        return self.get_path(source, target)
