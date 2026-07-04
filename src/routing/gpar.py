"""
GPAR (Gradient-based Potential-Aware Routing) Algorithm.

This module implements the core GPAR routing algorithm that integrates:
- Phase 2: Potential Engine (current utilization, burst trend, centrality)
- Phase 3: Prediction Engine (predicted utilization, adaptive predictor selection)

The algorithm uses dynamic potential values as edge weights for finding optimal routes,
with proactive rerouting based on predicted congestion.

Research-Level Design:
----------------------
The GPAR algorithm computes optimal paths by minimizing a potential function that
combines real-time and predicted network state:

    φ(u,v) = α·util_current + β·util_predicted + γ·centrality + δ·burst_trend

Where:
- util_current: Real-time link utilization (reactive)
- util_predicted: Predicted future utilization (proactive)
- centrality: Structural importance of the link (topology-aware)
- burst_trend: Rate of traffic increase (adaptive)

The algorithm supports:
1. Potential-aware path computation using dynamic edge weights
2. Proactive rerouting when predicted congestion exceeds thresholds
3. Multi-path support for load balancing
4. Adaptive routing based on traffic patterns
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from collections import defaultdict
import heapq

from .potential import PotentialEngine, PotentialConfig, LinkPotential
from ..prediction.engine import PredictionEngine
from .gradient_learning import WeightLearner, NetworkMetrics, LossConfig, GradientConfig


@dataclass
class GPARConfig:
    """Configuration for GPAR routing algorithm."""
    # Potential weights
    alpha: float = 0.4      # Weight for current utilization
    beta: float = 0.3       # Weight for predicted utilization
    gamma: float = 0.05     # Weight for centrality (reduced for grid topology)
    delta: float = 0.25     # Weight for burst trend

    # Routing parameters
    max_path_length: int = 10        # Maximum hops for a path
    congestion_threshold: float = 0.7  # Threshold for proactive rerouting
    prediction_horizon: int = 3      # Steps ahead to predict
    load_balance: bool = True        # Enable load balancing
    max_alternate_paths: int = 3     # Maximum alternate paths to consider

    # Adaptive parameters
    adaptive_weights: bool = True     # Dynamically adjust weights based on traffic
    weight_update_interval: int = 100 # Steps between weight updates


@dataclass
class PathResult:
    """Result of path computation."""
    path: List[str]                    # List of nodes in the path
    total_potential: float             # Sum of potentials along path
    max_potential: float              # Maximum potential on any link
    predicted_congestion: float       # Predicted congestion at destination
    is_proactive: bool = False        # Whether this is a proactive reroute
    alternate_paths: List[List[str]] = field(default_factory=list)  # Alternate paths


@dataclass
class RoutingDecision:
    """Routing decision for a flow."""
    source: str
    destination: str
    primary_path: List[str]
    alternate_paths: List[List[str]]
    decision_reason: str  # 'normal', 'proactive', 'load_balance'
    timestamp: float = 0.0


class GPARRouter:
    """
    GPAR (Gradient-based Potential-Aware Routing) Algorithm.

    This router integrates potential-based routing with predictive congestion
    avoidance to make proactive routing decisions.

    Key Features:
    - Dynamic potential computation using real-time and predicted state
    - Proactive rerouting based on predicted congestion
    - Multi-path support for load balancing
    - Adaptive weight adjustment based on traffic patterns
    """

    def __init__(self, G: nx.Graph, config: Optional[GPARConfig] = None):
        """
        Initialize GPAR router.

        Args:
            G: Network topology graph
            config: GPAR configuration
        """
        self.G = G
        self.config = config or GPARConfig()

        # Initialize potential engine
        potential_config = PotentialConfig(
            alpha=self.config.alpha,
            beta=self.config.beta,
            gamma=self.config.gamma,
            delta=self.config.delta
        )
        self.potential_engine = PotentialEngine(G, potential_config)

        # Initialize prediction engine (will be set separately)
        self.prediction_engine: Optional[PredictionEngine] = None

        # Initialize weight learner for gradient-based optimization
        self.weight_learner: Optional[WeightLearner] = None

        # Track routing decisions
        self.routing_history: List[RoutingDecision] = []
        self.flow_paths: Dict[Tuple[str, str], List[str]] = {}

        # Statistics
        self.stats = {
            'total_routes': 0,
            'proactive_reroutes': 0,
            'load_balance_decisions': 0,
            'path_computations': 0,
            'weight_updates': 0,
        }

    def set_prediction_engine(self, engine: PredictionEngine):
        """Set the prediction engine for proactive routing."""
        self.prediction_engine = engine

    def set_weight_learner(self, learner: WeightLearner):
        """Set the weight learner for gradient-based optimization."""
        self.weight_learner = learner

    def update_network_metrics(self, metrics: NetworkMetrics):
        """
        Update network performance metrics for weight learning.

        Args:
            metrics: Current network performance metrics
        """
        if self.weight_learner:
            self.weight_learner.update_metrics(metrics)

    def perform_gradient_step(self) -> Optional[Dict]:
        """
        Perform one gradient descent step to update weights.

        This method:
        1. Computes gradients based on current network metrics
        2. Updates weights using gradient descent
        3. Applies updated weights to the potential engine

        Returns:
            Dictionary with update results, or None if no weight learner
        """
        if not self.weight_learner:
            return None

        # Compute average feature values across all links
        feature_values = self._compute_average_features()

        # Perform gradient descent step
        update = self.weight_learner.step(feature_values)

        # Update potential engine weights
        self._apply_learned_weights(update.weights)

        # Update statistics
        self.stats['weight_updates'] += 1

        return {
            'weights': update.weights.tolist(),
            'loss': update.loss,
            'gradients': update.gradients.tolist(),
            'converged': update.converged,
            'metrics': {
                'average_latency': update.metrics.average_latency,
                'congestion_ratio': update.metrics.congestion_ratio,
                'load_variance': update.metrics.load_variance,
            }
        }

    def _compute_average_features(self) -> np.ndarray:
        """
        Compute average feature values across all links.

        Returns:
            Average feature values [U, Û, C, B]
        """
        if not self.potential_engine.link_potentials:
            return np.array([0.25, 0.25, 0.25, 0.25])

        # Sum feature values across all links
        total_features = np.array([0.0, 0.0, 0.0, 0.0])
        count = 0

        for potential in self.potential_engine.link_potentials.values():
            total_features[0] += potential.current_utilization
            total_features[1] += potential.predicted_utilization
            total_features[2] += potential.centrality
            total_features[3] += potential.burst_trend
            count += 1

        # Avoid division by zero
        if count == 0:
            return np.array([0.25, 0.25, 0.25, 0.25])

        return total_features / count

    def _apply_learned_weights(self, weights: np.ndarray):
        """
        Apply learned weights to the potential engine.

        Args:
            weights: Learned weights [α, β, γ, δ]
        """
        # Update potential engine configuration
        self.potential_engine.config.alpha = weights[0]
        self.potential_engine.config.beta = weights[1]
        self.potential_engine.config.gamma = weights[2]
        self.potential_engine.config.delta = weights[3]

        # Update GPAR configuration
        self.config.alpha = weights[0]
        self.config.beta = weights[1]
        self.config.gamma = weights[2]
        self.config.delta = weights[3]

    def get_current_weights(self) -> np.ndarray:
        """
        Get current potential weights.

        Returns:
            Current weights [α, β, γ, δ]
        """
        if self.weight_learner:
            return self.weight_learner.get_weights()
        else:
            return np.array([
                self.config.alpha,
                self.config.beta,
                self.config.gamma,
                self.config.delta
            ])

    def get_training_stats(self) -> Optional[Dict]:
        """
        Get training statistics from weight learner.

        Returns:
            Dictionary with training statistics, or None if no weight learner
        """
        if not self.weight_learner:
            return None

        return self.weight_learner.get_training_stats()

    def update_link_state(self, link: Tuple[str, str], utilization: float):
        """
        Update the state of a link.

        Args:
            link: Edge tuple (u, v)
            utilization: Current link utilization (0.0 to 1.0)
        """
        # Update potential engine
        self.potential_engine.update_utilization(link, utilization)

        # Update prediction engine if available
        if self.prediction_engine:
            self.prediction_engine.add_sample(link, utilization)

            # Get predicted utilization and update potential engine
            predicted = self.prediction_engine.predict(link, self.config.prediction_horizon)
            self.potential_engine.update_predicted_utilization(link, predicted)

    def compute_potential(self, link: Tuple[str, str]) -> float:
        """
        Compute potential value for a link.

        Args:
            link: Edge tuple (u, v)

        Returns:
            Potential value (lower is better for routing)
        """
        return self.potential_engine.compute_potential(link)

    def get_all_potentials(self) -> Dict[Tuple[str, str], float]:
        """Get potential values for all links."""
        return self.potential_engine.get_all_potentials()

    def find_path(self, source: str, destination: str,
                  proactive: bool = True) -> PathResult:
        """
        Find optimal path from source to destination using potential-aware routing.

        Args:
            source: Source node
            destination: Destination node
            proactive: Whether to use proactive rerouting

        Returns:
            PathResult with optimal path and metadata
        """
        self.stats['path_computations'] += 1

        # Get current potentials
        potentials = self.get_all_potentials()

        # Check if proactive rerouting is needed
        is_proactive = False
        if proactive and self.prediction_engine:
            is_proactive = self._should_proactive_reroute(source, destination)

        # Find optimal path using Dijkstra with potential weights
        path, total_potential, max_potential = self._dijkstra_with_potentials(
            source, destination, potentials
        )

        # Get predicted congestion
        predicted_congestion = 0.0
        if self.prediction_engine and path:
            for i in range(len(path) - 1):
                link = (path[i], path[i + 1])
                pred = self.prediction_engine.predict(link, self.config.prediction_horizon)
                predicted_congestion = max(predicted_congestion, pred)

        # Find alternate paths if load balancing is enabled
        alternate_paths = []
        if self.config.load_balance:
            alternate_paths = self._find_alternate_paths(
                source, destination, potentials, exclude_path=path
            )

        return PathResult(
            path=path,
            total_potential=total_potential,
            max_potential=max_potential,
            predicted_congestion=predicted_congestion,
            is_proactive=is_proactive,
            alternate_paths=alternate_paths
        )

    def _should_proactive_reroute(self, source: str, destination: str) -> bool:
        """
        Check if proactive rerouting is needed based on predicted congestion.

        Args:
            source: Source node
            destination: Destination node

        Returns:
            True if proactive rerouting is recommended
        """
        if not self.prediction_engine:
            return False

        # Get current path
        current_path = self.flow_paths.get((source, destination))
        if not current_path:
            return False

        # Check predicted congestion on current path
        for i in range(len(current_path) - 1):
            link = (current_path[i], current_path[i + 1])
            predicted = self.prediction_engine.predict(link, self.config.prediction_horizon)

            if predicted > self.config.congestion_threshold:
                return True

        return False

    def _dijkstra_with_potentials(self, source: str, destination: str,
                                  potentials: Dict[Tuple[str, str], float]) -> Tuple[List[str], float, float]:
        """
        Find shortest path using Dijkstra with potential weights.

        Args:
            source: Source node
            destination: Destination node
            potentials: Dictionary of link potentials

        Returns:
            Tuple of (path, total_potential, max_potential)
        """
        # Initialize distances
        distances = {node: float('inf') for node in self.G.nodes()}
        distances[source] = 0.0

        # Track predecessors for path reconstruction
        predecessors = {node: None for node in self.G.nodes()}

        # Track max potential along path
        max_potentials = {node: 0.0 for node in self.G.nodes()}

        # Priority queue: (distance, node)
        pq = [(0.0, source)]
        visited = set()

        while pq:
            current_dist, current = heapq.heappop(pq)

            if current in visited:
                continue

            visited.add(current)

            if current == destination:
                break

            for neighbor in self.G.neighbors(current):
                if neighbor in visited:
                    continue

                link = (current, neighbor)
                potential = potentials.get(link, 1.0)

                new_dist = current_dist + potential
                new_max = max(max_potentials[current], potential)

                if new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    predecessors[neighbor] = current
                    max_potentials[neighbor] = new_max
                    heapq.heappush(pq, (new_dist, neighbor))

        # Reconstruct path
        path = []
        current = destination
        while current is not None:
            path.append(current)
            current = predecessors[current]

        path.reverse()

        if path[0] != source or len(path) > self.config.max_path_length:
            # No valid path found
            return [], float('inf'), 0.0

        return path, distances[destination], max_potentials[destination]

    def _find_alternate_paths(self, source: str, destination: str,
                              potentials: Dict[Tuple[str, str], float],
                              exclude_path: Optional[List[str]] = None) -> List[List[str]]:
        """
        Find alternate paths for load balancing.

        Args:
            source: Source node
            destination: Destination node
            potentials: Dictionary of link potentials
            exclude_path: Path to exclude from results

        Returns:
            List of alternate paths
        """
        if exclude_path is None:
            exclude_path = []

        # Create set of excluded edges
        excluded_edges = set()
        for i in range(len(exclude_path) - 1):
            excluded_edges.add((exclude_path[i], exclude_path[i + 1]))
            excluded_edges.add((exclude_path[i + 1], exclude_path[i]))

        # Find k-shortest paths using Yen's algorithm
        paths = self._yen_k_shortest_paths(
            source, destination, potentials,
            k=self.config.max_alternate_paths + 1,
            excluded_edges=excluded_edges
        )

        # Filter out the excluded path
        alternate_paths = []
        for path in paths:
            if path != exclude_path and len(path) <= self.config.max_path_length:
                alternate_paths.append(path)

        return alternate_paths[:self.config.max_alternate_paths]

    def _yen_k_shortest_paths(self, source: str, destination: str,
                              potentials: Dict[Tuple[str, str], float],
                              k: int, excluded_edges: Optional[Set[Tuple[str, str]]] = None) -> List[List[str]]:
        """
        Find k-shortest paths using Yen's algorithm.

        Args:
            source: Source node
            destination: Destination node
            potentials: Dictionary of link potentials
            k: Number of paths to find
            excluded_edges: Edges to exclude

        Returns:
            List of k shortest paths
        """
        if excluded_edges is None:
            excluded_edges = set()

        # Find shortest path
        shortest_path, _, _ = self._dijkstra_with_potentials(source, destination, potentials)

        if not shortest_path:
            return []

        # Initialize list of shortest paths
        A = [shortest_path]
        B = []  # Priority queue of candidate paths

        # Find k-1 more paths
        for i in range(1, k):
            # For each node in the previous shortest path
            for j in range(len(A[-1]) - 1):
                # Spur node
                spur_node = A[-1][j]

                # Root path
                root_path = A[-1][:j + 1]

                # Remove edges from previous paths
                temp_excluded = set(excluded_edges)
                for path in A:
                    if len(path) > j and path[:j + 1] == root_path:
                        temp_excluded.add((path[j], path[j + 1]))
                        temp_excluded.add((path[j + 1], path[j]))

                # Remove nodes in root path (except spur node)
                removed_nodes = set(root_path[:-1])

                # Find spur path
                spur_path, _, _ = self._dijkstra_with_potentials(
                    spur_node, destination, potentials
                )

                if not spur_path:
                    continue

                # Combine root and spur paths
                total_path = root_path[:-1] + spur_path

                # Add to candidates if not already in A
                if total_path not in A and total_path not in [p[1] for p in B]:
                    total_potential = sum(
                        potentials.get((total_path[i], total_path[i + 1]), 1.0)
                        for i in range(len(total_path) - 1)
                    )
                    heapq.heappush(B, (total_potential, total_path))

            if not B:
                break

            # Get next shortest path
            _, next_path = heapq.heappop(B)
            A.append(next_path)

        return A

    def route_flow(self, source: str, destination: str,
                   proactive: bool = True) -> RoutingDecision:
        """
        Make a routing decision for a flow.

        Args:
            source: Source node
            destination: Destination node
            proactive: Whether to use proactive rerouting

        Returns:
            RoutingDecision with primary and alternate paths
        """
        import time

        # Find optimal path
        result = self.find_path(source, destination, proactive)

        # Determine decision reason
        if result.is_proactive:
            reason = 'proactive'
            self.stats['proactive_reroutes'] += 1
        elif len(result.alternate_paths) > 0:
            reason = 'load_balance'
            self.stats['load_balance_decisions'] += 1
        else:
            reason = 'normal'

        # Create routing decision
        decision = RoutingDecision(
            source=source,
            destination=destination,
            primary_path=result.path,
            alternate_paths=result.alternate_paths,
            decision_reason=reason,
            timestamp=time.time()
        )

        # Update flow paths
        self.flow_paths[(source, destination)] = result.path

        # Track routing history
        self.routing_history.append(decision)
        self.stats['total_routes'] += 1

        return decision

    def get_link_info(self, link: Tuple[str, str]) -> Optional[LinkPotential]:
        """Get detailed information about a link's potential."""
        return self.potential_engine.get_link_info(link)

    def get_stats(self) -> Dict:
        """Get routing statistics."""
        return self.stats.copy()

    def reset(self):
        """Reset router state."""
        self.routing_history.clear()
        self.flow_paths.clear()
        self.stats = {
            'total_routes': 0,
            'proactive_reroutes': 0,
            'load_balance_decisions': 0,
            'path_computations': 0,
            'weight_updates': 0,
        }
        if self.weight_learner:
            self.weight_learner.reset()
