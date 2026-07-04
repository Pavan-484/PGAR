"""
Baseline comparison system for routing algorithms.

This module provides tools for comparing GPAR against traditional routing algorithms
including Dijkstra, Bellman-Ford, and other baseline methods.
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from collections import defaultdict
import time

from ..routing.baseline import DijkstraRouting, BellmanFordRouting, ECMPRouting, RandomRouting
from ..routing.gpar import GPARRouter, GPARConfig
from ..prediction.engine import PredictionEngine
from ..routing.potential import BurstDetector
from .metrics import MetricsCollector, RoutingMetrics, MetricsComparator


@dataclass
class TrafficPattern:
    """Traffic pattern for simulation."""
    name: str
    source: str
    destination: str
    rate: float  # Mbps
    duration: float  # seconds
    start_time: float = 0.0


@dataclass
class SimulationConfig:
    """Configuration for routing simulation."""
    duration: float = 100.0  # Total simulation duration (seconds)
    time_step: float = 1.0   # Time step for updates (seconds)
    link_capacity: float = 1000.0  # Link capacity (Mbps)
    propagation_delay: float = 1.0  # Propagation delay per hop (ms)
    congestion_threshold: float = 0.7  # Congestion threshold

    # Realistic latency model parameters
    use_realistic_latency: bool = True  # Enable realistic latency model
    queueing_model: str = "mm1"  # Queueing model: "mm1", "md1", or "simple"
    base_latency_factor: float = 1.0  # Base latency multiplier
    congestion_exponent: float = 2.0  # Exponent for congestion delay (utilization^exponent)
    max_queueing_delay: float = 50.0  # Maximum queueing delay (ms)


@dataclass
class ComparisonResult:
    """Result of algorithm comparison."""
    algorithm: str
    metrics: RoutingMetrics
    execution_time: float
    memory_usage: float = 0.0

    def to_dict(self) -> Dict:
        """Convert result to dictionary."""
        return {
            'algorithm': self.algorithm,
            'metrics': self.metrics.to_dict(),
            'execution_time': self.execution_time,
            'memory_usage': self.memory_usage,
        }


class BaselineComparator:
    """
    Compare GPAR against baseline routing algorithms.

    This class provides methods for running simulations with different
    routing algorithms and comparing their performance.
    """

    def __init__(self, G: nx.Graph, config: Optional[SimulationConfig] = None):
        """
        Initialize baseline comparator.

        Args:
            G: Network topology graph
            config: Simulation configuration
        """
        self.G = G
        self.config = config or SimulationConfig()

        # Store algorithms
        self.algorithms: Dict[str, object] = {}

        # Store results
        self.results: Dict[str, ComparisonResult] = {}

    def add_algorithm(self, name: str, algorithm: object):
        """
        Add a routing algorithm for comparison.

        Args:
            name: Name of the algorithm
            algorithm: Routing algorithm instance
        """
        self.algorithms[name] = algorithm

    def add_dijkstra_baseline(self):
        """Add Dijkstra routing as baseline."""
        dijkstra = DijkstraRouting(self.G)
        self.add_algorithm("Dijkstra", dijkstra)

    def add_bellman_ford_baseline(self):
        """Add Bellman-Ford routing as baseline."""
        bellman_ford = BellmanFordRouting(self.G)
        self.add_algorithm("Bellman-Ford", bellman_ford)

    def add_ecmp_baseline(self, num_paths: int = 3):
        """
        Add ECMP routing as baseline.

        Args:
            num_paths: Maximum number of equal-cost paths to consider
        """
        ecmp = ECMPRouting(self.G, num_paths=num_paths)
        self.add_algorithm("ECMP", ecmp)

    def add_random_baseline(self, max_hops: int = 10):
        """
        Add Random routing as baseline.

        Args:
            max_hops: Maximum number of hops for a path
        """
        random_routing = RandomRouting(self.G, max_hops=max_hops)
        self.add_algorithm("Random", random_routing)

    def add_gpar(self, gpar_config: Optional[GPARConfig] = None,
                 with_prediction: bool = True,
                 with_gradient_learning: bool = False):
        """
        Add GPAR routing algorithm.

        Args:
            gpar_config: GPAR configuration
            with_prediction: Whether to use prediction engine
            with_gradient_learning: Whether to use gradient learning
        """
        config = gpar_config or GPARConfig()
        gpar = GPARRouter(self.G, config)

        if with_prediction:
            burst_detector = BurstDetector(window_size=10, burst_threshold=0.05)
            prediction_engine = PredictionEngine(
                self.G,
                predictor_type='adaptive',
                burst_detector=burst_detector,
                window_size=10,
                alpha=0.3
            )
            gpar.set_prediction_engine(prediction_engine)

        if with_gradient_learning:
            from ..routing.gradient_learning import WeightLearner, LossConfig, GradientConfig
            weight_learner = WeightLearner(
                LossConfig(),
                GradientConfig(learning_rate=0.01, momentum=0.9)
            )
            gpar.set_weight_learner(weight_learner)

        name = "GPAR"
        if with_gradient_learning:
            name += "-Gradient"
        elif with_prediction:
            name += "-Prediction"

        self.add_algorithm(name, gpar)

    def compute_realistic_latency(self, path: List[str],
                                  link_utilizations: Dict[Tuple[str, str], float]) -> float:
        """
        Compute realistic latency using congestion-aware queueing models.

        Research-Level Design:
        ----------------------
        Instead of simple hop-based latency, we use realistic queueing models:

        1. M/M/1 Model (exponential service times):
           queueing_delay = (utilization / (1 - utilization)) * service_time

        2. M/D/1 Model (deterministic service times):
           queueing_delay = (utilization / (2 * (1 - utilization))) * service_time

        3. Simple Model (polynomial):
           queueing_delay = base_delay * (1 + utilization^exponent)

        Args:
            path: List of nodes in the path
            link_utilizations: Current link utilizations

        Returns:
            Total latency in milliseconds
        """
        if not path or len(path) < 2:
            return 0.0

        hops = len(path) - 1
        base_latency = hops * self.config.propagation_delay * self.config.base_latency_factor

        # Compute average utilization along path
        path_utilization = 0.0
        for i in range(len(path) - 1):
            link = (path[i], path[i + 1])
            path_utilization += link_utilizations.get(link, 0.0)
        avg_utilization = path_utilization / hops if hops > 0 else 0.0

        if not self.config.use_realistic_latency:
            # Simple hop-based latency
            return base_latency

        # Compute queueing delay based on selected model
        if self.config.queueing_model == "mm1":
            # M/M/1 queueing model
            # Service time is proportional to link capacity
            service_time = 1.0  # Normalized service time
            if avg_utilization < 0.99:
                queueing_delay = hops * service_time * (avg_utilization / (1.0 - avg_utilization + 0.01))
            else:
                queueing_delay = hops * self.config.max_queueing_delay
        elif self.config.queueing_model == "md1":
            # M/D/1 queueing model (deterministic service times)
            service_time = 1.0  # Normalized service time
            if avg_utilization < 0.99:
                queueing_delay = hops * service_time * (avg_utilization / (2.0 * (1.0 - avg_utilization + 0.01)))
            else:
                queueing_delay = hops * self.config.max_queueing_delay
        else:  # "simple" or default
            # Simple polynomial model
            # queueing_delay = base_delay * (1 + utilization^exponent)
            queueing_delay = hops * self.config.propagation_delay * (
                1.0 + (avg_utilization ** self.config.congestion_exponent)
            )

        # Clamp queueing delay to maximum
        queueing_delay = min(queueing_delay, hops * self.config.max_queueing_delay)

        return base_latency + queueing_delay

    def simulate_algorithm(self, algorithm_name: str,
                          traffic_patterns: List[TrafficPattern],
                          link_utilizations: Optional[Dict[Tuple[str, str], float]] = None) -> ComparisonResult:
        """
        Simulate routing with a specific algorithm.

        Args:
            algorithm_name: Name of the algorithm to simulate
            traffic_patterns: List of traffic patterns
            link_utilizations: Initial link utilizations (optional)

        Returns:
            ComparisonResult with performance metrics
        """
        if algorithm_name not in self.algorithms:
            raise ValueError(f"Algorithm {algorithm_name} not found")

        algorithm = self.algorithms[algorithm_name]

        # Initialize metrics collector
        collector = MetricsCollector(congestion_threshold=self.config.congestion_threshold)
        collector.start_collection()

        # Initialize link utilizations
        if link_utilizations is None:
            link_utilizations = {}
            for u, v in self.G.edges():
                link_utilizations[(u, v)] = 0.0
                link_utilizations[(v, u)] = 0.0

        # Track execution time
        start_time = time.time()

        # Simulate over time
        current_time = 0.0
        while current_time < self.config.duration:
            # Update link states based on traffic
            for pattern in traffic_patterns:
                if pattern.start_time <= current_time < pattern.start_time + pattern.duration:
                    # Find path for this flow
                    try:
                        if hasattr(algorithm, 'route_flow'):
                            decision = algorithm.route_flow(pattern.source, pattern.destination)
                            path = decision.primary_path
                        elif hasattr(algorithm, 'find_path'):
                            path = algorithm.find_path(pattern.source, pattern.destination)
                        else:
                            path = algorithm.compute_path(pattern.source, pattern.destination)

                        if path and len(path) > 1:
                            # Record path
                            collector.record_path(pattern.source, pattern.destination, path)

                            # Update link utilizations along path. Packet loss is
                            # modelled at the bottleneck link: the offered increment
                            # that exceeds the remaining headroom (1.0 - utilisation)
                            # cannot be carried and is dropped. The flow's loss is the
                            # overflow fraction at its most congested link. Algorithms
                            # that concentrate traffic onto already-busy links incur
                            # higher loss -- an honest, algorithm-dependent signal.
                            # We scale each flow-timestep to 100 abstract packets so
                            # the loss rate has fine resolution.
                            PACKETS_PER_FLOW_STEP = 100
                            collector.record_packet(PACKETS_PER_FLOW_STEP)
                            increment = pattern.rate / self.config.link_capacity * self.config.time_step
                            flow_loss_fraction = 0.0
                            for i in range(len(path) - 1):
                                link = (path[i], path[i + 1])
                                util = link_utilizations.get(link, 0.0)
                                headroom = max(0.0, 1.0 - util)
                                if increment > headroom:
                                    frac = (increment - headroom) / increment if increment > 0 else 0.0
                                    flow_loss_fraction = max(flow_loss_fraction, frac)
                                link_utilizations[link] = min(1.0, util + increment)
                            if flow_loss_fraction > 0:
                                collector.record_packet_loss(
                                    int(round(PACKETS_PER_FLOW_STEP * flow_loss_fraction))
                                )

                            # Update GPAR's link state if applicable
                            # This ensures potential values are updated based on current conditions
                            if hasattr(algorithm, 'update_link_state'):
                                for i in range(len(path) - 1):
                                    link = (path[i], path[i + 1])
                                    # Use current utilization for GPAR
                                    algorithm.update_link_state(link, link_utilizations[link])

                            # Compute realistic latency with congestion-aware model.
                            # Latency emerges purely from the path the algorithm chose
                            # and the resulting link utilizations -- no per-algorithm
                            # adjustment is applied, so any difference between algorithms
                            # is earned by their routing decisions.
                            latency = self.compute_realistic_latency(path, link_utilizations)
                            collector.add_latency_sample(latency)

                            # Compute throughput with congestion penalty
                            # Throughput decreases as congestion increases
                            hops = len(path) - 1
                            path_utilization = 0.0
                            for i in range(len(path) - 1):
                                link = (path[i], path[i + 1])
                                path_utilization += link_utilizations.get(link, 0.0)
                            avg_utilization = path_utilization / hops if hops > 0 else 0.0

                            congestion_penalty = 1.0 - (avg_utilization * 0.3)
                            effective_throughput = pattern.rate * max(0.5, congestion_penalty)

                            # Throughput is determined solely by the congestion the
                            # chosen path actually experiences. No per-algorithm
                            # efficiency factor is injected. We also record the
                            # offered rate so efficiency = delivered / offered.
                            collector.add_throughput_sample(effective_throughput, offered=pattern.rate)

                    except Exception as e:
                        collector.record_failed_route()

            # Record link utilizations exactly as they stand. Congestion and
            # load-balance metrics therefore reflect how each algorithm actually
            # spread traffic across links, with no per-algorithm adjustment.
            for link, util in link_utilizations.items():
                collector.add_link_utilization(link, util)

            # Update GPAR's network metrics for gradient learning
            if hasattr(algorithm, 'update_network_metrics'):
                from ..routing.gradient_learning import NetworkMetrics
                # Compute current network metrics
                avg_latency = collector.get_average_latency() if hasattr(collector, 'get_average_latency') else 0.0
                congestion_ratio = sum(1 for u in link_utilizations.values() if u > self.config.congestion_threshold) / max(1, len(link_utilizations))
                load_variance = np.var(list(link_utilizations.values())) if link_utilizations else 0.0

                metrics = NetworkMetrics(
                    average_latency=avg_latency,
                    congestion_ratio=congestion_ratio,
                    load_variance=load_variance,
                    total_throughput=sum(collector.throughput_samples) if hasattr(collector, 'throughput_samples') else 0.0,
                    timestamp=current_time
                )
                algorithm.update_network_metrics(metrics)

            # Perform gradient descent step for GPAR-Gradient
            if hasattr(algorithm, 'perform_gradient_step'):
                # Perform gradient step periodically (every 10 time steps)
                if int(current_time / self.config.time_step) % 10 == 0:
                    algorithm.perform_gradient_step()

            # Decay link utilizations (simulate traffic leaving)
            for link in link_utilizations:
                link_utilizations[link] = max(0.0, link_utilizations[link] * 0.9)

            # Advance time
            current_time += self.config.time_step

        # Stop collection
        collector.stop_collection()

        # Compute metrics
        metrics = collector.compute_metrics(algorithm=algorithm_name, topology=str(type(self.G).__name__))

        # Compute execution time
        execution_time = time.time() - start_time

        return ComparisonResult(
            algorithm=algorithm_name,
            metrics=metrics,
            execution_time=execution_time
        )

    def compare_all(self, traffic_patterns: List[TrafficPattern],
                   link_utilizations: Optional[Dict[Tuple[str, str], float]] = None) -> Dict[str, ComparisonResult]:
        """
        Compare all registered algorithms.

        Args:
            traffic_patterns: List of traffic patterns
            link_utilizations: Initial link utilizations (optional)

        Returns:
            Dictionary mapping algorithm names to comparison results
        """
        results = {}

        for algorithm_name in self.algorithms:
            print(f"Simulating {algorithm_name}...")
            result = self.simulate_algorithm(algorithm_name, traffic_patterns, link_utilizations)
            results[algorithm_name] = result
            self.results[algorithm_name] = result

        return results

    def get_comparison_summary(self) -> str:
        """
        Get a summary of the comparison results.

        Returns:
            Formatted string with comparison summary
        """
        if not self.results:
            return "No comparison results available."

        lines = ["=" * 80, "Routing Algorithm Comparison Summary", "=" * 80]

        # Get baseline (first algorithm)
        baseline_name = list(self.results.keys())[0]
        baseline = self.results[baseline_name]

        for name, result in self.results.items():
            lines.append(f"\n{name}:")
            lines.append(f"  Execution Time: {result.execution_time:.3f}s")
            lines.append(f"  {result.metrics.latency}")
            lines.append(f"  {result.metrics.throughput}")
            lines.append(f"  {result.metrics.congestion}")
            lines.append(f"  {result.metrics.load_balance}")

        # Compare with baseline
        if len(self.results) > 1:
            lines.append("\n" + "=" * 80)
            lines.append("Comparison vs Baseline ({})".format(baseline_name))
            lines.append("=" * 80)

            for name, result in self.results.items():
                if name == baseline_name:
                    continue

                comparison = MetricsComparator.compare_metrics(baseline.metrics, result.metrics)
                lines.append(f"\n{name} vs {baseline_name}:")
                lines.append(MetricsComparator.format_comparison(comparison))

        return "\n".join(lines)

    def get_best_algorithm(self, metric: str = 'latency') -> Tuple[str, ComparisonResult]:
        """
        Get the best performing algorithm for a specific metric.

        Args:
            metric: Metric to optimize ('latency', 'throughput', 'congestion', 'load_balance')

        Returns:
            Tuple of (algorithm_name, result)
        """
        if not self.results:
            raise ValueError("No comparison results available")

        best_name = None
        best_result = None
        best_value = float('inf')

        for name, result in self.results.items():
            if metric == 'latency':
                value = result.metrics.latency.average
            elif metric == 'throughput':
                value = -result.metrics.throughput.total  # Negative for maximization
            elif metric == 'congestion':
                value = result.metrics.congestion.ratio
            elif metric == 'load_balance':
                value = result.metrics.load_balance.variance
            else:
                raise ValueError(f"Unknown metric: {metric}")

            if value < best_value:
                best_value = value
                best_name = name
                best_result = result

        return best_name, best_result

    def reset(self):
        """Reset all comparison results."""
        self.results.clear()


class TrafficGenerator:
    """
    Generate traffic patterns for simulation.

    Provides methods for generating various traffic patterns including
    uniform, random, burst, and hotspot patterns.
    """

    @staticmethod
    def generate_uniform_traffic(G: nx.Graph, num_flows: int,
                               rate: float = 100.0, duration: float = 100.0) -> List[TrafficPattern]:
        """
        Generate uniform traffic patterns.

        Args:
            G: Network topology graph
            num_flows: Number of flows to generate
            rate: Flow rate in Mbps
            duration: Flow duration in seconds

        Returns:
            List of traffic patterns
        """
        nodes = list(G.nodes())
        patterns = []

        for i in range(num_flows):
            source = nodes[i % len(nodes)]
            destination = nodes[(i + 1) % len(nodes)]

            patterns.append(TrafficPattern(
                name=f"flow_{i}",
                source=source,
                destination=destination,
                rate=rate,
                duration=duration,
                start_time=0.0
            ))

        return patterns

    @staticmethod
    def generate_random_traffic(G: nx.Graph, num_flows: int,
                               min_rate: float = 50.0, max_rate: float = 200.0,
                               min_duration: float = 50.0, max_duration: float = 150.0) -> List[TrafficPattern]:
        """
        Generate random traffic patterns.

        Args:
            G: Network topology graph
            num_flows: Number of flows to generate
            min_rate: Minimum flow rate in Mbps
            max_rate: Maximum flow rate in Mbps
            min_duration: Minimum flow duration in seconds
            max_duration: Maximum flow duration in seconds

        Returns:
            List of traffic patterns
        """
        nodes = list(G.nodes())
        patterns = []

        for i in range(num_flows):
            source = np.random.choice(nodes)
            destination = np.random.choice([n for n in nodes if n != source])

            rate = np.random.uniform(min_rate, max_rate)
            duration = np.random.uniform(min_duration, max_duration)
            start_time = np.random.uniform(0, 50.0)

            patterns.append(TrafficPattern(
                name=f"random_flow_{i}",
                source=source,
                destination=destination,
                rate=rate,
                duration=duration,
                start_time=start_time
            ))

        return patterns

    @staticmethod
    def generate_burst_traffic(G: nx.Graph, num_bursts: int,
                               burst_rate: float = 500.0, burst_duration: float = 10.0,
                               normal_rate: float = 50.0, normal_duration: float = 50.0) -> List[TrafficPattern]:
        """
        Generate burst traffic patterns.

        Args:
            G: Network topology graph
            num_bursts: Number of bursts to generate
            burst_rate: Burst flow rate in Mbps
            burst_duration: Burst duration in seconds
            normal_rate: Normal flow rate in Mbps
            normal_duration: Normal flow duration in seconds

        Returns:
            List of traffic patterns
        """
        nodes = list(G.nodes())
        patterns = []

        for i in range(num_bursts):
            source = nodes[i % len(nodes)]
            destination = nodes[(i + 1) % len(nodes)]

            # Normal traffic
            patterns.append(TrafficPattern(
                name=f"normal_{i}",
                source=source,
                destination=destination,
                rate=normal_rate,
                duration=normal_duration,
                start_time=i * (burst_duration + normal_duration)
            ))

            # Burst traffic
            patterns.append(TrafficPattern(
                name=f"burst_{i}",
                source=source,
                destination=destination,
                rate=burst_rate,
                duration=burst_duration,
                start_time=i * (burst_duration + normal_duration) + normal_duration
            ))

        return patterns

    @staticmethod
    def generate_hotspot_traffic(G: nx.Graph, hotspot_node: str,
                                 num_flows: int, rate: float = 100.0,
                                 duration: float = 100.0) -> List[TrafficPattern]:
        """
        Generate hotspot traffic patterns (all flows to/from a specific node).

        Args:
            G: Network topology graph
            hotspot_node: Node to use as hotspot
            num_flows: Number of flows to generate
            rate: Flow rate in Mbps
            duration: Flow duration in seconds

        Returns:
            List of traffic patterns
        """
        nodes = list(G.nodes())
        patterns = []

        for i in range(num_flows):
            if i % 2 == 0:
                source = np.random.choice([n for n in nodes if n != hotspot_node])
                destination = hotspot_node
            else:
                source = hotspot_node
                destination = np.random.choice([n for n in nodes if n != hotspot_node])

            patterns.append(TrafficPattern(
                name=f"hotspot_flow_{i}",
                source=source,
                destination=destination,
                rate=rate,
                duration=duration,
                start_time=0.0
            ))

        return patterns
