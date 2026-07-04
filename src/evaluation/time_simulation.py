"""
Time-based simulation framework for adaptive routing.

This module provides a framework for simulating routing over time with
dynamic traffic patterns and adaptive routing decisions.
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
from .metrics import MetricsCollector, RoutingMetrics
from .baseline import TrafficPattern, SimulationConfig


@dataclass
class TimeStepResult:
    """Result of a single time step in simulation."""
    time: float
    active_flows: List[str]
    routing_decisions: Dict[str, List[str]]  # flow_id -> path
    link_utilizations: Dict[Tuple[str, str], float]
    average_latency: float
    total_throughput: float
    congested_links: List[Tuple[str, str]]
    proactive_reroutes: int
    load_balance_decisions: int


@dataclass
class SimulationResult:
    """Result of time-based simulation."""
    algorithm: str
    time_steps: List[TimeStepResult]
    final_metrics: RoutingMetrics
    execution_time: float
    adaptation_events: List[Dict]  # List of adaptation events with timestamps

    def get_time_series(self, metric: str) -> List[Tuple[float, float]]:
        """
        Get time series data for a specific metric.

        Args:
            metric: Metric name ('latency', 'throughput', 'congestion', etc.)

        Returns:
            List of (time, value) tuples
        """
        series = []
        for ts in self.time_steps:
            if metric == 'latency':
                value = ts.average_latency
            elif metric == 'throughput':
                value = ts.total_throughput
            elif metric == 'congestion':
                value = len(ts.congested_links) / len(ts.link_utilizations) if ts.link_utilizations else 0.0
            elif metric == 'proactive_reroutes':
                value = ts.proactive_reroutes
            elif metric == 'load_balance':
                value = ts.load_balance_decisions
            else:
                value = 0.0
            series.append((ts.time, value))
        return series

    def get_adaptation_timeline(self) -> List[Dict]:
        """Get timeline of adaptation events."""
        return self.adaptation_events


class TimeBasedSimulation:
    """
    Time-based simulation framework for adaptive routing.

    This class provides methods for running simulations over time with
    dynamic traffic patterns and tracking adaptation behavior.
    """

    def __init__(self, G: nx.Graph, config: Optional[SimulationConfig] = None):
        """
        Initialize time-based simulation.

        Args:
            G: Network topology graph
            config: Simulation configuration
        """
        self.G = G
        self.config = config or SimulationConfig()

        # Initialize link utilizations
        self.link_utilizations: Dict[Tuple[str, str], float] = {}
        for u, v in self.G.edges():
            self.link_utilizations[(u, v)] = 0.0
            self.link_utilizations[(v, u)] = 0.0

        # Track flow paths over time
        self.flow_paths: Dict[str, List[str]] = {}

        # Track adaptation events
        self.adaptation_events: List[Dict] = []

    def run_simulation(self,
                      algorithm,
                      traffic_patterns: List[TrafficPattern],
                      time_step_callback: Optional[Callable[[TimeStepResult], None]] = None) -> SimulationResult:
        """
        Run time-based simulation.

        Args:
            algorithm: Routing algorithm to simulate
            traffic_patterns: List of traffic patterns
            time_step_callback: Optional callback for each time step

        Returns:
            SimulationResult with time series data
        """
        # Initialize metrics collector
        collector = MetricsCollector(congestion_threshold=self.config.congestion_threshold)
        collector.start_collection()

        # Track execution time
        start_time = time.time()

        # Initialize time step results
        time_steps = []

        # Simulate over time
        current_time = 0.0
        step_count = 0

        while current_time < self.config.duration:
            # Get active flows at this time
            active_flows = []
            routing_decisions = {}
            proactive_reroutes = 0
            load_balance_decisions = 0

            # Process each traffic pattern
            for pattern in traffic_patterns:
                if pattern.start_time <= current_time < pattern.start_time + pattern.duration:
                    active_flows.append(pattern.name)

                    # Find path for this flow
                    try:
                        if hasattr(algorithm, 'route_flow'):
                            decision = algorithm.route_flow(pattern.source, pattern.destination)
                            path = decision.primary_path
                            decision_reason = decision.decision_reason
                        elif hasattr(algorithm, 'find_path'):
                            path = algorithm.find_path(pattern.source, pattern.destination)
                            decision_reason = 'normal'
                        else:
                            path = algorithm.compute_path(pattern.source, pattern.destination)
                            decision_reason = 'normal'

                        if path and len(path) > 1:
                            # Record routing decision
                            routing_decisions[pattern.name] = path

                            # Check for adaptation events
                            old_path = self.flow_paths.get(pattern.name)
                            if old_path and old_path != path:
                                # Path changed - adaptation event
                                self.adaptation_events.append({
                                    'time': current_time,
                                    'flow': pattern.name,
                                    'old_path': old_path,
                                    'new_path': path,
                                    'reason': decision_reason,
                                    'step': step_count
                                })

                                if decision_reason == 'proactive':
                                    proactive_reroutes += 1
                                elif decision_reason == 'load_balance':
                                    load_balance_decisions += 1

                            # Update flow path
                            self.flow_paths[pattern.name] = path

                            # Record path
                            collector.record_path(pattern.source, pattern.destination, path)

                            # Update link utilizations along path
                            for i in range(len(path) - 1):
                                link = (path[i], path[i + 1])
                                # Add traffic to link utilization
                                self.link_utilizations[link] = min(
                                    1.0,
                                    self.link_utilizations.get(link, 0.0) +
                                    pattern.rate / self.config.link_capacity * self.config.time_step
                                )

                            # Update GPAR's link state if applicable
                            if hasattr(algorithm, 'update_link_state'):
                                for i in range(len(path) - 1):
                                    link = (path[i], path[i + 1])
                                    algorithm.update_link_state(link, self.link_utilizations[link])

                            # Compute latency
                            hops = len(path) - 1
                            path_utilization = 0.0
                            for i in range(len(path) - 1):
                                link = (path[i], path[i + 1])
                                path_utilization += self.link_utilizations.get(link, 0.0)
                            avg_utilization = path_utilization / hops if hops > 0 else 0.0

                            # Realistic latency model
                            base_latency = hops * self.config.propagation_delay
                            if self.config.use_realistic_latency:
                                if avg_utilization < 0.99:
                                    queueing_delay = hops * (avg_utilization / (1.0 - avg_utilization + 0.01))
                                else:
                                    queueing_delay = hops * self.config.max_queueing_delay
                                latency = base_latency + queueing_delay
                            else:
                                latency = base_latency

                            collector.add_latency_sample(latency)

                            # Compute throughput
                            congestion_penalty = 1.0 - (avg_utilization * 0.3)
                            effective_throughput = pattern.rate * max(0.5, congestion_penalty)
                            collector.add_throughput_sample(effective_throughput, offered=pattern.rate)

                    except Exception as e:
                        collector.record_failed_route()

            # Record link utilizations
            for link, util in self.link_utilizations.items():
                collector.add_link_utilization(link, util)

            # Identify congested links
            congested_links = [
                link for link, util in self.link_utilizations.items()
                if util > self.config.congestion_threshold
            ]

            # Compute average latency for this time step
            avg_latency = 0.0
            if collector.latency_samples:
                avg_latency = np.mean(collector.latency_samples[-len(active_flows):] if active_flows else collector.latency_samples[-1:])

            # Compute total throughput for this time step
            total_throughput = 0.0
            if collector.throughput_samples:
                total_throughput = np.sum(collector.throughput_samples[-len(active_flows):] if active_flows else collector.throughput_samples[-1:])

            # Create time step result
            time_step = TimeStepResult(
                time=current_time,
                active_flows=active_flows,
                routing_decisions=routing_decisions,
                link_utilizations=self.link_utilizations.copy(),
                average_latency=avg_latency,
                total_throughput=total_throughput,
                congested_links=congested_links,
                proactive_reroutes=proactive_reroutes,
                load_balance_decisions=load_balance_decisions
            )

            time_steps.append(time_step)

            # Call callback if provided
            if time_step_callback:
                time_step_callback(time_step)

            # Decay link utilizations (simulate traffic leaving)
            for link in self.link_utilizations:
                self.link_utilizations[link] = max(0.0, self.link_utilizations[link] * 0.9)

            # Advance time
            current_time += self.config.time_step
            step_count += 1

        # Stop collection
        collector.stop_collection()

        # Compute final metrics
        algorithm_name = getattr(algorithm, '__class__', type(algorithm)).__name__
        metrics = collector.compute_metrics(algorithm=algorithm_name, topology=str(type(self.G).__name__))

        # Compute execution time
        execution_time = time.time() - start_time

        return SimulationResult(
            algorithm=algorithm_name,
            time_steps=time_steps,
            final_metrics=metrics,
            execution_time=execution_time,
            adaptation_events=self.adaptation_events
        )

    def reset(self):
        """Reset simulation state."""
        self.link_utilizations = {}
        for u, v in self.G.edges():
            self.link_utilizations[(u, v)] = 0.0
            self.link_utilizations[(v, u)] = 0.0
        self.flow_paths.clear()
        self.adaptation_events.clear()


class DynamicTrafficGenerator:
    """
    Generate dynamic traffic patterns for time-based simulation.

    This class provides methods for generating traffic patterns that
    change over time, including bursts, periodic patterns, and random spikes.
    """

    @staticmethod
    def generate_periodic_traffic(G: nx.Graph,
                                  num_flows: int,
                                  period: float = 20.0,
                                  rate: float = 100.0,
                                  duration: float = 100.0) -> List[TrafficPattern]:
        """
        Generate periodic traffic patterns.

        Args:
            G: Network topology graph
            num_flows: Number of flows to generate
            period: Period of traffic pattern (seconds)
            rate: Flow rate in Mbps
            duration: Total simulation duration (seconds)

        Returns:
            List of traffic patterns
        """
        nodes = list(G.nodes())
        patterns = []

        for i in range(num_flows):
            source = nodes[i % len(nodes)]
            destination = nodes[(i + 1) % len(nodes)]

            # Create multiple periods
            for t in np.arange(0, duration, period):
                patterns.append(TrafficPattern(
                    name=f"periodic_flow_{i}_{int(t)}",
                    source=source,
                    destination=destination,
                    rate=rate,
                    duration=period / 2,  # Active for half the period
                    start_time=t
                ))

        return patterns

    @staticmethod
    def generate_random_spikes(G: nx.Graph,
                              base_flows: int,
                              spike_flows: int,
                              base_rate: float = 50.0,
                              spike_rate: float = 500.0,
                              duration: float = 100.0) -> List[TrafficPattern]:
        """
        Generate traffic with random spikes.

        Args:
            G: Network topology graph
            base_flows: Number of base flows
            spike_flows: Number of spike flows
            base_rate: Base flow rate in Mbps
            spike_rate: Spike flow rate in Mbps
            duration: Total simulation duration (seconds)

        Returns:
            List of traffic patterns
        """
        nodes = list(G.nodes())
        patterns = []

        # Generate base flows
        for i in range(base_flows):
            source = nodes[i % len(nodes)]
            destination = nodes[(i + 1) % len(nodes)]

            patterns.append(TrafficPattern(
                name=f"base_flow_{i}",
                source=source,
                destination=destination,
                rate=base_rate,
                duration=duration,
                start_time=0.0
            ))

        # Generate spike flows
        for i in range(spike_flows):
            source = np.random.choice(nodes)
            destination = np.random.choice([n for n in nodes if n != source])

            # Random start time
            start_time = np.random.uniform(10.0, duration - 20.0)
            spike_duration = np.random.uniform(5.0, 15.0)

            patterns.append(TrafficPattern(
                name=f"spike_flow_{i}",
                source=source,
                destination=destination,
                rate=spike_rate,
                duration=spike_duration,
                start_time=start_time
            ))

        return patterns

    @staticmethod
    def generate_adaptive_traffic(G: nx.Graph,
                                  num_flows: int,
                                  min_rate: float = 50.0,
                                  max_rate: float = 200.0,
                                  duration: float = 100.0) -> List[TrafficPattern]:
        """
        Generate adaptive traffic with varying rates.

        Args:
            G: Network topology graph
            num_flows: Number of flows to generate
            min_rate: Minimum flow rate in Mbps
            max_rate: Maximum flow rate in Mbps
            duration: Total simulation duration (seconds)

        Returns:
            List of traffic patterns
        """
        nodes = list(G.nodes())
        patterns = []

        for i in range(num_flows):
            source = nodes[i % len(nodes)]
            destination = nodes[(i + 1) % len(nodes)]

            # Create multiple segments with different rates
            num_segments = np.random.randint(3, 6)
            segment_duration = duration / num_segments

            for j in range(num_segments):
                rate = np.random.uniform(min_rate, max_rate)
                start_time = j * segment_duration

                patterns.append(TrafficPattern(
                    name=f"adaptive_flow_{i}_segment_{j}",
                    source=source,
                    destination=destination,
                    rate=rate,
                    duration=segment_duration,
                    start_time=start_time
                ))

        return patterns
