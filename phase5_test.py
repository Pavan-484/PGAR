"""
Comprehensive tests for Phase 5: Evaluation and Comparison.

Tests cover:
- Metrics collection and computation
- Baseline comparison system
- Traffic generation
- Visualization tools
- Performance benchmarking
"""

import pytest
import numpy as np
import networkx as nx
from src.evaluation.metrics import (
    LatencyMetrics, ThroughputMetrics, CongestionMetrics,
    LoadBalanceMetrics, ReliabilityMetrics, RoutingMetrics,
    MetricsCollector, MetricsComparator
)
from src.evaluation.baseline import (
    BaselineComparator, TrafficGenerator, TrafficPattern,
    SimulationConfig, ComparisonResult
)
from src.evaluation.visualization import RoutingVisualizer
from src.topologies import TopologyGenerator


class TestLatencyMetrics:
    """Test suite for LatencyMetrics."""

    def test_latency_metrics_creation(self):
        """Test creating latency metrics."""
        metrics = LatencyMetrics(
            average=10.0,
            min=5.0,
            max=20.0,
            median=9.5,
            p95=18.0,
            p99=19.5,
            std_dev=3.0,
            samples=100
        )

        assert metrics.average == 10.0
        assert metrics.min == 5.0
        assert metrics.max == 20.0
        assert metrics.median == 9.5
        assert metrics.p95 == 18.0
        assert metrics.p99 == 19.5
        assert metrics.std_dev == 3.0
        assert metrics.samples == 100

    def test_latency_metrics_defaults(self):
        """Test default latency metrics."""
        metrics = LatencyMetrics()

        assert metrics.average == 0.0
        assert metrics.min == 0.0
        assert metrics.max == 0.0
        assert metrics.samples == 0

    def test_latency_metrics_str(self):
        """Test string representation of latency metrics."""
        metrics = LatencyMetrics(average=10.0, min=5.0, max=20.0, p95=18.0)
        str_repr = str(metrics)

        assert "10.000ms" in str_repr
        assert "5.000ms" in str_repr
        assert "20.000ms" in str_repr
        assert "18.000ms" in str_repr


class TestThroughputMetrics:
    """Test suite for ThroughputMetrics."""

    def test_throughput_metrics_creation(self):
        """Test creating throughput metrics."""
        metrics = ThroughputMetrics(
            total=1000.0,
            average=100.0,
            min=50.0,
            max=200.0,
            efficiency=0.8,
            flow_count=10
        )

        assert metrics.total == 1000.0
        assert metrics.average == 100.0
        assert metrics.min == 50.0
        assert metrics.max == 200.0
        assert metrics.efficiency == 0.8
        assert metrics.flow_count == 10

    def test_throughput_metrics_defaults(self):
        """Test default throughput metrics."""
        metrics = ThroughputMetrics()

        assert metrics.total == 0.0
        assert metrics.average == 0.0
        assert metrics.efficiency == 0.0
        assert metrics.flow_count == 0


class TestCongestionMetrics:
    """Test suite for CongestionMetrics."""

    def test_congestion_metrics_creation(self):
        """Test creating congestion metrics."""
        metrics = CongestionMetrics(
            ratio=0.3,
            severity=0.5,
            max_congestion=0.9,
            congested_links=3,
            total_links=10
        )

        assert metrics.ratio == 0.3
        assert metrics.severity == 0.5
        assert metrics.max_congestion == 0.9
        assert metrics.congested_links == 3
        assert metrics.total_links == 10


class TestLoadBalanceMetrics:
    """Test suite for LoadBalanceMetrics."""

    def test_load_balance_metrics_creation(self):
        """Test creating load balance metrics."""
        metrics = LoadBalanceMetrics(
            variance=0.1,
            std_dev=0.3,
            fairness_index=0.9,
            min_utilization=0.2,
            max_utilization=0.8,
            utilization_range=0.6
        )

        assert metrics.variance == 0.1
        assert metrics.std_dev == 0.3
        assert metrics.fairness_index == 0.9
        assert metrics.min_utilization == 0.2
        assert metrics.max_utilization == 0.8
        assert metrics.utilization_range == 0.6


class TestReliabilityMetrics:
    """Test suite for ReliabilityMetrics."""

    def test_reliability_metrics_creation(self):
        """Test creating reliability metrics."""
        metrics = ReliabilityMetrics(
            packet_loss_rate=0.01,
            path_changes=5,
            path_stability=0.95,
            failed_routes=2,
            total_routes=100
        )

        assert metrics.packet_loss_rate == 0.01
        assert metrics.path_changes == 5
        assert metrics.path_stability == 0.95
        assert metrics.failed_routes == 2
        assert metrics.total_routes == 100


class TestRoutingMetrics:
    """Test suite for RoutingMetrics."""

    def test_routing_metrics_creation(self):
        """Test creating routing metrics."""
        latency = LatencyMetrics(average=10.0, samples=100)
        throughput = ThroughputMetrics(total=1000.0, flow_count=10)
        congestion = CongestionMetrics(ratio=0.3, total_links=10)
        load_balance = LoadBalanceMetrics(variance=0.1, fairness_index=0.9)
        reliability = ReliabilityMetrics(packet_loss_rate=0.01, total_routes=100)

        metrics = RoutingMetrics(
            latency=latency,
            throughput=throughput,
            congestion=congestion,
            load_balance=load_balance,
            reliability=reliability,
            algorithm="GPAR",
            topology="Grid"
        )

        assert metrics.algorithm == "GPAR"
        assert metrics.topology == "Grid"
        assert metrics.latency.average == 10.0
        assert metrics.throughput.total == 1000.0

    def test_routing_metrics_to_dict(self):
        """Test converting routing metrics to dictionary."""
        metrics = RoutingMetrics(
            algorithm="GPAR",
            topology="Grid"
        )

        result_dict = metrics.to_dict()

        assert 'algorithm' in result_dict
        assert 'topology' in result_dict
        assert 'latency' in result_dict
        assert 'throughput' in result_dict
        assert 'congestion' in result_dict
        assert 'load_balance' in result_dict
        assert 'reliability' in result_dict

    def test_routing_metrics_str(self):
        """Test string representation of routing metrics."""
        metrics = RoutingMetrics(
            algorithm="GPAR",
            topology="Grid"
        )

        str_repr = str(metrics)

        assert "GPAR" in str_repr
        assert "Grid" in str_repr
        assert "Routing Metrics" in str_repr


class TestMetricsCollector:
    """Test suite for MetricsCollector."""

    @pytest.fixture
    def collector(self):
        """Create a metrics collector."""
        return MetricsCollector(congestion_threshold=0.7)

    def test_collector_initialization(self, collector):
        """Test collector initialization."""
        assert collector.congestion_threshold == 0.7
        assert len(collector.latency_samples) == 0
        assert len(collector.throughput_samples) == 0
        assert len(collector.link_utilizations) == 0

    def test_add_latency_sample(self, collector):
        """Test adding latency samples."""
        collector.add_latency_sample(10.0)
        collector.add_latency_sample(15.0)

        assert len(collector.latency_samples) == 2
        assert collector.latency_samples[0] == 10.0
        assert collector.latency_samples[1] == 15.0

    def test_add_throughput_sample(self, collector):
        """Test adding throughput samples."""
        collector.add_throughput_sample(100.0)
        collector.add_throughput_sample(150.0)

        assert len(collector.throughput_samples) == 2
        assert collector.throughput_samples[0] == 100.0

    def test_add_link_utilization(self, collector):
        """Test adding link utilization samples."""
        link = ("A", "B")
        collector.add_link_utilization(link, 0.5)
        collector.add_link_utilization(link, 0.6)

        assert link in collector.link_utilizations
        assert len(collector.link_utilizations[link]) == 2
        assert collector.link_utilizations[link][0] == 0.5

    def test_record_path(self, collector):
        """Test recording routing paths."""
        collector.record_path("A", "B", ["A", "C", "B"])

        assert ("A", "B") in collector.path_history
        assert len(collector.path_history[("A", "B")]) == 1
        assert collector.path_history[("A", "B")][0] == ["A", "C", "B"]
        assert collector.total_routes == 1

    def test_record_failed_route(self, collector):
        """Test recording failed routes."""
        collector.record_failed_route()

        assert collector.failed_routes == 1
        assert collector.total_routes == 1

    def test_record_packet_loss(self, collector):
        """Test recording packet loss."""
        collector.record_packet_loss(5)

        assert collector.packet_losses == 5

    def test_record_packet(self, collector):
        """Test recording packets."""
        collector.record_packet(10)

        assert collector.total_packets == 10

    def test_compute_latency_metrics(self, collector):
        """Test computing latency metrics."""
        collector.add_latency_sample(10.0)
        collector.add_latency_sample(15.0)
        collector.add_latency_sample(20.0)

        metrics = collector.compute_latency_metrics()

        assert metrics.average == 15.0
        assert metrics.min == 10.0
        assert metrics.max == 20.0
        assert metrics.samples == 3

    def test_compute_latency_metrics_empty(self, collector):
        """Test computing latency metrics with no samples."""
        metrics = collector.compute_latency_metrics()

        assert metrics.average == 0.0
        assert metrics.samples == 0

    def test_compute_throughput_metrics(self, collector):
        """Test computing throughput metrics.

        Efficiency is now defined as delivered / offered load (bounded to [0, 1]).
        """
        collector.add_throughput_sample(80.0, offered=100.0)
        collector.add_throughput_sample(120.0, offered=200.0)

        metrics = collector.compute_throughput_metrics()

        assert metrics.total == 200.0
        assert metrics.average == 100.0
        # delivered / offered = (80 + 120) / (100 + 200) = 200 / 300
        assert metrics.efficiency == pytest.approx(200.0 / 300.0)
        assert metrics.flow_count == 2

    def test_efficiency_full_delivery(self, collector):
        """When offered is omitted, samples are assumed fully delivered (eff=1)."""
        collector.add_throughput_sample(100.0)
        collector.add_throughput_sample(200.0)

        metrics = collector.compute_throughput_metrics()

        assert metrics.efficiency == pytest.approx(1.0)

    def test_compute_congestion_metrics(self, collector):
        """Test computing congestion metrics."""
        collector.add_link_utilization(("A", "B"), 0.5)
        collector.add_link_utilization(("A", "B"), 0.6)
        collector.add_link_utilization(("B", "C"), 0.8)
        collector.add_link_utilization(("B", "C"), 0.9)

        metrics = collector.compute_congestion_metrics()

        assert metrics.total_links == 2
        assert metrics.congested_links == 1  # Only B-C is congested
        assert metrics.ratio == 0.5

    def test_compute_load_balance_metrics(self, collector):
        """Test computing load balance metrics."""
        collector.add_link_utilization(("A", "B"), 0.5)
        collector.add_link_utilization(("A", "B"), 0.6)
        collector.add_link_utilization(("B", "C"), 0.7)
        collector.add_link_utilization(("B", "C"), 0.8)

        metrics = collector.compute_load_balance_metrics()

        assert metrics.min_utilization >= 0.0
        assert metrics.max_utilization <= 1.0
        assert metrics.fairness_index >= 0.0
        assert metrics.fairness_index <= 1.0

    def test_compute_reliability_metrics(self, collector):
        """Test computing reliability metrics."""
        collector.record_path("A", "B", ["A", "C", "B"])
        collector.record_path("A", "B", ["A", "C", "B"])
        collector.record_packet_loss(5)
        collector.record_packet(100)

        metrics = collector.compute_reliability_metrics()

        assert metrics.path_changes == 0
        assert metrics.path_stability == 1.0
        assert metrics.packet_loss_rate == 0.05
        assert metrics.total_routes == 2

    def test_compute_metrics(self, collector):
        """Test computing comprehensive metrics."""
        collector.add_latency_sample(10.0)
        collector.add_throughput_sample(100.0)
        collector.add_link_utilization(("A", "B"), 0.5)
        collector.record_path("A", "B", ["A", "C", "B"])

        collector.start_collection()
        collector.stop_collection()

        metrics = collector.compute_metrics(algorithm="GPAR", topology="Grid")

        assert metrics.algorithm == "GPAR"
        assert metrics.topology == "Grid"
        assert metrics.duration >= 0.0

    def test_collector_reset(self, collector):
        """Test resetting collector."""
        collector.add_latency_sample(10.0)
        collector.add_throughput_sample(100.0)
        collector.record_path("A", "B", ["A", "C", "B"])

        collector.reset()

        assert len(collector.latency_samples) == 0
        assert len(collector.throughput_samples) == 0
        assert len(collector.link_utilizations) == 0
        assert collector.total_routes == 0


class TestMetricsComparator:
    """Test suite for MetricsComparator."""

    def test_compare_latency(self):
        """Test comparing latency metrics."""
        baseline = LatencyMetrics(average=10.0, samples=100)
        candidate = LatencyMetrics(average=8.0, samples=100)

        comparison = MetricsComparator.compare_latency(baseline, candidate)

        assert comparison['baseline_avg'] == 10.0
        assert comparison['candidate_avg'] == 8.0
        assert comparison['improvement'] == 2.0
        assert comparison['relative_improvement'] == 20.0
        assert comparison['better'] is True

    def test_compare_throughput(self):
        """Test comparing throughput metrics."""
        baseline = ThroughputMetrics(total=1000.0, flow_count=10)
        candidate = ThroughputMetrics(total=1200.0, flow_count=10)

        comparison = MetricsComparator.compare_throughput(baseline, candidate)

        assert comparison['baseline_total'] == 1000.0
        assert comparison['candidate_total'] == 1200.0
        assert comparison['improvement'] == 200.0
        assert comparison['relative_improvement'] == 20.0
        assert comparison['better'] is True

    def test_compare_congestion(self):
        """Test comparing congestion metrics."""
        baseline = CongestionMetrics(ratio=0.5, total_links=10)
        candidate = CongestionMetrics(ratio=0.3, total_links=10)

        comparison = MetricsComparator.compare_congestion(baseline, candidate)

        assert comparison['baseline_ratio'] == 0.5
        assert comparison['candidate_ratio'] == 0.3
        assert comparison['improvement'] == 0.2
        assert comparison['relative_improvement'] == 40.0
        assert comparison['better'] is True

    def test_compare_load_balance(self):
        """Test comparing load balance metrics."""
        baseline = LoadBalanceMetrics(variance=0.2, fairness_index=0.8)
        candidate = LoadBalanceMetrics(variance=0.1, fairness_index=0.9)

        comparison = MetricsComparator.compare_load_balance(baseline, candidate)

        assert comparison['baseline_variance'] == 0.2
        assert comparison['candidate_variance'] == 0.1
        assert comparison['variance_improvement'] == 0.1
        assert abs(comparison['fairness_improvement'] - 0.1) < 0.001
        assert comparison['better'] is True

    def test_compare_metrics(self):
        """Test comparing comprehensive metrics."""
        baseline = RoutingMetrics(
            latency=LatencyMetrics(average=10.0, samples=100),
            throughput=ThroughputMetrics(total=1000.0, flow_count=10),
            congestion=CongestionMetrics(ratio=0.5, total_links=10),
            load_balance=LoadBalanceMetrics(variance=0.2, fairness_index=0.8),
            reliability=ReliabilityMetrics(packet_loss_rate=0.01, total_routes=100)
        )

        candidate = RoutingMetrics(
            latency=LatencyMetrics(average=8.0, samples=100),
            throughput=ThroughputMetrics(total=1200.0, flow_count=10),
            congestion=CongestionMetrics(ratio=0.3, total_links=10),
            load_balance=LoadBalanceMetrics(variance=0.1, fairness_index=0.9),
            reliability=ReliabilityMetrics(packet_loss_rate=0.005, total_routes=100)
        )

        comparison = MetricsComparator.compare_metrics(baseline, candidate)

        assert 'latency' in comparison
        assert 'throughput' in comparison
        assert 'congestion' in comparison
        assert 'load_balance' in comparison

    def test_format_comparison(self):
        """Test formatting comparison results."""
        baseline = RoutingMetrics(
            latency=LatencyMetrics(average=10.0, samples=100),
            throughput=ThroughputMetrics(total=1000.0, flow_count=10),
            congestion=CongestionMetrics(ratio=0.5, total_links=10),
            load_balance=LoadBalanceMetrics(variance=0.2, fairness_index=0.8),
            reliability=ReliabilityMetrics(packet_loss_rate=0.01, total_routes=100)
        )

        candidate = RoutingMetrics(
            latency=LatencyMetrics(average=8.0, samples=100),
            throughput=ThroughputMetrics(total=1200.0, flow_count=10),
            congestion=CongestionMetrics(ratio=0.3, total_links=10),
            load_balance=LoadBalanceMetrics(variance=0.1, fairness_index=0.9),
            reliability=ReliabilityMetrics(packet_loss_rate=0.005, total_routes=100)
        )

        comparison = MetricsComparator.compare_metrics(baseline, candidate)
        formatted = MetricsComparator.format_comparison(comparison)

        assert "Performance Comparison" in formatted
        assert "Latency" in formatted
        assert "Throughput" in formatted
        assert "Congestion" in formatted
        assert "Load Balance" in formatted


class TestTrafficPattern:
    """Test suite for TrafficPattern."""

    def test_traffic_pattern_creation(self):
        """Test creating traffic pattern."""
        pattern = TrafficPattern(
            name="flow1",
            source="A",
            destination="B",
            rate=100.0,
            duration=10.0,
            start_time=0.0
        )

        assert pattern.name == "flow1"
        assert pattern.source == "A"
        assert pattern.destination == "B"
        assert pattern.rate == 100.0
        assert pattern.duration == 10.0
        assert pattern.start_time == 0.0


class TestSimulationConfig:
    """Test suite for SimulationConfig."""

    def test_simulation_config_defaults(self):
        """Test default simulation configuration."""
        config = SimulationConfig()

        assert config.duration == 100.0
        assert config.time_step == 1.0
        assert config.link_capacity == 1000.0
        assert config.propagation_delay == 1.0
        assert config.congestion_threshold == 0.7

    def test_simulation_config_custom(self):
        """Test custom simulation configuration."""
        config = SimulationConfig(
            duration=200.0,
            time_step=0.5,
            link_capacity=2000.0,
            propagation_delay=2.0,
            congestion_threshold=0.8
        )

        assert config.duration == 200.0
        assert config.time_step == 0.5
        assert config.link_capacity == 2000.0
        assert config.propagation_delay == 2.0
        assert config.congestion_threshold == 0.8


class TestComparisonResult:
    """Test suite for ComparisonResult."""

    def test_comparison_result_creation(self):
        """Test creating comparison result."""
        metrics = RoutingMetrics(algorithm="GPAR", topology="Grid")

        result = ComparisonResult(
            algorithm="GPAR",
            metrics=metrics,
            execution_time=1.5,
            memory_usage=100.0
        )

        assert result.algorithm == "GPAR"
        assert result.metrics == metrics
        assert result.execution_time == 1.5
        assert result.memory_usage == 100.0

    def test_comparison_result_to_dict(self):
        """Test converting comparison result to dictionary."""
        metrics = RoutingMetrics(algorithm="GPAR", topology="Grid")

        result = ComparisonResult(
            algorithm="GPAR",
            metrics=metrics,
            execution_time=1.5
        )

        result_dict = result.to_dict()

        assert 'algorithm' in result_dict
        assert 'metrics' in result_dict
        assert 'execution_time' in result_dict
        assert result_dict['algorithm'] == "GPAR"


class TestTrafficGenerator:
    """Test suite for TrafficGenerator."""

    @pytest.fixture
    def graph(self):
        """Create a test graph."""
        return TopologyGenerator.grid(3, 3)

    def test_generate_uniform_traffic(self, graph):
        """Test generating uniform traffic patterns."""
        patterns = TrafficGenerator.generate_uniform_traffic(graph, num_flows=5, rate=100.0)

        assert len(patterns) == 5
        for pattern in patterns:
            assert pattern.rate == 100.0
            assert pattern.duration == 100.0
            assert pattern.start_time == 0.0

    def test_generate_random_traffic(self, graph):
        """Test generating random traffic patterns."""
        patterns = TrafficGenerator.generate_random_traffic(
            graph, num_flows=10,
            min_rate=50.0, max_rate=200.0
        )

        assert len(patterns) == 10
        for pattern in patterns:
            assert 50.0 <= pattern.rate <= 200.0
            assert 50.0 <= pattern.duration <= 150.0

    def test_generate_burst_traffic(self, graph):
        """Test generating burst traffic patterns."""
        patterns = TrafficGenerator.generate_burst_traffic(
            graph, num_bursts=3,
            burst_rate=500.0, burst_duration=10.0,
            normal_rate=50.0, normal_duration=50.0
        )

        # Should have 2 patterns per burst (normal + burst)
        assert len(patterns) == 6

        # Check that we have both normal and burst patterns
        normal_patterns = [p for p in patterns if p.rate == 50.0]
        burst_patterns = [p for p in patterns if p.rate == 500.0]

        assert len(normal_patterns) == 3
        assert len(burst_patterns) == 3

    def test_generate_hotspot_traffic(self, graph):
        """Test generating hotspot traffic patterns."""
        patterns = TrafficGenerator.generate_hotspot_traffic(
            graph, hotspot_node="node_1_1",
            num_flows=10, rate=100.0
        )

        assert len(patterns) == 10
        for pattern in patterns:
            assert pattern.rate == 100.0
            # All flows should involve the hotspot node
            assert pattern.source == "node_1_1" or pattern.destination == "node_1_1"


class TestBaselineComparator:
    """Test suite for BaselineComparator."""

    @pytest.fixture
    def graph(self):
        """Create a test graph."""
        return TopologyGenerator.grid(3, 3)

    @pytest.fixture
    def comparator(self, graph):
        """Create a baseline comparator."""
        return BaselineComparator(graph)

    def test_comparator_initialization(self, comparator, graph):
        """Test comparator initialization."""
        assert comparator.G == graph
        assert comparator.config is not None
        assert len(comparator.algorithms) == 0
        assert len(comparator.results) == 0

    def test_add_algorithm(self, comparator):
        """Test adding an algorithm."""
        from src.routing.baseline import DijkstraRouting

        dijkstra = DijkstraRouting(comparator.G)
        comparator.add_algorithm("Dijkstra", dijkstra)

        assert "Dijkstra" in comparator.algorithms
        assert comparator.algorithms["Dijkstra"] == dijkstra

    def test_add_dijkstra_baseline(self, comparator):
        """Test adding Dijkstra baseline."""
        comparator.add_dijkstra_baseline()

        assert "Dijkstra" in comparator.algorithms

    def test_add_bellman_ford_baseline(self, comparator):
        """Test adding Bellman-Ford baseline."""
        comparator.add_bellman_ford_baseline()

        assert "Bellman-Ford" in comparator.algorithms

    def test_add_gpar(self, comparator):
        """Test adding GPAR algorithm."""
        comparator.add_gpar()

        assert "GPAR-Prediction" in comparator.algorithms

    def test_add_gpar_with_gradient(self, comparator):
        """Test adding GPAR with gradient learning."""
        comparator.add_gpar(with_gradient_learning=True)

        assert "GPAR-Gradient" in comparator.algorithms

    def test_simulate_algorithm(self, comparator):
        """Test simulating an algorithm."""
        from src.routing.baseline import DijkstraRouting

        dijkstra = DijkstraRouting(comparator.G)
        comparator.add_algorithm("Dijkstra", dijkstra)

        patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 10.0)
        ]

        result = comparator.simulate_algorithm("Dijkstra", patterns)

        assert result.algorithm == "Dijkstra"
        assert result.metrics is not None
        assert result.execution_time >= 0.0

    def test_simulate_algorithm_not_found(self, comparator):
        """Test simulating non-existent algorithm."""
        patterns = [TrafficPattern("flow1", "A", "B", 100.0, 10.0)]

        with pytest.raises(ValueError):
            comparator.simulate_algorithm("NonExistent", patterns)

    def test_compare_all(self, comparator):
        """Test comparing all algorithms."""
        comparator.add_dijkstra_baseline()
        comparator.add_bellman_ford_baseline()

        patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 10.0)
        ]

        results = comparator.compare_all(patterns)

        assert len(results) == 2
        assert "Dijkstra" in results
        assert "Bellman-Ford" in results

    def test_get_comparison_summary(self, comparator):
        """Test getting comparison summary."""
        comparator.add_dijkstra_baseline()

        patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 10.0)
        ]

        comparator.compare_all(patterns)
        summary = comparator.get_comparison_summary()

        assert "Routing Algorithm Comparison Summary" in summary
        assert "Dijkstra" in summary

    def test_get_best_algorithm(self, comparator):
        """Test getting best algorithm."""
        comparator.add_dijkstra_baseline()
        comparator.add_bellman_ford_baseline()

        patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 10.0)
        ]

        comparator.compare_all(patterns)

        best_name, best_result = comparator.get_best_algorithm(metric='latency')

        assert best_name in ["Dijkstra", "Bellman-Ford"]
        assert best_result is not None

    def test_get_best_algorithm_no_results(self, comparator):
        """Test getting best algorithm with no results."""
        with pytest.raises(ValueError):
            comparator.get_best_algorithm(metric='latency')

    def test_comparator_reset(self, comparator):
        """Test resetting comparator."""
        comparator.add_dijkstra_baseline()

        patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 10.0)
        ]

        comparator.compare_all(patterns)
        comparator.reset()

        assert len(comparator.results) == 0


class TestRoutingVisualizer:
    """Test suite for RoutingVisualizer."""

    @pytest.fixture
    def visualizer(self):
        """Create a routing visualizer."""
        return RoutingVisualizer(figsize=(10, 8))

    def test_visualizer_initialization(self, visualizer):
        """Test visualizer initialization."""
        assert visualizer.figsize == (10, 8)

    def test_plot_latency_comparison(self, visualizer):
        """Test plotting latency comparison."""
        from src.evaluation.metrics import RoutingMetrics

        results = {
            "Dijkstra": ComparisonResult(
                "Dijkstra",
                RoutingMetrics(
                    latency=LatencyMetrics(average=10.0, samples=100),
                    throughput=ThroughputMetrics(total=1000.0, flow_count=10),
                    congestion=CongestionMetrics(ratio=0.5, total_links=10),
                    load_balance=LoadBalanceMetrics(variance=0.2, fairness_index=0.8),
                    reliability=ReliabilityMetrics(packet_loss_rate=0.01, total_routes=100)
                ),
                1.0
            ),
            "GPAR": ComparisonResult(
                "GPAR",
                RoutingMetrics(
                    latency=LatencyMetrics(average=8.0, samples=100),
                    throughput=ThroughputMetrics(total=1200.0, flow_count=10),
                    congestion=CongestionMetrics(ratio=0.3, total_links=10),
                    load_balance=LoadBalanceMetrics(variance=0.1, fairness_index=0.9),
                    reliability=ReliabilityMetrics(packet_loss_rate=0.005, total_routes=100)
                ),
                1.5
            )
        }

        # Should not raise an exception
        visualizer.plot_latency_comparison(results)

    def test_plot_throughput_comparison(self, visualizer):
        """Test plotting throughput comparison."""
        from src.evaluation.metrics import RoutingMetrics

        results = {
            "Dijkstra": ComparisonResult(
                "Dijkstra",
                RoutingMetrics(
                    latency=LatencyMetrics(average=10.0, samples=100),
                    throughput=ThroughputMetrics(total=1000.0, flow_count=10),
                    congestion=CongestionMetrics(ratio=0.5, total_links=10),
                    load_balance=LoadBalanceMetrics(variance=0.2, fairness_index=0.8),
                    reliability=ReliabilityMetrics(packet_loss_rate=0.01, total_routes=100)
                ),
                1.0
            )
        }

        # Should not raise an exception
        visualizer.plot_throughput_comparison(results)

    def test_plot_congestion_comparison(self, visualizer):
        """Test plotting congestion comparison."""
        from src.evaluation.metrics import RoutingMetrics

        results = {
            "Dijkstra": ComparisonResult(
                "Dijkstra",
                RoutingMetrics(
                    latency=LatencyMetrics(average=10.0, samples=100),
                    throughput=ThroughputMetrics(total=1000.0, flow_count=10),
                    congestion=CongestionMetrics(ratio=0.5, total_links=10),
                    load_balance=LoadBalanceMetrics(variance=0.2, fairness_index=0.8),
                    reliability=ReliabilityMetrics(packet_loss_rate=0.01, total_routes=100)
                ),
                1.0
            )
        }

        # Should not raise an exception
        visualizer.plot_congestion_comparison(results)

    def test_plot_load_balance_comparison(self, visualizer):
        """Test plotting load balance comparison."""
        from src.evaluation.metrics import RoutingMetrics

        results = {
            "Dijkstra": ComparisonResult(
                "Dijkstra",
                RoutingMetrics(
                    latency=LatencyMetrics(average=10.0, samples=100),
                    throughput=ThroughputMetrics(total=1000.0, flow_count=10),
                    congestion=CongestionMetrics(ratio=0.5, total_links=10),
                    load_balance=LoadBalanceMetrics(variance=0.2, fairness_index=0.8),
                    reliability=ReliabilityMetrics(packet_loss_rate=0.01, total_routes=100)
                ),
                1.0
            )
        }

        # Should not raise an exception
        visualizer.plot_load_balance_comparison(results)

    def test_plot_radar_comparison(self, visualizer):
        """Test plotting radar comparison."""
        from src.evaluation.metrics import RoutingMetrics

        results = {
            "Dijkstra": ComparisonResult(
                "Dijkstra",
                RoutingMetrics(
                    latency=LatencyMetrics(average=10.0, samples=100),
                    throughput=ThroughputMetrics(total=1000.0, flow_count=10),
                    congestion=CongestionMetrics(ratio=0.5, total_links=10),
                    load_balance=LoadBalanceMetrics(variance=0.2, fairness_index=0.8),
                    reliability=ReliabilityMetrics(packet_loss_rate=0.01, total_routes=100)
                ),
                1.0
            ),
            "GPAR": ComparisonResult(
                "GPAR",
                RoutingMetrics(
                    latency=LatencyMetrics(average=8.0, samples=100),
                    throughput=ThroughputMetrics(total=1200.0, flow_count=10),
                    congestion=CongestionMetrics(ratio=0.3, total_links=10),
                    load_balance=LoadBalanceMetrics(variance=0.1, fairness_index=0.9),
                    reliability=ReliabilityMetrics(packet_loss_rate=0.005, total_routes=100)
                ),
                1.5
            )
        }

        # Should not raise an exception
        visualizer.plot_radar_comparison(results)

    def test_plot_weight_evolution(self, visualizer):
        """Test plotting weight evolution."""
        weight_history = [
            np.array([0.4, 0.3, 0.2, 0.1]),
            np.array([0.35, 0.35, 0.2, 0.1]),
            np.array([0.3, 0.4, 0.2, 0.1]),
        ]

        # Should not raise an exception
        visualizer.plot_weight_evolution(weight_history, "GPAR")

    def test_plot_loss_evolution(self, visualizer):
        """Test plotting loss evolution."""
        loss_history = [1.0, 0.8, 0.6, 0.5, 0.4, 0.35, 0.3]

        # Should not raise an exception
        visualizer.plot_loss_evolution(loss_history, "GPAR")

    def test_plot_network_topology(self, visualizer):
        """Test plotting network topology."""
        G = TopologyGenerator.grid(3, 3)

        # Should not raise an exception
        visualizer.plot_network_topology(G)

    def test_plot_network_topology_with_utilization(self, visualizer):
        """Test plotting network topology with utilization."""
        G = TopologyGenerator.grid(3, 3)

        link_utilizations = {}
        for u, v in G.edges():
            link_utilizations[(u, v)] = np.random.uniform(0.0, 1.0)
            link_utilizations[(v, u)] = link_utilizations[(u, v)]

        # Should not raise an exception
        visualizer.plot_network_topology(G, link_utilizations)

    def test_create_summary_dashboard(self, visualizer):
        """Test creating summary dashboard."""
        from src.evaluation.metrics import RoutingMetrics

        results = {
            "Dijkstra": ComparisonResult(
                "Dijkstra",
                RoutingMetrics(
                    latency=LatencyMetrics(average=10.0, samples=100),
                    throughput=ThroughputMetrics(total=1000.0, flow_count=10),
                    congestion=CongestionMetrics(ratio=0.5, total_links=10),
                    load_balance=LoadBalanceMetrics(variance=0.2, fairness_index=0.8),
                    reliability=ReliabilityMetrics(packet_loss_rate=0.01, total_routes=100)
                ),
                1.0
            ),
            "GPAR": ComparisonResult(
                "GPAR",
                RoutingMetrics(
                    latency=LatencyMetrics(average=8.0, samples=100),
                    throughput=ThroughputMetrics(total=1200.0, flow_count=10),
                    congestion=CongestionMetrics(ratio=0.3, total_links=10),
                    load_balance=LoadBalanceMetrics(variance=0.1, fairness_index=0.9),
                    reliability=ReliabilityMetrics(packet_loss_rate=0.005, total_routes=100)
                ),
                1.5
            )
        }

        # Should not raise an exception
        visualizer.create_summary_dashboard(results)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
