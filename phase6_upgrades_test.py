"""
Comprehensive test suite for upgraded GPAR routing system.

This test suite demonstrates all the new features:
1. ECMP and Random routing baselines
2. Realistic latency model with M/M/1 queueing
3. Time-based simulation with dynamic traffic
4. Explainability features
5. Ablation study framework
"""

import pytest
import numpy as np
import networkx as nx
from src.evaluation.baseline import (
    BaselineComparator, TrafficGenerator, TrafficPattern, SimulationConfig
)
from src.evaluation.time_simulation import (
    TimeBasedSimulation, TimeStepResult, SimulationResult, DynamicTrafficGenerator
)
from src.evaluation.explainability import (
    ExplainabilityEngine, RoutingExplanation, DecisionFactor
)
from src.evaluation.ablation import (
    AblationStudyRunner, AblationStudy, AblationConfig, AblationResult, AblationComponent
)
from src.routing.baseline import ECMPRouting, RandomRouting
from src.topologies import TopologyGenerator


class TestECMPRouting:
    """Test suite for ECMP routing."""

    @pytest.fixture
    def graph(self):
        """Create a test graph."""
        return TopologyGenerator.grid(3, 3)

    @pytest.fixture
    def ecmp(self, graph):
        """Create ECMP router."""
        return ECMPRouting(graph, num_paths=3)

    def test_ecmp_initialization(self, ecmp):
        """Test ECMP initialization."""
        assert ecmp.num_paths == 3
        assert ecmp.weight == 'delay'

    def test_ecmp_get_path(self, ecmp, graph):
        """Test ECMP path selection."""
        source = "node_0_0"
        destination = "node_2_2"

        path = ecmp.get_path(source, destination)

        assert path
        assert path[0] == source
        assert path[-1] == destination

    def test_ecmp_round_robin(self, ecmp, graph):
        """Test ECMP round-robin load balancing."""
        source = "node_0_0"
        destination = "node_2_2"

        paths = []
        for _ in range(10):
            path = ecmp.get_path(source, destination)
            paths.append(tuple(path))

        # Should have multiple different paths
        unique_paths = set(paths)
        assert len(unique_paths) > 1

    def test_ecmp_get_all_paths(self, ecmp, graph):
        """Test ECMP getting all paths."""
        source = "node_0_0"
        destination = "node_2_2"

        all_paths = ecmp.get_all_paths(source, destination)

        assert len(all_paths) > 0
        assert len(all_paths) <= ecmp.num_paths

        for path in all_paths:
            assert path[0] == source
            assert path[-1] == destination


class TestRandomRouting:
    """Test suite for Random routing."""

    @pytest.fixture
    def graph(self):
        """Create a test graph."""
        return TopologyGenerator.grid(3, 3)

    @pytest.fixture
    def random_routing(self, graph):
        """Create Random router."""
        return RandomRouting(graph, max_hops=10)

    def test_random_initialization(self, random_routing):
        """Test Random routing initialization."""
        assert random_routing.max_hops == 10

    def test_random_get_path(self, random_routing, graph):
        """Test Random routing path selection."""
        source = "node_0_0"
        destination = "node_2_2"

        path = random_routing.get_path(source, destination)

        assert path
        assert path[0] == source
        assert path[-1] == destination

    def test_random_path_variability(self, random_routing, graph):
        """Test Random routing produces different paths."""
        source = "node_0_0"
        destination = "node_2_2"

        paths = []
        for _ in range(20):
            path = random_routing.get_path(source, destination)
            paths.append(tuple(path))

        # Should have some variability
        unique_paths = set(paths)
        assert len(unique_paths) > 1


class TestRealisticLatencyModel:
    """Test suite for realistic latency model."""

    @pytest.fixture
    def graph(self):
        """Create a test graph."""
        return TopologyGenerator.grid(3, 3)

    @pytest.fixture
    def config(self):
        """Create simulation config with realistic latency."""
        return SimulationConfig(
            use_realistic_latency=True,
            queueing_model="mm1",
            congestion_exponent=2.0,
            max_queueing_delay=50.0
        )

    @pytest.fixture
    def comparator(self, graph, config):
        """Create baseline comparator."""
        return BaselineComparator(graph, config)

    def test_realistic_latency_low_utilization(self, comparator):
        """Test realistic latency with low utilization."""
        path = ["node_0_0", "node_0_1", "node_0_2"]
        link_utilizations = {
            ("node_0_0", "node_0_1"): 0.1,
            ("node_0_1", "node_0_2"): 0.1,
        }

        latency = comparator.compute_realistic_latency(path, link_utilizations)

        # Low utilization should result in low latency
        assert latency < 10.0

    def test_realistic_latency_high_utilization(self, comparator):
        """Test realistic latency with high utilization."""
        path = ["node_0_0", "node_0_1", "node_0_2"]
        link_utilizations = {
            ("node_0_0", "node_0_1"): 0.9,
            ("node_0_1", "node_0_2"): 0.9,
        }

        latency = comparator.compute_realistic_latency(path, link_utilizations)

        # High utilization should result in high latency
        assert latency > 10.0

    def test_realistic_latency_disabled(self, graph):
        """Test realistic latency when disabled."""
        config = SimulationConfig(use_realistic_latency=False)
        comparator = BaselineComparator(graph, config)

        path = ["node_0_0", "node_0_1", "node_0_2"]
        link_utilizations = {
            ("node_0_0", "node_0_1"): 0.9,
            ("node_0_1", "node_0_2"): 0.9,
        }

        latency = comparator.compute_realistic_latency(path, link_utilizations)

        # Should be simple hop-based latency
        assert latency < 10.0

    def test_queueing_model_mm1(self, graph):
        """Test M/M/1 queueing model."""
        config = SimulationConfig(use_realistic_latency=True, queueing_model="mm1")
        comparator = BaselineComparator(graph, config)

        path = ["node_0_0", "node_0_1"]
        link_utilizations = {("node_0_0", "node_0_1"): 0.5}

        latency = comparator.compute_realistic_latency(path, link_utilizations)
        assert latency > 0

    def test_queueing_model_md1(self, graph):
        """Test M/D/1 queueing model."""
        config = SimulationConfig(use_realistic_latency=True, queueing_model="md1")
        comparator = BaselineComparator(graph, config)

        path = ["node_0_0", "node_0_1"]
        link_utilizations = {("node_0_0", "node_0_1"): 0.5}

        latency = comparator.compute_realistic_latency(path, link_utilizations)
        assert latency > 0

    def test_queueing_model_simple(self, graph):
        """Test simple polynomial queueing model."""
        config = SimulationConfig(use_realistic_latency=True, queueing_model="simple")
        comparator = BaselineComparator(graph, config)

        path = ["node_0_0", "node_0_1"]
        link_utilizations = {("node_0_0", "node_0_1"): 0.5}

        latency = comparator.compute_realistic_latency(path, link_utilizations)
        assert latency > 0


class TestTimeBasedSimulation:
    """Test suite for time-based simulation."""

    @pytest.fixture
    def graph(self):
        """Create a test graph."""
        return TopologyGenerator.grid(3, 3)

    @pytest.fixture
    def config(self):
        """Create simulation config."""
        return SimulationConfig(
            duration=50.0,
            time_step=1.0,
            use_realistic_latency=True
        )

    @pytest.fixture
    def time_sim(self, graph, config):
        """Create time-based simulation."""
        return TimeBasedSimulation(graph, config)

    def test_time_sim_initialization(self, time_sim):
        """Test time-based simulation initialization."""
        assert time_sim.config.duration == 50.0
        assert time_sim.config.time_step == 1.0

    def test_time_sim_run(self, time_sim, graph):
        """Test running time-based simulation."""
        from src.routing.baseline import DijkstraRouting

        algorithm = DijkstraRouting(graph)
        traffic_patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 30.0, 0.0)
        ]

        result = time_sim.run_simulation(algorithm, traffic_patterns)

        assert result.algorithm == "DijkstraRouting"
        assert len(result.time_steps) > 0
        assert result.final_metrics is not None

    def test_time_step_result(self, time_sim, graph):
        """Test time step result structure."""
        from src.routing.baseline import DijkstraRouting

        algorithm = DijkstraRouting(graph)
        traffic_patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 10.0, 0.0)
        ]

        result = time_sim.run_simulation(algorithm, traffic_patterns)

        # Check first time step
        first_step = result.time_steps[0]
        assert isinstance(first_step, TimeStepResult)
        assert first_step.time >= 0.0
        assert isinstance(first_step.active_flows, list)
        assert isinstance(first_step.routing_decisions, dict)
        assert isinstance(first_step.link_utilizations, dict)

    def test_time_series_extraction(self, time_sim, graph):
        """Test extracting time series data."""
        from src.routing.baseline import DijkstraRouting

        algorithm = DijkstraRouting(graph)
        traffic_patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 30.0, 0.0)
        ]

        result = time_sim.run_simulation(algorithm, traffic_patterns)

        # Extract latency time series
        latency_series = result.get_time_series('latency')
        assert len(latency_series) > 0
        assert all(isinstance(t, tuple) and len(t) == 2 for t in latency_series)

        # Extract throughput time series
        throughput_series = result.get_time_series('throughput')
        assert len(throughput_series) > 0

    def test_adaptation_events(self, time_sim, graph):
        """Test adaptation event tracking."""
        from src.routing.gpar import GPARRouter, GPARConfig

        config = GPARConfig()
        algorithm = GPARRouter(graph, config)
        traffic_patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 30.0, 0.0)
        ]

        result = time_sim.run_simulation(algorithm, traffic_patterns)

        # Check adaptation events
        assert isinstance(result.adaptation_events, list)


class TestDynamicTrafficGenerator:
    """Test suite for dynamic traffic generator."""

    @pytest.fixture
    def graph(self):
        """Create a test graph."""
        return TopologyGenerator.grid(3, 3)

    def test_generate_periodic_traffic(self, graph):
        """Test generating periodic traffic."""
        patterns = DynamicTrafficGenerator.generate_periodic_traffic(
            graph, num_flows=3, period=20.0, rate=100.0, duration=100.0
        )

        assert len(patterns) > 0
        for pattern in patterns:
            assert isinstance(pattern, TrafficPattern)
            assert pattern.rate == 100.0

    def test_generate_random_spikes(self, graph):
        """Test generating traffic with random spikes."""
        patterns = DynamicTrafficGenerator.generate_random_spikes(
            graph, base_flows=2, spike_flows=3, base_rate=50.0, spike_rate=500.0
        )

        assert len(patterns) > 0

        # Check for spike flows
        spike_flows = [p for p in patterns if "spike" in p.name]
        assert len(spike_flows) == 3

        for spike in spike_flows:
            assert spike.rate == 500.0

    def test_generate_adaptive_traffic(self, graph):
        """Test generating adaptive traffic."""
        patterns = DynamicTrafficGenerator.generate_adaptive_traffic(
            graph, num_flows=3, min_rate=50.0, max_rate=200.0
        )

        assert len(patterns) > 0
        for pattern in patterns:
            assert 50.0 <= pattern.rate <= 200.0


class TestExplainabilityEngine:
    """Test suite for explainability engine."""

    @pytest.fixture
    def graph(self):
        """Create a test graph."""
        return TopologyGenerator.grid(3, 3)

    @pytest.fixture
    def explainability(self, graph):
        """Create explainability engine."""
        return ExplainabilityEngine(graph)

    def test_explainability_initialization(self, explainability):
        """Test explainability engine initialization."""
        assert explainability.G is not None
        assert len(explainability.explanation_history) == 0

    def test_explain_routing_decision(self, explainability):
        """Test explaining a routing decision."""
        source = "node_0_0"
        destination = "node_2_2"
        selected_path = ["node_0_0", "node_0_1", "node_0_2", "node_1_2", "node_2_2"]
        link_potentials = {
            ("node_0_0", "node_0_1"): 0.2,
            ("node_0_1", "node_0_2"): 0.3,
            ("node_0_2", "node_1_2"): 0.4,
            ("node_1_2", "node_2_2"): 0.2,
        }

        explanation = explainability.explain_routing_decision(
            source, destination, selected_path, link_potentials
        )

        assert isinstance(explanation, RoutingExplanation)
        assert explanation.source == source
        assert explanation.destination == destination
        assert explanation.selected_path.path == selected_path

    def test_explanation_to_dict(self, explainability):
        """Test converting explanation to dictionary."""
        source = "node_0_0"
        destination = "node_2_2"
        selected_path = ["node_0_0", "node_0_1", "node_0_2"]
        link_potentials = {
            ("node_0_0", "node_0_1"): 0.2,
            ("node_0_1", "node_0_2"): 0.3,
        }

        explanation = explainability.explain_routing_decision(
            source, destination, selected_path, link_potentials
        )

        result_dict = explanation.to_dict()

        assert 'source' in result_dict
        assert 'destination' in result_dict
        assert 'selected_path' in result_dict
        assert 'rejected_paths' in result_dict

    def test_explanation_format(self, explainability):
        """Test formatting explanation as string."""
        source = "node_0_0"
        destination = "node_2_2"
        selected_path = ["node_0_0", "node_0_1", "node_0_2"]
        link_potentials = {
            ("node_0_0", "node_0_1"): 0.2,
            ("node_0_1", "node_0_2"): 0.3,
        }

        explanation = explainability.explain_routing_decision(
            source, destination, selected_path, link_potentials
        )

        formatted = explanation.format()

        assert "Routing Decision Explanation" in formatted
        assert source in formatted
        assert destination in formatted

    def test_explanation_history(self, explainability):
        """Test explanation history tracking."""
        source = "node_0_0"
        destination = "node_2_2"
        selected_path = ["node_0_0", "node_0_1", "node_0_2"]
        link_potentials = {
            ("node_0_0", "node_0_1"): 0.2,
            ("node_0_1", "node_0_2"): 0.3,
        }

        explainability.explain_routing_decision(
            source, destination, selected_path, link_potentials
        )

        history = explainability.get_explanation_history()
        assert len(history) == 1

    def test_summary_statistics(self, explainability):
        """Test summary statistics."""
        source = "node_0_0"
        destination = "node_2_2"
        selected_path = ["node_0_0", "node_0_1", "node_0_2"]
        link_potentials = {
            ("node_0_0", "node_0_1"): 0.2,
            ("node_0_1", "node_0_2"): 0.3,
        }

        explainability.explain_routing_decision(
            source, destination, selected_path, link_potentials
        )

        stats = explainability.get_summary_statistics()

        assert 'total_decisions' in stats
        assert stats['total_decisions'] == 1


class TestAblationStudy:
    """Test suite for ablation study framework."""

    @pytest.fixture
    def graph(self):
        """Create a test graph."""
        return TopologyGenerator.grid(3, 3)

    @pytest.fixture
    def config(self):
        """Create simulation config."""
        return SimulationConfig(duration=50.0, time_step=1.0)

    @pytest.fixture
    def ablation_runner(self, graph, config):
        """Create ablation study runner."""
        return AblationStudyRunner(graph, config)

    def test_ablation_runner_initialization(self, ablation_runner):
        """Test ablation study runner initialization."""
        assert ablation_runner.G is not None
        assert ablation_runner.config is not None

    def test_ablation_config(self):
        """Test ablation configuration."""
        config = AblationConfig(
            components_to_remove=[AblationComponent.PREDICTION],
            custom_weights={'alpha': 0.5, 'beta': 0.3, 'gamma': 0.1, 'delta': 0.1}
        )

        assert len(config.components_to_remove) == 1
        assert config.custom_weights is not None

    def test_run_custom_ablation(self, ablation_runner):
        """Test running custom ablation."""
        traffic_patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 30.0, 0.0)
        ]

        ablation_config = AblationConfig(
            components_to_remove=[AblationComponent.PREDICTION]
        )

        result = ablation_runner.run_custom_ablation(
            ablation_config, traffic_patterns
        )

        assert isinstance(result, AblationResult)
        assert 'prediction' in result.removed_components
        assert result.metrics is not None

    def test_ablation_result_to_dict(self, ablation_runner):
        """Test converting ablation result to dictionary."""
        traffic_patterns = [
            TrafficPattern("flow1", "node_0_0", "node_2_2", 100.0, 30.0, 0.0)
        ]

        ablation_config = AblationConfig(
            components_to_remove=[AblationComponent.PREDICTION]
        )

        result = ablation_runner.run_custom_ablation(
            ablation_config, traffic_patterns
        )

        result_dict = result.to_dict()

        assert 'removed_components' in result_dict
        assert 'metrics' in result_dict
        assert 'execution_time' in result_dict


class TestIntegratedUpgrades:
    """Integration tests for all upgrades."""

    @pytest.fixture
    def graph(self):
        """Create a test graph."""
        return TopologyGenerator.grid(4, 4)

    @pytest.fixture
    def config(self):
        """Create simulation config with all upgrades."""
        return SimulationConfig(
            duration=100.0,
            time_step=1.0,
            use_realistic_latency=True,
            queueing_model="mm1",
            congestion_exponent=2.0
        )

    def test_full_comparison_with_all_baselines(self, graph, config):
        """Test comparing all routing algorithms including new baselines."""
        comparator = BaselineComparator(graph, config)

        # Add all baselines
        comparator.add_dijkstra_baseline()
        comparator.add_bellman_ford_baseline()
        comparator.add_ecmp_baseline(num_paths=3)
        comparator.add_random_baseline(max_hops=10)
        comparator.add_gpar(with_prediction=True)

        # Generate traffic
        traffic_patterns = TrafficGenerator.generate_random_traffic(
            graph, num_flows=10, min_rate=50.0, max_rate=200.0
        )

        # Compare all algorithms
        results = comparator.compare_all(traffic_patterns)

        # Check that all algorithms were tested
        assert "Dijkstra" in results
        assert "Bellman-Ford" in results
        assert "ECMP" in results
        assert "Random" in results
        assert "GPAR-Prediction" in results

    def test_time_based_simulation_with_dynamic_traffic(self, graph, config):
        """Test time-based simulation with dynamic traffic patterns."""
        time_sim = TimeBasedSimulation(graph, config)

        from src.routing.gpar import GPARRouter, GPARConfig
        algorithm = GPARRouter(graph, GPARConfig())

        # Generate dynamic traffic
        traffic_patterns = DynamicTrafficGenerator.generate_random_spikes(
            graph, base_flows=5, spike_flows=3, base_rate=50.0, spike_rate=500.0
        )

        # Run simulation
        result = time_sim.run_simulation(algorithm, traffic_patterns)

        # Check results
        assert len(result.time_steps) > 0
        assert result.adaptation_events is not None

        # Check time series data
        latency_series = result.get_time_series('latency')
        assert len(latency_series) > 0

    def test_explainability_with_gpar(self, graph, config):
        """Test explainability with GPAR routing."""
        from src.routing.gpar import GPARRouter, GPARConfig

        algorithm = GPARRouter(graph, GPARConfig())
        explainability = ExplainabilityEngine(graph)

        # Make routing decision
        decision = algorithm.route_flow("node_0_0", "node_3_3")

        # Get link potentials
        potentials = algorithm.get_all_potentials()

        # Generate explanation
        explanation = explainability.explain_routing_decision(
            "node_0_0",
            "node_3_3",
            decision.primary_path,
            potentials,
            decision.alternate_paths,
            decision.decision_reason
        )

        assert explanation.decision_type == decision.decision_reason
        assert explanation.selected_path.path == decision.primary_path

    def test_ablation_study_comprehensive(self, graph, config):
        """Test comprehensive ablation study."""
        ablation_runner = AblationStudyRunner(graph, config)

        # Generate traffic
        traffic_patterns = TrafficGenerator.generate_uniform_traffic(
            graph, num_flows=8, rate=100.0
        )

        # Run ablation study
        study = ablation_runner.run_ablation_study(
            traffic_patterns,
            components_to_ablate=[
                AblationComponent.PREDICTION,
                AblationComponent.BURST_DETECTION,
                AblationComponent.CENTRALITY
            ]
        )

        # Check results
        assert study.baseline is not None
        assert len(study.ablations) > 0

        # Check component importance
        importance = study.get_component_importance()
        assert isinstance(importance, dict)

        # Check formatted summary
        summary = study.format_summary()
        assert "Ablation Study Summary" in summary


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
