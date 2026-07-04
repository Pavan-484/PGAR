"""
Comprehensive demonstration of GPAR upgrades.

This script demonstrates all the new features:
1. ECMP and Random routing baselines
2. Realistic latency model
3. Time-based simulation with dynamic traffic
4. Explainability features
5. Ablation study framework
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except (AttributeError, ValueError):
    pass

from src.topologies import TopologyGenerator
from src.routing.baseline import DijkstraRouting, BellmanFordRouting, ECMPRouting, RandomRouting
from src.routing.gpar import GPARRouter, GPARConfig
from src.evaluation.baseline import BaselineComparator, TrafficGenerator, SimulationConfig
from src.evaluation.time_simulation import TimeBasedSimulation, DynamicTrafficGenerator
from src.evaluation.explainability import ExplainabilityEngine
from src.evaluation.ablation import AblationStudyRunner, AblationComponent
import numpy as np


def print_section(title):
    """Print a section header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def demonstrate_baselines():
    """Demonstrate new routing baselines."""
    print_section("1. NEW ROUTING BASELINES (ECMP & Random)")

    # Create topology
    G = TopologyGenerator.grid(4, 4)
    print(f"Created 4x4 Grid topology with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

    # Test ECMP
    print("\n--- ECMP Routing ---")
    ecmp = ECMPRouting(G, num_paths=3)

    source = "node_0_0"
    destination = "node_3_3"

    print(f"Finding paths from {source} to {destination}:")

    # Get multiple paths
    paths = []
    for i in range(5):
        path = ecmp.get_path(source, destination)
        paths.append(path)
        print(f"  Path {i+1}: {' → '.join(path)}")

    # Get all available paths
    all_paths = ecmp.get_all_paths(source, destination)
    print(f"\nTotal equal-cost paths found: {len(all_paths)}")

    # Test Random Routing
    print("\n--- Random Routing ---")
    random_routing = RandomRouting(G, max_hops=10)

    print(f"Finding random paths from {source} to {destination}:")
    for i in range(5):
        path = random_routing.get_path(source, destination)
        print(f"  Random Path {i+1}: {' → '.join(path)} (hops: {len(path)-1})")


def demonstrate_realistic_latency():
    """Demonstrate realistic latency model."""
    print_section("2. REALISTIC LATENCY MODEL")

    G = TopologyGenerator.grid(4, 4)

    # Test different queueing models
    path = ["node_0_0", "node_0_1", "node_0_2", "node_0_3"]

    print(f"Test path: {' → '.join(path)}")
    print(f"Path length: {len(path)-1} hops\n")

    # Test with different utilizations
    utilizations = [0.1, 0.3, 0.5, 0.7, 0.9]

    print("Latency with different utilizations:")
    print(f"{'Utilization':<12} {'M/M/1':<12} {'M/D/1':<12} {'Simple':<12}")
    print("-" * 40)

    for util in utilizations:
        link_utilizations = {
            (path[i], path[i+1]): util
            for i in range(len(path)-1)
        }

        # M/M/1
        config_mm1 = SimulationConfig(use_realistic_latency=True, queueing_model="mm1")
        comp_mm1 = BaselineComparator(G, config_mm1)
        latency_mm1 = comp_mm1.compute_realistic_latency(path, link_utilizations)

        # M/D/1
        config_md1 = SimulationConfig(use_realistic_latency=True, queueing_model="md1")
        comp_md1 = BaselineComparator(G, config_md1)
        latency_md1 = comp_md1.compute_realistic_latency(path, link_utilizations)

        # Simple
        config_simple = SimulationConfig(use_realistic_latency=True, queueing_model="simple")
        comp_simple = BaselineComparator(G, config_simple)
        latency_simple = comp_simple.compute_realistic_latency(path, link_utilizations)

        print(f"{util:<12.1%} {latency_mm1:<12.2f} {latency_md1:<12.2f} {latency_simple:<12.2f}")

    print("\nKey insight: Latency increases exponentially with utilization!")


def demonstrate_time_based_simulation():
    """Demonstrate time-based simulation."""
    print_section("3. TIME-BASED SIMULATION")

    G = TopologyGenerator.grid(4, 4)
    config = SimulationConfig(
        duration=30.0,
        time_step=1.0,
        use_realistic_latency=True
    )

    time_sim = TimeBasedSimulation(G, config)

    # Create GPAR router
    gpar = GPARRouter(G, GPARConfig())

    # Generate dynamic traffic with spikes
    print("Generating dynamic traffic with random spikes...")
    traffic_patterns = DynamicTrafficGenerator.generate_random_spikes(
        G, base_flows=3, spike_flows=2, base_rate=50.0, spike_rate=500.0
    )

    print(f"  Base flows: 3 at 50 Mbps")
    print(f"  Spike flows: 2 at 500 Mbps")
    print(f"  Total patterns: {len(traffic_patterns)}")

    # Run simulation
    print("\nRunning time-based simulation...")
    result = time_sim.run_simulation(gpar, traffic_patterns)

    print(f"\nSimulation completed:")
    print(f"  Algorithm: {result.algorithm}")
    print(f"  Time steps: {len(result.time_steps)}")
    print(f"  Execution time: {result.execution_time:.3f}s")
    print(f"  Adaptation events: {len(result.adaptation_events)}")

    # Show time series data
    print("\nTime Series Data (sample):")
    latency_series = result.get_time_series('latency')
    print(f"  Latency samples: {len(latency_series)}")

    if latency_series:
        latencies = [v for t, v in latency_series]
        print(f"  Min latency: {min(latencies):.2f}ms")
        print(f"  Max latency: {max(latencies):.2f}ms")
        print(f"  Avg latency: {np.mean(latencies):.2f}ms")

    # Show adaptation events
    if result.adaptation_events:
        print("\nAdaptation Events:")
        for event in result.adaptation_events[:5]:  # Show first 5
            print(f"  t={event['time']:.1f}s: {event['flow']} - {event['reason']}")


def demonstrate_explainability():
    """Demonstrate explainability features."""
    print_section("4. EXPLAINABILITY FEATURES")

    G = TopologyGenerator.grid(4, 4)

    # Create GPAR router
    gpar = GPARRouter(G, GPARConfig())

    # Make routing decision
    source = "node_0_0"
    destination = "node_3_3"

    print(f"Making routing decision: {source} → {destination}")
    decision = gpar.route_flow(source, destination)

    print(f"  Selected path: {' → '.join(decision.primary_path)}")
    print(f"  Decision reason: {decision.decision_reason}")
    print(f"  Alternate paths: {len(decision.alternate_paths)}")

    # Get link potentials
    potentials = gpar.get_all_potentials()

    # Generate explanation
    explainability = ExplainabilityEngine(G)
    explanation = explainability.explain_routing_decision(
        source, destination,
        decision.primary_path,
        potentials,
        decision.alternate_paths,
        decision.decision_reason
    )

    print("\n" + explanation.format())

    # Show summary statistics
    stats = explainability.get_summary_statistics()
    print("\nExplanation Statistics:")
    print(f"  Total decisions: {stats['total_decisions']}")
    print(f"  Average confidence: {stats['average_confidence']:.2%}")
    print(f"  Average path length: {stats['average_path_length']:.2f} hops")


def demonstrate_ablation_study():
    """Demonstrate ablation study."""
    print_section("5. ABLATION STUDY FRAMEWORK")

    G = TopologyGenerator.grid(4, 4)
    config = SimulationConfig(duration=50.0, time_step=1.0)

    ablation_runner = AblationStudyRunner(G, config)

    # Generate traffic
    traffic_patterns = TrafficGenerator.generate_uniform_traffic(
        G, num_flows=6, rate=100.0
    )

    print(f"Running ablation study with {len(traffic_patterns)} traffic flows...")

    # Run ablation study
    study = ablation_runner.run_ablation_study(
        traffic_patterns,
        components_to_ablate=[
            AblationComponent.PREDICTION,
            AblationComponent.BURST_DETECTION,
            AblationComponent.CENTRALITY
        ]
    )

    print("\nAblation Study Results:")
    print(f"\nBaseline (Full GPAR):")
    print(f"  Average Latency: {study.baseline.metrics.latency.average:.4f}ms")
    print(f"  Total Throughput: {study.baseline.metrics.throughput.total:.2f} Mbps")
    print(f"  Congestion Ratio: {study.baseline.metrics.congestion.ratio:.2%}")

    print("\nIndividual Ablations:")
    for ablation in study.ablations:
        component = ", ".join(ablation.removed_components)
        latency = ablation.metrics.latency.average
        degradation = (latency - study.baseline.metrics.latency.average) / study.baseline.metrics.latency.average

        print(f"\n  Removed: {component}")
        print(f"    Average Latency: {latency:.4f}ms")
        print(f"    Degradation: {degradation:+.2%}")

    # Show component importance
    print("\nComponent Importance:")
    importance = study.get_component_importance()
    for component, score in sorted(importance.items(), key=lambda x: x[1], reverse=True):
        print(f"  {component}: {score:.2%}")

    # Show best configuration
    best_name, best_result = study.get_best_configuration()
    print(f"\nBest Configuration: {best_name}")
    print(f"  Average Latency: {best_result.metrics.latency.average:.4f}ms")


def demonstrate_full_comparison():
    """Demonstrate full comparison with all baselines."""
    print_section("6. FULL COMPARISON: ALL ALGORITHMS")

    G = TopologyGenerator.grid(4, 4)
    config = SimulationConfig(
        duration=50.0,
        time_step=1.0,
        use_realistic_latency=True
    )

    comparator = BaselineComparator(G, config)

    # Add all algorithms
    print("Adding routing algorithms...")
    comparator.add_dijkstra_baseline()
    comparator.add_bellman_ford_baseline()
    comparator.add_ecmp_baseline(num_paths=3)
    comparator.add_random_baseline(max_hops=10)
    comparator.add_gpar(with_prediction=True)

    print("  ✓ Dijkstra")
    print("  ✓ Bellman-Ford")
    print("  ✓ ECMP")
    print("  ✓ Random")
    print("  ✓ GPAR-Prediction")

    # Generate traffic
    traffic_patterns = TrafficGenerator.generate_random_traffic(
        G, num_flows=8, min_rate=50.0, max_rate=200.0
    )

    print(f"\nRunning comparison with {len(traffic_patterns)} traffic flows...")

    # Compare all algorithms
    results = comparator.compare_all(traffic_patterns)

    # Display results
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)

    for name, result in results.items():
        print(f"\n{name}:")
        print(f"  Execution Time: {result.execution_time:.3f}s")
        print(f"  Average Latency: {result.metrics.latency.average:.4f}ms")
        print(f"  Total Throughput: {result.metrics.throughput.total:.2f} Mbps")
        print(f"  Congestion Ratio: {result.metrics.congestion.ratio:.2%}")
        print(f"  Load Variance: {result.metrics.load_balance.variance:.4f}")

    # Get best algorithm
    best_name, best_result = comparator.get_best_algorithm(metric='latency')
    print(f"\n🏆 Best Algorithm (lowest latency): {best_name}")
    print(f"   Average Latency: {best_result.metrics.latency.average:.4f}ms")


def main():
    """Run all demonstrations."""
    print("\n" + "=" * 80)
    print("  GPAR ROUTING SYSTEM - UPGRADES DEMONSTRATION")
    print("=" * 80)

    try:
        demonstrate_baselines()
        demonstrate_realistic_latency()
        demonstrate_time_based_simulation()
        demonstrate_explainability()
        demonstrate_ablation_study()
        demonstrate_full_comparison()

        print("\n" + "=" * 80)
        print("  ALL DEMONSTRATIONS COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("\nKey Upgrades Implemented:")
        print("  1. ✓ ECMP and Random routing baselines")
        print("  2. ✓ Realistic latency model (M/M/1, M/D/1, Simple)")
        print("  3. ✓ Time-based simulation with dynamic traffic")
        print("  4. ✓ Explainability features")
        print("  5. ✓ Ablation study framework")
        print("  6. ✓ Comprehensive test suite (35 tests)")
        print("\n" + "=" * 80)

    except Exception as e:
        print(f"\n❌ Error during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
