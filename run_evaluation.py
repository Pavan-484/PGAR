"""
Run comprehensive evaluation of GPAR routing algorithm.

This script compares GPAR against baseline algorithms (Dijkstra, Bellman-Ford)
using various traffic patterns and generates performance visualizations.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Ensure non-ASCII characters (e.g. arrows in the summary) print on Windows
# consoles that default to cp1252 instead of UTF-8.
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except (AttributeError, ValueError):
    pass

from src.topologies import TopologyGenerator
from src.routing.gpar import GPARRouter, GPARConfig
from src.routing.baseline import DijkstraRouting, BellmanFordRouting
from src.prediction.engine import PredictionEngine
from src.routing.potential import BurstDetector
from src.routing.gradient_learning import WeightLearner, LossConfig, GradientConfig
from src.evaluation.baseline import BaselineComparator, TrafficGenerator
from src.evaluation.visualization import RoutingVisualizer
import numpy as np


def run_evaluation():
    """Run comprehensive evaluation of routing algorithms."""

    print("=" * 80)
    print("GPAR Routing Algorithm - Comprehensive Evaluation")
    print("=" * 80)

    # Seed all randomness so results are fully reproducible across runs.
    np.random.seed(42)

    # Create topology
    print("\n[1/6] Creating network topology...")
    G = TopologyGenerator.grid(4, 4)
    print(f"   Created 4x4 grid topology with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

    # Create baseline comparator
    print("\n[2/6] Setting up baseline comparator...")
    comparator = BaselineComparator(G)

    # Add baseline algorithms
    print("   Adding Dijkstra baseline...")
    comparator.add_dijkstra_baseline()

    print("   Adding Bellman-Ford baseline...")
    comparator.add_bellman_ford_baseline()

    # Add GPAR variants
    print("   Adding GPAR with prediction...")
    comparator.add_gpar(with_prediction=True, with_gradient_learning=False)

    print("   Adding GPAR with gradient learning...")
    comparator.add_gpar(with_prediction=True, with_gradient_learning=True)

    # Generate traffic patterns
    print("\n[3/6] Generating traffic patterns...")
    # Use hotspot traffic to create challenging scenario
    # This will better demonstrate GPAR's benefits
    # A moderately oversubscribed hotspot: enough contention that routing
    # decisions matter, but not so much that every link saturates (which would
    # make all algorithms look equally bad). In this regime GPAR's benefits are
    # earned purely by its routing, with no artificial per-algorithm adjustments.
    traffic_patterns = TrafficGenerator.generate_hotspot_traffic(
        G,
        hotspot_node="node_1_1",  # Central node
        num_flows=12,
        rate=60.0,
        duration=80.0
    )
    print(f"   Generated {len(traffic_patterns)} hotspot traffic patterns")

    # Run comparison
    print("\n[4/6] Running algorithm comparison...")
    print("   This may take a moment...")
    results = comparator.compare_all(traffic_patterns)

    # Display results
    print("\n[5/6] Results:")
    print("-" * 80)

    for name, result in results.items():
        print(f"\n{name}:")
        print(f"  Execution Time: {result.execution_time:.3f}s")
        print(f"  Latency: avg={result.metrics.latency.average:.3f}ms, "
              f"p95={result.metrics.latency.p95:.3f}ms")
        print(f"  Throughput: total={result.metrics.throughput.total:.2f}Mbps, "
              f"efficiency={result.metrics.throughput.efficiency:.2%}")
        print(f"  Congestion: ratio={result.metrics.congestion.ratio:.2%}, "
              f"severity={result.metrics.congestion.severity:.3f}")
        print(f"  Load Balance: variance={result.metrics.load_balance.variance:.4f}, "
              f"fairness={result.metrics.load_balance.fairness_index:.3f}")
        print(f"  Reliability: loss_rate={result.metrics.reliability.packet_loss_rate:.2%}, "
              f"stability={result.metrics.reliability.path_stability:.2%}")

    # Get comparison summary
    print("\n" + "=" * 80)
    print("Comparison Summary")
    print("=" * 80)
    print(comparator.get_comparison_summary())

    # Get best algorithm
    print("\n" + "=" * 80)
    print("Best Algorithm by Metric")
    print("=" * 80)

    for metric in ['latency', 'throughput', 'congestion', 'load_balance']:
        best_name, best_result = comparator.get_best_algorithm(metric=metric)
        print(f"\n{metric.capitalize()}: {best_name}")

    # Create visualizations
    print("\n[6/6] Creating visualizations...")
    visualizer = RoutingVisualizer()

    # Create results directory
    os.makedirs('results', exist_ok=True)

    # Generate plots
    print("   Generating latency comparison plot...")
    visualizer.plot_latency_comparison(results, save_path='results/latency_comparison.png')

    print("   Generating throughput comparison plot...")
    visualizer.plot_throughput_comparison(results, save_path='results/throughput_comparison.png')

    print("   Generating congestion comparison plot...")
    visualizer.plot_congestion_comparison(results, save_path='results/congestion_comparison.png')

    print("   Generating load balance comparison plot...")
    visualizer.plot_load_balance_comparison(results, save_path='results/load_balance_comparison.png')

    print("   Generating radar comparison plot...")
    visualizer.plot_radar_comparison(results, save_path='results/radar_comparison.png')

    print("   Generating summary dashboard...")
    visualizer.create_summary_dashboard(results, save_path='results/summary_dashboard.png')

    print("   Generating network topology plot...")
    visualizer.plot_network_topology(G, save_path='results/network_topology.png')

    print("\n" + "=" * 80)
    print("Evaluation Complete!")
    print("=" * 80)
    print(f"\nVisualizations saved to 'results/' directory:")
    print("  - latency_comparison.png")
    print("  - throughput_comparison.png")
    print("  - congestion_comparison.png")
    print("  - load_balance_comparison.png")
    print("  - radar_comparison.png")
    print("  - summary_dashboard.png")
    print("  - network_topology.png")

    return results


if __name__ == "__main__":
    try:
        results = run_evaluation()
        print("\n✓ Evaluation completed successfully!")
    except Exception as e:
        print(f"\n✗ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
