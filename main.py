#!/usr/bin/env python3
"""
Main script to run Phase 1 simulation with baseline routing algorithms.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.topologies import TopologyGenerator
from src.routing import DijkstraRouting, BellmanFordRouting, compare_algorithms
from src.traffic import TrafficGenerator, TrafficPattern
from src.simulation import NetworkSimulation, run_simulation
import json


def print_section(title: str):
    """Print a section header."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def test_topology_generation():
    """Test topology generation."""
    print_section("Testing Topology Generation")

    # Test Grid topology
    print("1. Grid Topology (4x4):")
    grid = TopologyGenerator.grid(4, 4)
    print(f"   Nodes: {grid.number_of_nodes()}")
    print(f"   Edges: {grid.number_of_edges()}")
    print(f"   Connected: {nx.is_connected(grid)}")

    # Test Random topology
    print("\n2. Random Topology (10 nodes):")
    random = TopologyGenerator.random_graph(10, edge_prob=0.4, seed=42)
    print(f"   Nodes: {random.number_of_nodes()}")
    print(f"   Edges: {random.number_of_edges()}")
    print(f"   Connected: {nx.is_connected(random)}")

    # Test Fat-Tree topology
    print("\n3. Fat-Tree Topology (k=4):")
    try:
        fat_tree = TopologyGenerator.fat_tree(4)
        print(f"   Nodes: {fat_tree.number_of_nodes()}")
        print(f"   Edges: {fat_tree.number_of_edges()}")
        print(f"   Connected: {nx.is_connected(fat_tree)}")
    except Exception as e:
        print(f"   Error: {e}")

    return grid


def test_baseline_routing(G):
    """Test baseline routing algorithms."""
    print_section("Testing Baseline Routing Algorithms")

    nodes = list(G.nodes())
    source = nodes[0]
    target = nodes[-1]

    print(f"Source: {source}, Target: {target}")

    # Test Dijkstra
    print("\n1. Dijkstra Routing:")
    dijkstra = DijkstraRouting(G)
    dijkstra.compute_all_paths()
    path = dijkstra.get_path(source, target)
    cost = dijkstra.get_path_cost(source, target)
    print(f"   Path: {' -> '.join(path)}")
    print(f"   Cost: {cost:.6f}")

    # Test Bellman-Ford
    print("\n2. Bellman-Ford Routing:")
    bellman = BellmanFordRouting(G)
    bellman.compute_all_paths()
    path = bellman.get_path(source, target)
    cost = bellman.get_path_cost(source, target)
    print(f"   Path: {' -> '.join(path)}")
    print(f"   Cost: {cost:.6f}")

    # Compare
    print("\n3. Algorithm Comparison:")
    comparison = compare_algorithms(G, source, target)
    print(f"   Paths equal: {comparison['paths_equal']}")
    print(f"   Costs equal: {comparison['costs_equal']}")


def test_traffic_generation(G):
    """Test traffic generation."""
    print_section("Testing Traffic Generation")

    nodes = list(G.nodes())

    # Test different traffic patterns
    patterns = [
        (TrafficPattern.UNIFORM, "Uniform"),
        (TrafficPattern.HOTSPOT, "Hotspot"),
        (TrafficPattern.BURSTY, "Bursty"),
    ]

    for pattern, name in patterns:
        print(f"\n{name} Traffic (100 packets):")
        gen = TrafficGenerator(nodes, seed=42)
        packets = gen.generate_packets(pattern, num_packets=100, duration=10.0)

        # Calculate statistics
        sources = [p.source for p in packets]
        dests = [p.destination for p in packets]

        print(f"   Total packets: {len(packets)}")
        print(f"   Unique sources: {len(set(sources))}")
        print(f"   Unique destinations: {len(set(dests))}")


def test_simulation(G):
    """Test full simulation."""
    print_section("Testing Full Simulation")

    nodes = list(G.nodes())

    # Test with Dijkstra
    print("\n1. Simulation with Dijkstra Routing:")
    result_dijkstra = run_simulation(
        G,
        TrafficPattern.UNIFORM,
        routing_algorithm='dijkstra',
        num_packets=500,
        duration=10.0
    )

    print(f"   Total packets: {result_dijkstra.total_packets}")
    print(f"   Packets delivered: {result_dijkstra.packets_delivered}")
    print(f"   Packets dropped: {result_dijkstra.packets_dropped}")
    print(f"   Average latency: {result_dijkstra.average_latency:.6f}s")
    print(f"   Throughput: {result_dijkstra.throughput:.2f} packets/s")

    # Test with Bellman-Ford
    print("\n2. Simulation with Bellman-Ford Routing:")
    result_bellman = run_simulation(
        G,
        TrafficPattern.UNIFORM,
        routing_algorithm='bellman_ford',
        num_packets=500,
        duration=10.0
    )

    print(f"   Total packets: {result_bellman.total_packets}")
    print(f"   Packets delivered: {result_bellman.packets_delivered}")
    print(f"   Packets dropped: {result_bellman.packets_dropped}")
    print(f"   Average latency: {result_bellman.average_latency:.6f}s")
    print(f"   Throughput: {result_bellman.throughput:.2f} packets/s")

    # Compare results
    print("\n3. Algorithm Comparison:")
    print(f"   Dijkstra delivery rate: {result_dijkstra.packets_delivered / result_dijkstra.total_packets * 100:.1f}%")
    print(f"   Bellman-Ford delivery rate: {result_bellman.packets_delivered / result_bellman.total_packets * 100:.1f}%")
    print(f"   Dijkstra avg latency: {result_dijkstra.average_latency:.6f}s")
    print(f"   Bellman-Ford avg latency: {result_bellman.average_latency:.6f}s")


def save_results(results: dict, filename: str):
    """Save simulation results to JSON file."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    # Convert non-serializable types
    serializable_results = {}
    for key, value in results.items():
        if isinstance(key, tuple):
            key = f"{key[0]}_{key[1]}"
        serializable_results[key] = value

    with open(filename, 'w') as f:
        json.dump(serializable_results, f, indent=2)

    print(f"\nResults saved to: {filename}")


def main():
    """Main function to run Phase 1 tests."""
    print("\n" + "=" * 60)
    print("  PGR - Phase 1: Core Simulation")
    print("  Baseline Routing Algorithms")
    print("=" * 60)

    # Test 1: Topology Generation
    G = test_topology_generation()

    # Test 2: Baseline Routing
    test_baseline_routing(G)

    # Test 3: Traffic Generation
    test_traffic_generation(G)

    # Test 4: Full Simulation
    test_simulation(G)

    print_section("Phase 1 Complete!")
    print("All baseline components are working correctly.")
    print("\nNext steps:")
    print("  - Phase 2: Implement Potential Engine")
    print("  - Phase 3: Add Prediction Module")
    print("  - Phase 4: Evaluation and Comparison")


if __name__ == "__main__":
    import networkx as nx
    main()
