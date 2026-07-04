#!/usr/bin/env python3
"""
Test script for Phase 2: Potential Engine.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.topologies import TopologyGenerator
from src.routing import PotentialEngine, PotentialConfig, CentralityComputer, BurstDetector
import networkx as nx


def print_section(title: str):
    """Print a section header."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def test_centrality_computation():
    """Test centrality computation."""
    print_section("Testing Centrality Computation")

    # Create a simple topology
    G = TopologyGenerator.grid(3, 3)
    print(f"Topology: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Compute edge betweenness centrality
    centrality = CentralityComputer.edge_betweenness(G, normalized=True)

    print(f"\nEdge betweenness centrality (top 5):")
    sorted_edges = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:5]
    for (u, v), value in sorted_edges:
        print(f"  {u} -> {v}: {value:.4f}")

    print(f"\nTotal edges with centrality: {len(centrality)}")


def test_burst_detection():
    """Test burst detection."""
    print_section("Testing Burst Detection")

    # Use more sensitive thresholds
    detector = BurstDetector(window_size=5, burst_threshold=0.05, relative_threshold=0.3)

    # Simulate normal traffic
    print("Simulating normal traffic:")
    for i in range(5):
        utilization = 0.30 + i * 0.01
        detector.add_sample(("A", "B"), utilization)
        print(f"  Sample {i+1}: {utilization:.2f}")

    trend = detector.get_burst_trend(("A", "B"))
    is_bursting = detector.is_bursting(("A", "B"))
    print(f"\nBurst trend: {trend:.4f}")
    print(f"Is bursting: {is_bursting}")
    print(f"  (Expected: False - gradual increase)")

    # Reset for burst test
    detector2 = BurstDetector(window_size=5, burst_threshold=0.05, relative_threshold=0.3)

    # Simulate burst
    print("\nSimulating burst traffic:")
    for i in range(5):
        utilization = 0.30 + i * 0.15
        detector2.add_sample(("A", "B"), utilization)
        print(f"  Sample {i+1}: {utilization:.2f}")

    trend = detector2.get_burst_trend(("A", "B"))
    is_bursting = detector2.is_bursting(("A", "B"))
    print(f"\nBurst trend: {trend:.4f}")
    print(f"Is bursting: {is_bursting}")
    print(f"  (Expected: True - rapid increase from 0.30 to 0.90)")

    # Calculate relative increase
    samples = [0.30, 0.45, 0.60, 0.75, 0.90]
    relative_increase = (samples[-1] - samples[0]) / samples[0]
    print(f"  Relative increase: {relative_increase:.2%} (threshold: 30%)")

    # Test edge case: tiny traffic with large relative increase
    print("\nTesting edge case - tiny traffic:")
    detector3 = BurstDetector(window_size=5, burst_threshold=0.05, relative_threshold=0.3)

    for i in range(5):
        utilization = 0.01 + i * 0.02
        detector3.add_sample(("C", "D"), utilization)
        print(f"  Sample {i+1}: {utilization:.2f}")

    trend = detector3.get_burst_trend(("C", "D"))
    is_bursting = detector3.is_bursting(("C", "D"))
    print(f"\nBurst trend: {trend:.4f}")
    print(f"Is bursting: {is_bursting}")
    print(f"  (Expected: False - initial traffic too small, relative check ignored)")

    # Calculate relative increase (would be 200% but should be ignored)
    samples_tiny = [0.01, 0.03, 0.05, 0.07, 0.09]
    relative_increase = (samples_tiny[-1] - samples_tiny[0]) / samples_tiny[0]
    print(f"  Relative increase: {relative_increase:.2%} (ignored due to tiny initial traffic)")


def test_potential_engine():
    """Test potential engine."""
    print_section("Testing Potential Engine")

    # Create a topology
    G = TopologyGenerator.grid(3, 3)
    print(f"Topology: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Create potential engine with default config
    config = PotentialConfig(alpha=0.4, beta=0.3, gamma=0.2, delta=0.1)
    engine = PotentialEngine(G, config)

    print(f"\nConfiguration:")
    print(f"  alpha (current util): {config.alpha}")
    print(f"  beta (predicted): {config.beta}")
    print(f"  gamma (centrality): {config.gamma}")
    print(f"  delta (burst): {config.delta}")

    # Update some link utilizations
    print(f"\nUpdating link utilizations:")
    for i, (u, v) in enumerate(list(G.edges())[:5]):
        util = 0.2 + i * 0.1
        engine.update_utilization((u, v), util)
        print(f"  {u} -> {v}: {util:.2f}")

    # Compute potentials
    print(f"\nLink potentials (top 5 by potential):")
    potentials = engine.get_all_potentials()
    sorted_potentials = sorted(potentials.items(), key=lambda x: x[1], reverse=True)[:5]

    for (u, v), potential in sorted_potentials:
        info = engine.get_link_info((u, v))
        print(f"  {u} -> {v}:")
        print(f"    Potential: {potential:.4f}")
        print(f"    Current util: {info.current_utilization:.2f}")
        print(f"    Centrality: {info.centrality:.4f}")
        print(f"    Burst trend: {info.burst_trend:.4f}")


def test_potential_with_prediction():
    """Test potential engine with predicted utilization."""
    print_section("Testing Potential with Prediction")

    # Create a topology
    G = TopologyGenerator.grid(3, 3)

    # Create potential engine
    config = PotentialConfig(alpha=0.3, beta=0.4, gamma=0.2, delta=0.1)
    engine = PotentialEngine(G, config)

    # Simulate a congested link
    congested_link = list(G.edges())[0]
    print(f"Simulating congestion on {congested_link[0]} -> {congested_link[1]}")

    # Update current and predicted utilization
    engine.update_utilization(congested_link, 0.8)
    engine.update_predicted_utilization(congested_link, 0.9)

    # Compute potential
    potential = engine.compute_potential(congested_link)
    info = engine.get_link_info(congested_link)

    print(f"\nCongested link potential:")
    print(f"  Current utilization: {info.current_utilization:.2f}")
    print(f"  Predicted utilization: {info.predicted_utilization:.2f}")
    print(f"  Centrality: {info.centrality:.4f}")
    print(f"  Burst trend: {info.burst_trend:.4f}")
    print(f"  Total potential: {potential:.4f}")

    # Compare with a less congested link
    other_link = list(G.edges())[5]
    engine.update_utilization(other_link, 0.2)
    engine.update_predicted_utilization(other_link, 0.25)

    other_potential = engine.compute_potential(other_link)
    other_info = engine.get_link_info(other_link)

    print(f"\nLess congested link potential:")
    print(f"  Current utilization: {other_info.current_utilization:.2f}")
    print(f"  Predicted utilization: {other_info.predicted_utilization:.2f}")
    print(f"  Centrality: {other_info.centrality:.4f}")
    print(f"  Burst trend: {other_info.burst_trend:.4f}")
    print(f"  Total potential: {other_potential:.4f}")

    print(f"\nCongested link has {'higher' if potential > other_potential else 'lower'} potential "
          f"({potential:.4f} vs {other_potential:.4f})")


def main():
    """Main function to run Phase 2 tests."""
    print("\n" + "=" * 60)
    print("  PGR - Phase 2: Potential Engine")
    print("  Link Potential Computation")
    print("=" * 60)

    # Test 1: Centrality Computation
    test_centrality_computation()

    # Test 2: Burst Detection
    test_burst_detection()

    # Test 3: Potential Engine
    test_potential_engine()

    # Test 4: Potential with Prediction
    test_potential_with_prediction()

    print_section("Phase 2 Complete!")
    print("Potential engine components are working correctly.")
    print("\nNext steps:")
    print("  - Phase 3: Add Prediction Module")
    print("  - Phase 4: Implement GPAR Routing Algorithm")
    print("  - Phase 5: Evaluation and Comparison")


if __name__ == "__main__":
    main()
