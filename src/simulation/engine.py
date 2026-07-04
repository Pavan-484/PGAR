"""
Core network simulation engine.
"""

import networkx as nx
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import time
import numpy as np

from src.routing.baseline import DijkstraRouting, BellmanFordRouting
from src.traffic.generator import Packet, TrafficGenerator, TrafficPattern


@dataclass
class LinkState:
    """State of a network link."""
    capacity: float
    current_load: float = 0.0
    queue_length: int = 0
    packets_dropped: int = 0
    total_packets: int = 0
    utilization: float = 0.0

    @property
    def available_capacity(self) -> float:
        return max(0, self.capacity - self.current_load)

    def update_utilization(self):
        self.utilization = self.current_load / self.capacity if self.capacity > 0 else 0


@dataclass
class NodeState:
    """State of a network node."""
    packets_processed: int = 0
    packets_forwarded: int = 0
    total_processing_time: float = 0.0


@dataclass
class SimulationResult:
    """Results of a simulation run."""
    total_packets: int = 0
    packets_delivered: int = 0
    packets_dropped: int = 0
    total_latency: float = 0.0
    average_latency: float = 0.0
    throughput: float = 0.0
    link_utilizations: Dict[Tuple[str, str], float] = field(default_factory=dict)
    path_lengths: List[int] = field(default_factory=list)


class NetworkSimulation:
    """Core network simulation engine."""

    def __init__(self, G: nx.Graph, routing_algorithm: str = 'dijkstra'):
        """
        Initialize network simulation.

        Args:
            G: Network topology graph
            routing_algorithm: 'dijkstra' or 'bellman_ford'
        """
        self.G = G
        self.nodes = list(G.nodes())
        self.edges = list(G.edges())

        # Initialize link states
        self.link_states: Dict[Tuple[str, str], LinkState] = {}
        for u, v in self.edges:
            capacity = G.edges[u, v].get('capacity', 10.0)
            self.link_states[(u, v)] = LinkState(capacity=capacity)
            self.link_states[(v, u)] = LinkState(capacity=capacity)

        # Initialize node states
        self.node_states: Dict[str, NodeState] = {
            node: NodeState() for node in self.nodes
        }

        # Setup routing
        if routing_algorithm == 'dijkstra':
            self.routing = DijkstraRouting(G)
        elif routing_algorithm == 'bellman_ford':
            self.routing = BellmanFordRouting(G)
        else:
            raise ValueError(f"Unknown routing algorithm: {routing_algorithm}")

        self.routing.compute_all_paths()

        # Simulation state
        self.current_time = 0.0
        self.event_queue: List[Tuple[float, str, dict]] = []

    def reset(self):
        """Reset simulation state."""
        self.current_time = 0.0
        self.event_queue = []

        for link_state in self.link_states.values():
            link_state.current_load = 0.0
            link_state.queue_length = 0
            link_state.packets_dropped = 0
            link_state.total_packets = 0
            link_state.utilization = 0.0

        for node_state in self.node_states.values():
            node_state.packets_processed = 0
            node_state.packets_forwarded = 0
            node_state.total_processing_time = 0.0

    def add_packet(self, packet: Packet):
        """Add a packet to the simulation."""
        # Get path for this packet
        path = self.routing.get_path(packet.source, packet.destination)
        packet.path = path

        if not path or len(path) < 2:
            return False

        # Schedule packet arrival at first hop
        self.event_queue.append((packet.timestamp, 'packet_arrival', {
            'packet': packet,
            'current_hop': 0
        }))

        # Sort event queue by time
        self.event_queue.sort(key=lambda x: x[0])
        return True

    def run(self, duration: float) -> SimulationResult:
        """
        Run simulation for specified duration.

        Args:
            duration: Simulation duration in seconds

        Returns:
            SimulationResult with metrics
        """
        # Reset state but preserve event queue
        saved_queue = self.event_queue
        self.current_time = 0.0
        self.event_queue = saved_queue

        for link_state in self.link_states.values():
            link_state.current_load = 0.0
            link_state.queue_length = 0
            link_state.packets_dropped = 0
            link_state.total_packets = 0
            link_state.utilization = 0.0

        for node_state in self.node_states.values():
            node_state.packets_processed = 0
            node_state.packets_forwarded = 0
            node_state.total_processing_time = 0.0

        result = SimulationResult()

        while self.event_queue and self.current_time < duration:
            event_time, event_type, event_data = self.event_queue.pop(0)
            self.current_time = event_time

            if event_type == 'packet_arrival':
                self._handle_packet_arrival(event_data, result)
            elif event_type == 'packet_forward':
                self._handle_packet_forward(event_data, result)
            elif event_type == 'link_release':
                self._handle_link_release(event_data)

        # Calculate final metrics
        result.total_packets = result.packets_delivered + result.packets_dropped
        result.average_latency = (result.total_latency / result.packets_delivered
                                  if result.packets_delivered > 0 else 0)
        result.throughput = result.packets_delivered / duration if duration > 0 else 0

        # Collect link utilizations
        for (u, v), state in self.link_states.items():
            if u < v:  # Only count each link once
                result.link_utilizations[(u, v)] = state.utilization

        return result

    def _handle_packet_arrival(self, event_data: dict, result: SimulationResult):
        """Handle packet arrival at a node."""
        packet = event_data['packet']
        current_hop = event_data['current_hop']

        if current_hop >= len(packet.path) - 1:
            # Packet reached destination
            result.packets_delivered += 1
            latency = self.current_time - packet.timestamp
            result.total_latency += latency
            result.path_lengths.append(len(packet.path))
            return

        current_node = packet.path[current_hop]
        next_node = packet.path[current_hop + 1]

        # Check link capacity
        link_key = (current_node, next_node)
        if link_key not in self.link_states:
            result.packets_dropped += 1
            return

        link_state = self.link_states[link_key]
        link_delay = self.G.edges[current_node, next_node].get('delay', 0.001)

        # Simulate congestion
        if link_state.current_load >= link_state.capacity:
            link_state.packets_dropped += 1
            result.packets_dropped += 1
            return

        # Update link state
        link_state.current_load += packet.size / 1000000.0  # Convert to Mbps
        link_state.total_packets += 1
        link_state.queue_length += 1
        link_state.update_utilization()

        # Schedule packet forwarding
        forward_time = self.current_time + link_delay
        self.event_queue.append((forward_time, 'packet_forward', {
            'packet': packet,
            'current_hop': current_hop,
            'link': link_key
        }))

        # Schedule link capacity release
        release_time = forward_time + (packet.size / 1000000.0) / link_state.capacity
        self.event_queue.append((release_time, 'link_release', {
            'link': link_key,
            'size': packet.size / 1000000.0
        }))

        self.event_queue.sort(key=lambda x: x[0])

    def _handle_packet_forward(self, event_data: dict, result: SimulationResult):
        """Handle packet forwarding to next hop."""
        packet = event_data['packet']
        current_hop = event_data['current_hop']
        link_key = event_data['link']

        # Update link state
        if link_key in self.link_states:
            self.link_states[link_key].queue_length -= 1

        # Move to next hop
        next_hop = current_hop + 1

        if next_hop >= len(packet.path) - 1:
            # Packet reached destination
            result.packets_delivered += 1
            latency = self.current_time - packet.timestamp
            result.total_latency += latency
            result.path_lengths.append(len(packet.path))
        else:
            # Schedule arrival at next hop
            self.event_queue.append((self.current_time, 'packet_arrival', {
                'packet': packet,
                'current_hop': next_hop
            }))
            self.event_queue.sort(key=lambda x: x[0])

    def _handle_link_release(self, event_data: dict):
        """Handle link capacity release after packet transmission."""
        link_key = event_data['link']
        size = event_data['size']

        if link_key in self.link_states:
            self.link_states[link_key].current_load -= size
            self.link_states[link_key].update_utilization()

    def get_link_utilization(self, u: str, v: str) -> float:
        """Get current utilization of a link."""
        link_key = (u, v)
        if link_key in self.link_states:
            return self.link_states[link_key].utilization
        return 0.0

    def get_all_link_utilizations(self) -> Dict[Tuple[str, str], float]:
        """Get utilizations of all links."""
        return {(u, v): state.utilization
                for (u, v), state in self.link_states.items()
                if u < v}


def run_simulation(topology: nx.Graph, traffic_pattern: TrafficPattern,
                   routing_algorithm: str = 'dijkstra',
                   num_packets: int = 1000,
                   duration: float = 10.0) -> SimulationResult:
    """
    Convenience function to run a complete simulation.

    Args:
        topology: Network topology
        traffic_pattern: Type of traffic pattern
        routing_algorithm: Routing algorithm to use
        num_packets: Number of packets to generate
        duration: Simulation duration

    Returns:
        SimulationResult with metrics
    """
    # Create simulation
    sim = NetworkSimulation(topology, routing_algorithm)

    # Generate traffic
    nodes = list(topology.nodes())
    traffic_gen = TrafficGenerator(nodes, seed=42)
    packets = traffic_gen.generate_packets(
        traffic_pattern,
        num_packets=num_packets,
        duration=duration
    )

    # Add packets to simulation
    for packet in packets:
        sim.add_packet(packet)

    # Run simulation
    return sim.run(duration)
