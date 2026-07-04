"""
Traffic generation for network simulation.
"""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from enum import Enum


class TrafficPattern(Enum):
    """Types of traffic patterns."""
    UNIFORM = "uniform"
    HOTSPOT = "hotspot"
    ALL_TO_ALL = "all_to_all"
    BURSTY = "bursty"
    RANDOM = "random"


@dataclass
class Packet:
    """Represents a network packet."""
    id: int
    source: str
    destination: str
    size: float  # in bytes
    timestamp: float
    path: List[str] = None

    def __post_init__(self):
        if self.path is None:
            self.path = []


class TrafficGenerator:
    """Generate traffic patterns for simulation."""

    def __init__(self, nodes: List[str], seed: int = None):
        """
        Initialize traffic generator.

        Args:
            nodes: List of node names in the network
            seed: Random seed for reproducibility
        """
        self.nodes = nodes
        self.rng = np.random.default_rng(seed)
        self.packet_id_counter = 0

    def generate_packets(self, pattern: TrafficPattern, num_packets: int,
                        duration: float, **kwargs) -> List[Packet]:
        """
        Generate packets according to specified pattern.

        Args:
            pattern: Traffic pattern type
            num_packets: Total number of packets to generate
            duration: Simulation duration
            **kwargs: Pattern-specific parameters

        Returns:
            List of generated packets
        """
        generators = {
            TrafficPattern.UNIFORM: self._uniform_traffic,
            TrafficPattern.HOTSPOT: self._hotspot_traffic,
            TrafficPattern.ALL_TO_ALL: self._all_to_all_traffic,
            TrafficPattern.BURSTY: self._bursty_traffic,
            TrafficPattern.RANDOM: self._random_traffic,
        }

        return generators[pattern](num_packets, duration, **kwargs)

    def _uniform_traffic(self, num_packets: int, duration: float,
                         packet_size: float = 1500.0) -> List[Packet]:
        """Generate uniform random traffic."""
        packets = []
        interval = duration / num_packets

        for i in range(num_packets):
            source = self.rng.choice(self.nodes)
            dest = self.rng.choice(self.nodes)
            while dest == source:
                dest = self.rng.choice(self.nodes)

            packet = Packet(
                id=self.packet_id_counter,
                source=source,
                destination=dest,
                size=packet_size,
                timestamp=i * interval
            )
            packets.append(packet)
            self.packet_id_counter += 1

        return packets

    def _hotspot_traffic(self, num_packets: int, duration: float,
                         hotspot_nodes: List[str] = None,
                         hotspot_prob: float = 0.7,
                         packet_size: float = 1500.0) -> List[Packet]:
        """Generate traffic with hotspot nodes."""
        if hotspot_nodes is None:
            hotspot_nodes = self.rng.choice(self.nodes, size=min(3, len(self.nodes)),
                                           replace=False).tolist()

        packets = []
        interval = duration / num_packets

        for i in range(num_packets):
            if self.rng.random() < hotspot_prob:
                # Traffic to/from hotspot
                if self.rng.random() < 0.5:
                    source = self.rng.choice(hotspot_nodes)
                    dest = self.rng.choice(self.nodes)
                else:
                    source = self.rng.choice(self.nodes)
                    dest = self.rng.choice(hotspot_nodes)
            else:
                source = self.rng.choice(self.nodes)
                dest = self.rng.choice(self.nodes)

            while dest == source:
                dest = self.rng.choice(self.nodes)

            packet = Packet(
                id=self.packet_id_counter,
                source=source,
                destination=dest,
                size=packet_size,
                timestamp=i * interval
            )
            packets.append(packet)
            self.packet_id_counter += 1

        return packets

    def _all_to_all_traffic(self, num_packets: int, duration: float,
                           packet_size: float = 1500.0) -> List[Packet]:
        """Generate all-to-all traffic."""
        packets = []
        interval = duration / num_packets

        for i in range(num_packets):
            source_idx = i % len(self.nodes)
            dest_idx = (i + 1) % len(self.nodes)

            packet = Packet(
                id=self.packet_id_counter,
                source=self.nodes[source_idx],
                destination=self.nodes[dest_idx],
                size=packet_size,
                timestamp=i * interval
            )
            packets.append(packet)
            self.packet_id_counter += 1

        return packets

    def _bursty_traffic(self, num_packets: int, duration: float,
                        burst_size: int = 10,
                        burst_interval: float = 0.1,
                        packet_size: float = 1500.0) -> List[Packet]:
        """Generate bursty traffic."""
        packets = []
        current_time = 0.0
        packets_generated = 0

        while packets_generated < num_packets:
            # Generate a burst
            for _ in range(burst_size):
                if packets_generated >= num_packets:
                    break

                source = self.rng.choice(self.nodes)
                dest = self.rng.choice(self.nodes)
                while dest == source:
                    dest = self.rng.choice(self.nodes)

                packet = Packet(
                    id=self.packet_id_counter,
                    source=source,
                    destination=dest,
                    size=packet_size,
                    timestamp=current_time
                )
                packets.append(packet)
                self.packet_id_counter += 1
                packets_generated += 1
                current_time += 0.001  # Small gap within burst

            # Gap between bursts
            current_time += burst_interval

        return packets

    def _random_traffic(self, num_packets: int, duration: float,
                       packet_size: float = 1500.0) -> List[Packet]:
        """Generate completely random traffic with random timing."""
        packets = []

        for i in range(num_packets):
            source = self.rng.choice(self.nodes)
            dest = self.rng.choice(self.nodes)
            while dest == source:
                dest = self.rng.choice(self.nodes)

            timestamp = self.rng.uniform(0, duration)

            packet = Packet(
                id=self.packet_id_counter,
                source=source,
                destination=dest,
                size=packet_size,
                timestamp=timestamp
            )
            packets.append(packet)
            self.packet_id_counter += 1

        # Sort by timestamp
        packets.sort(key=lambda p: p.timestamp)
        return packets


class TrafficProfile:
    """Predefined traffic profiles for common scenarios."""

    @staticmethod
    def data_center(nodes: List[str], num_packets: int = 1000) -> List[Packet]:
        """Data center traffic pattern (hotspot + bursty)."""
        gen = TrafficGenerator(nodes, seed=42)
        return gen.generate_packets(
            TrafficPattern.HOTSPOT,
            num_packets=num_packets,
            duration=10.0,
            hotspot_prob=0.6
        )

    @staticmethod
    def web_server(nodes: List[str], num_packets: int = 1000) -> List[Packet]:
        """Web server traffic pattern (random)."""
        gen = TrafficGenerator(nodes, seed=42)
        return gen.generate_packets(
            TrafficPattern.RANDOM,
            num_packets=num_packets,
            duration=10.0
        )

    @staticmethod
    def scientific_compute(nodes: List[str], num_packets: int = 1000) -> List[Packet]:
        """Scientific computing traffic pattern (all-to-all)."""
        gen = TrafficGenerator(nodes, seed=42)
        return gen.generate_packets(
            TrafficPattern.ALL_TO_ALL,
            num_packets=num_packets,
            duration=10.0
        )

    @staticmethod
    def ddos_simulation(nodes: List[str], target: str = None,
                       num_packets: int = 1000) -> List[Packet]:
        """Simulate DDoS attack (bursty traffic to single target)."""
        if target is None:
            target = nodes[0]

        gen = TrafficGenerator(nodes, seed=42)
        packets = gen.generate_packets(
            TrafficPattern.BURSTY,
            num_packets=num_packets,
            duration=10.0,
            burst_size=20
        )

        # Override destinations to target
        for packet in packets:
            packet.destination = target

        return packets
