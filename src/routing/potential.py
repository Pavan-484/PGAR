"""
Potential-based routing engine.
Computes dynamic potential values for network links.
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import deque


@dataclass
class PotentialConfig:
    """Configuration for potential computation."""
    alpha: float = 0.4  # Weight for current utilization
    beta: float = 0.3   # Weight for predicted utilization
    gamma: float = 0.05  # Weight for centrality (reduced for grid topology)
    delta: float = 0.25  # Weight for burst trend


@dataclass
class LinkPotential:
    """Potential value for a network link."""
    current_utilization: float = 0.0
    predicted_utilization: float = 0.0
    centrality: float = 0.0
    burst_trend: float = 0.0
    potential: float = 0.0

    def update(self, config: PotentialConfig):
        """Update potential value using weighted sum."""
        self.potential = (
            config.alpha * self.current_utilization +
            config.beta * self.predicted_utilization +
            config.gamma * self.centrality +
            config.delta * self.burst_trend
        )


class CentralityComputer:
    """Compute graph centrality metrics."""

    @staticmethod
    def betweenness_centrality(G: nx.Graph, normalized: bool = True) -> Dict[Tuple[str, str], float]:
        """
        Compute betweenness centrality for all edges.

        Args:
            G: Network topology graph
            normalized: Whether to normalize centrality values

        Returns:
            Dictionary mapping (u, v) edge tuples to centrality values
        """
        # Compute node betweenness centrality
        node_centrality = nx.betweenness_centrality(G, normalized=normalized)

        # Edge centrality is average of endpoint centralities
        edge_centrality = {}
        for u, v in G.edges():
            edge_centrality[(u, v)] = (node_centrality[u] + node_centrality[v]) / 2.0
            edge_centrality[(v, u)] = edge_centrality[(u, v)]

        return edge_centrality

    @staticmethod
    def edge_betweenness(G: nx.Graph, normalized: bool = True) -> Dict[Tuple[str, str], float]:
        """
        Compute edge betweenness centrality directly.

        Args:
            G: Network topology graph
            normalized: Whether to normalize centrality values

        Returns:
            Dictionary mapping (u, v) edge tuples to centrality values
        """
        edge_centrality = nx.edge_betweenness_centrality(G, normalized=normalized)

        # Ensure both directions are present
        result = {}
        for (u, v), value in edge_centrality.items():
            result[(u, v)] = value
            result[(v, u)] = value

        return result


class BurstDetector:
    """Detect traffic bursts on network links."""

    def __init__(self, window_size: int = 10, burst_threshold: float = 0.05,
                 relative_threshold: float = 0.3):
        """
        Initialize burst detector.

        Args:
            window_size: Number of samples to consider for trend
            burst_threshold: Minimum trend to detect burst (default: 0.05)
            relative_threshold: Minimum relative increase to detect burst (default: 0.3)
        """
        self.window_size = window_size
        self.burst_threshold = burst_threshold
        self.relative_threshold = relative_threshold
        self.history: Dict[Tuple[str, str], deque] = {}

    def add_sample(self, link: Tuple[str, str], utilization: float):
        """Add a utilization sample for a link."""
        if link not in self.history:
            self.history[link] = deque(maxlen=self.window_size)

        self.history[link].append(utilization)

    def get_burst_trend(self, link: Tuple[str, str]) -> float:
        """
        Get burst trend for a link using polynomial fitting for smoothing.

        Uses normalized time axis [0, 1] for stability across different window sizes.
        The trend represents the total change in utilization over the entire window,
        making it independent of window size and suitable for threshold-based decisions.

        Note: Trend magnitude depends on traffic scaling (0.0 to 1.0 range),
        but burst detection is threshold-based, so relative behavior matters more
        than absolute values.

        Returns:
            Rate of change in utilization (positive = increasing traffic)
        """
        if link not in self.history or len(self.history[link]) < 3:
            return 0.0

        samples = list(self.history[link])
        n = len(samples)

        # Use normalized time axis [0, 1] for stability
        # This makes trend independent of window size
        x = np.linspace(0, 1, n)
        y = np.array(samples)

        # Fit degree 1 polynomial (line) and get slope
        # Slope represents total change over the window
        slope = np.polyfit(x, y, 1)[0]
        return max(0.0, slope)

    def is_bursting(self, link: Tuple[str, str]) -> bool:
        """
        Check if a link is currently experiencing a burst.

        Uses two criteria:
        1. Trend exceeds threshold (absolute increase rate)
        2. Relative increase exceeds threshold (percentage increase)

        Edge case handling:
        - Requires minimum 3 samples for reliable trend detection
        - Ignores both trend and relative checks if initial traffic is too small (< 0.1)

        Returns:
            True if utilization is increasing rapidly
        """
        if link not in self.history or len(self.history[link]) < 3:
            return False

        samples = list(self.history[link])
        initial = samples[0]
        latest = samples[-1]

        # Skip burst detection if initial traffic is too small
        # This prevents false positives from tiny traffic spikes
        if initial < 0.1:
            return False

        # Check trend (absolute increase rate)
        trend = self.get_burst_trend(link)
        trend_burst = trend > self.burst_threshold

        # Check relative increase (percentage)
        relative_increase = (latest - initial) / initial
        relative_burst = relative_increase > self.relative_threshold

        return trend_burst or relative_burst


class PotentialEngine:
    """Main potential-based routing engine."""

    def __init__(self, G: nx.Graph, config: Optional[PotentialConfig] = None):
        """
        Initialize potential engine.

        Args:
            G: Network topology graph
            config: Potential computation configuration
        """
        self.G = G
        self.config = config or PotentialConfig()

        # Initialize link potentials
        self.link_potentials: Dict[Tuple[str, str], LinkPotential] = {}
        for u, v in G.edges():
            self.link_potentials[(u, v)] = LinkPotential()
            self.link_potentials[(v, u)] = LinkPotential()

        # Compute centrality (static)
        self.centrality = CentralityComputer.edge_betweenness(G, normalized=True)

        # Initialize burst detector
        self.burst_detector = BurstDetector()

        # Update centrality in link potentials
        self._update_centrality()

    def _update_centrality(self):
        """Update centrality values in link potentials."""
        for (u, v), potential in self.link_potentials.items():
            if (u, v) in self.centrality:
                potential.centrality = self.centrality[(u, v)]

    def update_utilization(self, link: Tuple[str, str], utilization: float):
        """
        Update current utilization for a link.

        Args:
            link: Edge tuple (u, v)
            utilization: Current link utilization (0.0 to 1.0)
        """
        if link not in self.link_potentials:
            return

        self.link_potentials[link].current_utilization = utilization

        # Add to burst detector
        self.burst_detector.add_sample(link, utilization)

    def update_predicted_utilization(self, link: Tuple[str, str], predicted: float):
        """
        Update predicted utilization for a link.

        Args:
            link: Edge tuple (u, v)
            predicted: Predicted link utilization (0.0 to 1.0)
        """
        if link not in self.link_potentials:
            return

        self.link_potentials[link].predicted_utilization = predicted

    def compute_potential(self, link: Tuple[str, str]) -> float:
        """
        Compute potential value for a link.

        Args:
            link: Edge tuple (u, v)

        Returns:
            Potential value (lower is better for routing)
        """
        if link not in self.link_potentials:
            return 1.0

        # Update burst trend
        self.link_potentials[link].burst_trend = self.burst_detector.get_burst_trend(link)

        # Compute potential
        self.link_potentials[link].update(self.config)

        return self.link_potentials[link].potential

    def get_all_potentials(self) -> Dict[Tuple[str, str], float]:
        """
        Get potential values for all links.

        Returns:
            Dictionary mapping (u, v) edge tuples to potential values
        """
        potentials = {}
        for link in self.link_potentials:
            potentials[link] = self.compute_potential(link)
        return potentials

    def get_link_info(self, link: Tuple[str, str]) -> Optional[LinkPotential]:
        """Get detailed information about a link's potential."""
        if link not in self.link_potentials:
            return None

        # Ensure potential is up to date
        self.compute_potential(link)

        return self.link_potentials[link]
