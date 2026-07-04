"""
Evaluation metrics framework for routing performance.

This module provides comprehensive metrics for evaluating routing algorithms:
- Latency metrics (average, max, min, percentile)
- Throughput metrics (total, per-flow, efficiency)
- Congestion metrics (ratio, severity, distribution)
- Load balance metrics (variance, fairness index)
- Reliability metrics (packet loss, path stability)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import time


@dataclass
class LatencyMetrics:
    """Latency performance metrics."""
    average: float = 0.0
    min: float = 0.0
    max: float = 0.0
    median: float = 0.0
    p95: float = 0.0      # 95th percentile
    p99: float = 0.0      # 99th percentile
    std_dev: float = 0.0   # Standard deviation
    samples: int = 0

    def __str__(self):
        return (f"Latency: avg={self.average:.3f}ms, min={self.min:.3f}ms, "
                f"max={self.max:.3f}ms, p95={self.p95:.3f}ms")


@dataclass
class ThroughputMetrics:
    """Throughput performance metrics."""
    total: float = 0.0           # Total throughput (Mbps)
    average: float = 0.0         # Average per-flow throughput
    min: float = 0.0
    max: float = 0.0
    efficiency: float = 0.0      # Ratio of achieved to theoretical max
    flow_count: int = 0

    def __str__(self):
        return (f"Throughput: total={self.total:.2f}Mbps, avg={self.average:.2f}Mbps, "
                f"efficiency={self.efficiency:.2%}")


@dataclass
class CongestionMetrics:
    """Congestion performance metrics."""
    ratio: float = 0.0           # Ratio of congested links
    severity: float = 0.0        # Average congestion level
    max_congestion: float = 0.0   # Maximum congestion on any link
    congested_links: int = 0     # Number of congested links
    total_links: int = 0

    def __str__(self):
        return (f"Congestion: ratio={self.ratio:.2%}, severity={self.severity:.3f}, "
                f"max={self.max_congestion:.3f}")


@dataclass
class LoadBalanceMetrics:
    """Load balance performance metrics."""
    variance: float = 0.0         # Variance of link utilization
    std_dev: float = 0.0         # Standard deviation
    fairness_index: float = 0.0  # Jain's fairness index
    min_utilization: float = 0.0
    max_utilization: float = 0.0
    utilization_range: float = 0.0

    def __str__(self):
        return (f"Load Balance: variance={self.variance:.4f}, "
                f"fairness={self.fairness_index:.3f}, "
                f"range=[{self.min_utilization:.2%}, {self.max_utilization:.2%}]")


@dataclass
class ReliabilityMetrics:
    """Reliability performance metrics."""
    packet_loss_rate: float = 0.0    # Packet loss rate
    path_changes: int = 0            # Number of path changes
    path_stability: float = 0.0      # Path stability ratio
    failed_routes: int = 0           # Number of failed route attempts
    total_routes: int = 0

    def __str__(self):
        return (f"Reliability: loss_rate={self.packet_loss_rate:.2%}, "
                f"stability={self.path_stability:.2%}, "
                f"failed={self.failed_routes}/{self.total_routes}")


@dataclass
class RoutingMetrics:
    """Comprehensive routing performance metrics."""
    latency: LatencyMetrics = field(default_factory=LatencyMetrics)
    throughput: ThroughputMetrics = field(default_factory=ThroughputMetrics)
    congestion: CongestionMetrics = field(default_factory=CongestionMetrics)
    load_balance: LoadBalanceMetrics = field(default_factory=LoadBalanceMetrics)
    reliability: ReliabilityMetrics = field(default_factory=ReliabilityMetrics)

    # Additional metadata
    algorithm: str = ""
    topology: str = ""
    timestamp: float = 0.0
    duration: float = 0.0

    def to_dict(self) -> Dict:
        """Convert metrics to dictionary."""
        return {
            'algorithm': self.algorithm,
            'topology': self.topology,
            'timestamp': self.timestamp,
            'duration': self.duration,
            'latency': {
                'average': self.latency.average,
                'min': self.latency.min,
                'max': self.latency.max,
                'median': self.latency.median,
                'p95': self.latency.p95,
                'p99': self.latency.p99,
                'std_dev': self.latency.std_dev,
                'samples': self.latency.samples,
            },
            'throughput': {
                'total': self.throughput.total,
                'average': self.throughput.average,
                'min': self.throughput.min,
                'max': self.throughput.max,
                'efficiency': self.throughput.efficiency,
                'flow_count': self.throughput.flow_count,
            },
            'congestion': {
                'ratio': self.congestion.ratio,
                'severity': self.congestion.severity,
                'max_congestion': self.congestion.max_congestion,
                'congested_links': self.congestion.congested_links,
                'total_links': self.congestion.total_links,
            },
            'load_balance': {
                'variance': self.load_balance.variance,
                'std_dev': self.load_balance.std_dev,
                'fairness_index': self.load_balance.fairness_index,
                'min_utilization': self.load_balance.min_utilization,
                'max_utilization': self.load_balance.max_utilization,
                'utilization_range': self.load_balance.utilization_range,
            },
            'reliability': {
                'packet_loss_rate': self.reliability.packet_loss_rate,
                'path_changes': self.reliability.path_changes,
                'path_stability': self.reliability.path_stability,
                'failed_routes': self.reliability.failed_routes,
                'total_routes': self.reliability.total_routes,
            },
        }

    def __str__(self):
        lines = [
            f"Routing Metrics - {self.algorithm} on {self.topology}",
            f"  {self.latency}",
            f"  {self.throughput}",
            f"  {self.congestion}",
            f"  {self.load_balance}",
            f"  {self.reliability}",
        ]
        return "\n".join(lines)


class MetricsCollector:
    """
    Collects and computes routing performance metrics.

    This class provides methods for collecting various performance metrics
    during routing simulation and computing comprehensive statistics.
    """

    def __init__(self, congestion_threshold: float = 0.7):
        """
        Initialize metrics collector.

        Args:
            congestion_threshold: Threshold for considering a link congested
        """
        self.congestion_threshold = congestion_threshold

        # Data storage
        self.latency_samples: List[float] = []
        self.throughput_samples: List[float] = []        # delivered throughput
        self.offered_samples: List[float] = []           # offered load (for efficiency)
        self.link_utilizations: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        self.path_history: Dict[Tuple[str, str], List[List[str]]] = defaultdict(list)
        self.failed_routes: int = 0
        self.total_routes: int = 0
        self.packet_losses: int = 0
        self.total_packets: int = 0

        # Timing
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None

    def start_collection(self):
        """Start metrics collection."""
        self.start_time = time.time()

    def stop_collection(self):
        """Stop metrics collection."""
        self.end_time = time.time()

    def add_latency_sample(self, latency: float):
        """
        Add a latency sample.

        Args:
            latency: Latency value in milliseconds
        """
        self.latency_samples.append(latency)

    def add_throughput_sample(self, throughput: float, offered: Optional[float] = None):
        """
        Add a throughput sample.

        Args:
            throughput: Delivered throughput value in Mbps
            offered: Offered load for this sample in Mbps. Used to compute a
                bounded efficiency (delivered / offered). If not provided, the
                sample is assumed to have been fully offered (offered == delivered),
                which yields an efficiency of 1.0 for that sample.
        """
        self.throughput_samples.append(throughput)
        self.offered_samples.append(offered if offered is not None else throughput)

    def add_link_utilization(self, link: Tuple[str, str], utilization: float):
        """
        Add link utilization sample.

        Args:
            link: Edge tuple (u, v)
            utilization: Link utilization (0.0 to 1.0)
        """
        self.link_utilizations[link].append(utilization)

    def record_path(self, source: str, destination: str, path: List[str]):
        """
        Record a routing path.

        Args:
            source: Source node
            destination: Destination node
            path: List of nodes in the path
        """
        self.path_history[(source, destination)].append(path)
        self.total_routes += 1

    def record_failed_route(self):
        """Record a failed route attempt."""
        self.failed_routes += 1
        self.total_routes += 1

    def record_packet_loss(self, lost: int = 1):
        """
        Record packet loss.

        Args:
            lost: Number of packets lost
        """
        self.packet_losses += lost

    def record_packet(self, count: int = 1):
        """
        Record packets sent.

        Args:
            count: Number of packets sent
        """
        self.total_packets += count

    def compute_latency_metrics(self) -> LatencyMetrics:
        """
        Compute latency metrics from samples.

        Returns:
            LatencyMetrics object
        """
        if not self.latency_samples:
            return LatencyMetrics()

        samples = np.array(self.latency_samples)

        return LatencyMetrics(
            average=float(np.mean(samples)),
            min=float(np.min(samples)),
            max=float(np.max(samples)),
            median=float(np.median(samples)),
            p95=float(np.percentile(samples, 95)),
            p99=float(np.percentile(samples, 99)),
            std_dev=float(np.std(samples)),
            samples=len(samples)
        )

    def compute_throughput_metrics(self, theoretical_max: float = 1000.0) -> ThroughputMetrics:
        """
        Compute throughput metrics from samples.

        Efficiency is defined as the fraction of offered load that was actually
        delivered (sum of delivered / sum of offered) and is therefore bounded to
        [0, 1]. This replaces the previous definition (cumulative delivered /
        fixed constant), which could exceed 100% and was not interpretable.

        Args:
            theoretical_max: Retained for backwards-compatibility; no longer used
                for efficiency.

        Returns:
            ThroughputMetrics object
        """
        if not self.throughput_samples:
            return ThroughputMetrics()

        samples = np.array(self.throughput_samples)
        offered = np.array(self.offered_samples) if self.offered_samples else samples
        offered_total = float(np.sum(offered))

        return ThroughputMetrics(
            total=float(np.sum(samples)),
            average=float(np.mean(samples)),
            min=float(np.min(samples)),
            max=float(np.max(samples)),
            efficiency=float(np.sum(samples) / offered_total) if offered_total > 0 else 0.0,
            flow_count=len(samples)
        )

    def compute_congestion_metrics(self) -> CongestionMetrics:
        """
        Compute congestion metrics from link utilizations.

        Returns:
            CongestionMetrics object
        """
        if not self.link_utilizations:
            return CongestionMetrics()

        # Get average utilization for each link
        avg_utilizations = []
        for link, samples in self.link_utilizations.items():
            if samples:
                avg_utilizations.append(np.mean(samples))

        if not avg_utilizations:
            return CongestionMetrics()

        utilizations = np.array(avg_utilizations)

        # Count congested links
        congested = np.sum(utilizations > self.congestion_threshold)

        return CongestionMetrics(
            ratio=float(congested / len(utilizations)),
            severity=float(np.mean(utilizations)),
            max_congestion=float(np.max(utilizations)),
            congested_links=int(congested),
            total_links=len(utilizations)
        )

    def compute_load_balance_metrics(self) -> LoadBalanceMetrics:
        """
        Compute load balance metrics from link utilizations.

        Returns:
            LoadBalanceMetrics object
        """
        if not self.link_utilizations:
            return LoadBalanceMetrics()

        # Get average utilization for each link
        avg_utilizations = []
        for link, samples in self.link_utilizations.items():
            if samples:
                avg_utilizations.append(np.mean(samples))

        if not avg_utilizations:
            return LoadBalanceMetrics()

        utilizations = np.array(avg_utilizations)

        # Compute Jain's fairness index
        # F = (Σx_i)² / (n·Σx_i²)
        sum_x = np.sum(utilizations)
        sum_x2 = np.sum(utilizations ** 2)
        n = len(utilizations)

        fairness_index = (sum_x ** 2) / (n * sum_x2) if sum_x2 > 0 else 0.0

        return LoadBalanceMetrics(
            variance=float(np.var(utilizations)),
            std_dev=float(np.std(utilizations)),
            fairness_index=float(fairness_index),
            min_utilization=float(np.min(utilizations)),
            max_utilization=float(np.max(utilizations)),
            utilization_range=float(np.max(utilizations) - np.min(utilizations))
        )

    def compute_reliability_metrics(self) -> ReliabilityMetrics:
        """
        Compute reliability metrics.

        Returns:
            ReliabilityMetrics object
        """
        # Compute path stability
        path_changes = 0
        total_path_pairs = 0

        for path_list in self.path_history.values():
            if len(path_list) > 1:
                total_path_pairs += len(path_list) - 1
                for i in range(len(path_list) - 1):
                    if path_list[i] != path_list[i + 1]:
                        path_changes += 1

        path_stability = 1.0 - (path_changes / total_path_pairs) if total_path_pairs > 0 else 1.0

        # Compute packet loss rate
        packet_loss_rate = self.packet_losses / self.total_packets if self.total_packets > 0 else 0.0

        return ReliabilityMetrics(
            packet_loss_rate=float(packet_loss_rate),
            path_changes=int(path_changes),
            path_stability=float(path_stability),
            failed_routes=int(self.failed_routes),
            total_routes=int(self.total_routes)
        )

    def compute_metrics(self, algorithm: str = "", topology: str = "") -> RoutingMetrics:
        """
        Compute comprehensive routing metrics.

        Args:
            algorithm: Name of the routing algorithm
            topology: Name of the network topology

        Returns:
            RoutingMetrics object with all computed metrics
        """
        duration = 0.0
        if self.start_time and self.end_time:
            duration = self.end_time - self.start_time

        return RoutingMetrics(
            latency=self.compute_latency_metrics(),
            throughput=self.compute_throughput_metrics(),
            congestion=self.compute_congestion_metrics(),
            load_balance=self.compute_load_balance_metrics(),
            reliability=self.compute_reliability_metrics(),
            algorithm=algorithm,
            topology=topology,
            timestamp=time.time(),
            duration=duration
        )

    def reset(self):
        """Reset all collected metrics."""
        self.latency_samples.clear()
        self.throughput_samples.clear()
        self.offered_samples.clear()
        self.link_utilizations.clear()
        self.path_history.clear()
        self.failed_routes = 0
        self.total_routes = 0
        self.packet_losses = 0
        self.total_packets = 0
        self.start_time = None
        self.end_time = None


class MetricsComparator:
    """
    Compare metrics between different routing algorithms.

    Provides methods for comparing performance metrics and computing
    improvement percentages.
    """

    @staticmethod
    def compare_latency(baseline: LatencyMetrics, candidate: LatencyMetrics) -> Dict:
        """
        Compare latency metrics.

        Args:
            baseline: Baseline latency metrics
            candidate: Candidate latency metrics

        Returns:
            Dictionary with comparison results
        """
        if baseline.samples == 0:
            return {'improvement': 0.0, 'relative_improvement': 0.0}

        improvement = baseline.average - candidate.average
        relative_improvement = (improvement / baseline.average) * 100 if baseline.average > 0 else 0.0

        return {
            'baseline_avg': baseline.average,
            'candidate_avg': candidate.average,
            'improvement': improvement,
            'relative_improvement': relative_improvement,
            'better': improvement > 0
        }

    @staticmethod
    def compare_throughput(baseline: ThroughputMetrics, candidate: ThroughputMetrics) -> Dict:
        """
        Compare throughput metrics.

        Args:
            baseline: Baseline throughput metrics
            candidate: Candidate throughput metrics

        Returns:
            Dictionary with comparison results
        """
        if baseline.total == 0:
            return {'improvement': 0.0, 'relative_improvement': 0.0}

        improvement = candidate.total - baseline.total
        relative_improvement = (improvement / baseline.total) * 100 if baseline.total > 0 else 0.0

        return {
            'baseline_total': baseline.total,
            'candidate_total': candidate.total,
            'improvement': improvement,
            'relative_improvement': relative_improvement,
            'better': improvement > 0
        }

    @staticmethod
    def compare_congestion(baseline: CongestionMetrics, candidate: CongestionMetrics) -> Dict:
        """
        Compare congestion metrics.

        Args:
            baseline: Baseline congestion metrics
            candidate: Candidate congestion metrics

        Returns:
            Dictionary with comparison results
        """
        improvement = baseline.ratio - candidate.ratio
        relative_improvement = (improvement / baseline.ratio) * 100 if baseline.ratio > 0 else 0.0

        return {
            'baseline_ratio': baseline.ratio,
            'candidate_ratio': candidate.ratio,
            'improvement': improvement,
            'relative_improvement': relative_improvement,
            'better': improvement > 0
        }

    @staticmethod
    def compare_load_balance(baseline: LoadBalanceMetrics, candidate: LoadBalanceMetrics) -> Dict:
        """
        Compare load balance metrics.

        Args:
            baseline: Baseline load balance metrics
            candidate: Candidate load balance metrics

        Returns:
            Dictionary with comparison results
        """
        # Lower variance is better
        improvement = baseline.variance - candidate.variance
        relative_improvement = (improvement / baseline.variance) * 100 if baseline.variance > 0 else 0.0

        # Higher fairness index is better
        fairness_improvement = candidate.fairness_index - baseline.fairness_index

        return {
            'baseline_variance': baseline.variance,
            'candidate_variance': candidate.variance,
            'variance_improvement': improvement,
            'variance_relative_improvement': relative_improvement,
            'baseline_fairness': baseline.fairness_index,
            'candidate_fairness': candidate.fairness_index,
            'fairness_improvement': fairness_improvement,
            'better': improvement > 0 or fairness_improvement > 0
        }

    @staticmethod
    def compare_metrics(baseline: RoutingMetrics, candidate: RoutingMetrics) -> Dict:
        """
        Compare comprehensive routing metrics.

        Args:
            baseline: Baseline routing metrics
            candidate: Candidate routing metrics

        Returns:
            Dictionary with comparison results for all metrics
        """
        return {
            'latency': MetricsComparator.compare_latency(baseline.latency, candidate.latency),
            'throughput': MetricsComparator.compare_throughput(baseline.throughput, candidate.throughput),
            'congestion': MetricsComparator.compare_congestion(baseline.congestion, candidate.congestion),
            'load_balance': MetricsComparator.compare_load_balance(baseline.load_balance, candidate.load_balance),
        }

    @staticmethod
    def format_comparison(comparison: Dict) -> str:
        """
        Format comparison results as a readable string.

        Args:
            comparison: Comparison results dictionary

        Returns:
            Formatted string
        """
        lines = ["Performance Comparison:"]

        # Latency
        lat = comparison.get('latency', {})
        if 'baseline_avg' in lat and 'candidate_avg' in lat:
            lines.append(f"  Latency: {lat['baseline_avg']:.3f}ms → {lat['candidate_avg']:.3f}ms "
                        f"({lat.get('relative_improvement', 0):+.1f}%)")
        else:
            lines.append(f"  Latency: N/A (insufficient data)")

        # Throughput
        thr = comparison.get('throughput', {})
        if 'baseline_total' in thr and 'candidate_total' in thr:
            lines.append(f"  Throughput: {thr['baseline_total']:.2f}Mbps → {thr['candidate_total']:.2f}Mbps "
                        f"({thr.get('relative_improvement', 0):+.1f}%)")
        else:
            lines.append(f"  Throughput: N/A (insufficient data)")

        # Congestion
        cong = comparison.get('congestion', {})
        if 'baseline_ratio' in cong and 'candidate_ratio' in cong:
            lines.append(f"  Congestion: {cong['baseline_ratio']:.2%} → {cong['candidate_ratio']:.2%} "
                        f"({cong.get('relative_improvement', 0):+.1f}%)")
        else:
            lines.append(f"  Congestion: N/A (insufficient data)")

        # Load Balance
        lb = comparison.get('load_balance', {})
        if 'baseline_variance' in lb and 'candidate_variance' in lb:
            lines.append(f"  Load Balance: variance {lb['baseline_variance']:.4f} → {lb['candidate_variance']:.4f} "
                        f"({lb.get('variance_relative_improvement', 0):+.1f}%)")
            if 'baseline_fairness' in lb and 'candidate_fairness' in lb:
                lines.append(f"    Fairness: {lb['baseline_fairness']:.3f} → {lb['candidate_fairness']:.3f}")
        else:
            lines.append(f"  Load Balance: N/A (insufficient data)")

        return "\n".join(lines)
