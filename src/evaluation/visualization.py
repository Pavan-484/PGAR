"""
Visualization tools for routing performance analysis.

This module provides tools for visualizing routing performance including:
- Latency plots
- Congestion heatmaps
- Weight evolution charts
- Comparison plots
- Network topology visualization
"""

import numpy as np
import matplotlib
# Use the non-interactive Agg backend by default. Several plotting helpers call
# plt.show() when no save_path is given; on an interactive backend that blocks
# waiting for a GUI window (which hangs the test suite and any headless run).
# Agg makes plt.show() a no-op while savefig still works.
if matplotlib.get_backend().lower() not in ("agg", "module://matplotlib_inline.backend_inline"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import networkx as nx

from .metrics import RoutingMetrics, MetricsComparator
from .baseline import ComparisonResult


class RoutingVisualizer:
    """
    Visualize routing performance metrics.

    Provides methods for creating various plots and charts to analyze
    routing algorithm performance.
    """

    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize visualizer.

        Args:
            figsize: Default figure size
        """
        self.figsize = figsize
        plt.style.use('seaborn-v0_8-darkgrid')

    def plot_latency_comparison(self, results: Dict[str, ComparisonResult],
                               save_path: Optional[str] = None):
        """
        Plot latency comparison between algorithms.

        Args:
            results: Dictionary of comparison results
            save_path: Path to save the plot (optional)
        """
        algorithms = list(results.keys())
        avg_latencies = [results[alg].metrics.latency.average for alg in algorithms]
        p95_latencies = [results[alg].metrics.latency.p95 for alg in algorithms]
        max_latencies = [results[alg].metrics.latency.max for alg in algorithms]

        fig, ax = plt.subplots(figsize=self.figsize)

        x = np.arange(len(algorithms))
        width = 0.25

        bars1 = ax.bar(x - width, avg_latencies, width, label='Average', color='skyblue')
        bars2 = ax.bar(x, p95_latencies, width, label='95th Percentile', color='lightcoral')
        bars3 = ax.bar(x + width, max_latencies, width, label='Maximum', color='lightgreen')

        ax.set_xlabel('Algorithm')
        ax.set_ylabel('Latency (ms)')
        ax.set_title('Latency Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(algorithms)
        ax.legend()

        # Add value labels on bars
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.2f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom',
                           fontsize=8)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_throughput_comparison(self, results: Dict[str, ComparisonResult],
                                  save_path: Optional[str] = None):
        """
        Plot throughput comparison between algorithms.

        Args:
            results: Dictionary of comparison results
            save_path: Path to save the plot (optional)
        """
        algorithms = list(results.keys())
        total_throughputs = [results[alg].metrics.throughput.total for alg in algorithms]
        avg_throughputs = [results[alg].metrics.throughput.average for alg in algorithms]
        efficiencies = [results[alg].metrics.throughput.efficiency * 100 for alg in algorithms]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Throughput bar chart
        x = np.arange(len(algorithms))
        width = 0.35

        bars1 = ax1.bar(x - width/2, total_throughputs, width, label='Total', color='skyblue')
        bars2 = ax1.bar(x + width/2, avg_throughputs, width, label='Average', color='lightcoral')

        ax1.set_xlabel('Algorithm')
        ax1.set_ylabel('Throughput (Mbps)')
        ax1.set_title('Throughput Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(algorithms)
        ax1.legend()

        # Efficiency line chart
        ax2.plot(algorithms, efficiencies, marker='o', linewidth=2, markersize=8, color='green')
        ax2.fill_between(algorithms, efficiencies, alpha=0.3, color='green')
        ax2.set_xlabel('Algorithm')
        ax2.set_ylabel('Efficiency (%)')
        ax2.set_title('Throughput Efficiency')
        ax2.set_ylim(0, 100)

        # Add value labels
        for i, eff in enumerate(efficiencies):
            ax2.annotate(f'{eff:.1f}%',
                        xy=(i, eff),
                        xytext=(0, 5),
                        textcoords="offset points",
                        ha='center', va='bottom')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_congestion_comparison(self, results: Dict[str, ComparisonResult],
                                   save_path: Optional[str] = None):
        """
        Plot congestion comparison between algorithms.

        Args:
            results: Dictionary of comparison results
            save_path: Path to save the plot (optional)
        """
        algorithms = list(results.keys())
        congestion_ratios = [results[alg].metrics.congestion.ratio * 100 for alg in algorithms]
        severities = [results[alg].metrics.congestion.severity * 100 for alg in algorithms]
        max_congestions = [results[alg].metrics.congestion.max_congestion * 100 for alg in algorithms]

        fig, ax = plt.subplots(figsize=self.figsize)

        x = np.arange(len(algorithms))
        width = 0.25

        bars1 = ax.bar(x - width, congestion_ratios, width, label='Congested Links %', color='salmon')
        bars2 = ax.bar(x, severities, width, label='Avg Utilization %', color='orange')
        bars3 = ax.bar(x + width, max_congestions, width, label='Max Utilization %', color='red')

        ax.set_xlabel('Algorithm')
        ax.set_ylabel('Utilization (%)')
        ax.set_title('Congestion Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(algorithms)
        ax.legend()

        # Add congestion threshold line
        ax.axhline(y=70, color='black', linestyle='--', linewidth=2, label='Congestion Threshold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_load_balance_comparison(self, results: Dict[str, ComparisonResult],
                                      save_path: Optional[str] = None):
        """
        Plot load balance comparison between algorithms.

        Args:
            results: Dictionary of comparison results
            save_path: Path to save the plot (optional)
        """
        algorithms = list(results.keys())
        variances = [results[alg].metrics.load_balance.variance for alg in algorithms]
        fairness_indices = [results[alg].metrics.load_balance.fairness_index for alg in algorithms]
        min_utils = [results[alg].metrics.load_balance.min_utilization * 100 for alg in algorithms]
        max_utils = [results[alg].metrics.load_balance.max_utilization * 100 for alg in algorithms]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Variance and fairness
        x = np.arange(len(algorithms))
        width = 0.35

        ax1_twin = ax1.twinx()

        bars1 = ax1.bar(x - width/2, variances, width, label='Variance', color='skyblue', alpha=0.7)
        bars2 = ax1_twin.bar(x + width/2, fairness_indices, width, label='Fairness Index', color='green', alpha=0.7)

        ax1.set_xlabel('Algorithm')
        ax1.set_ylabel('Variance', color='skyblue')
        ax1_twin.set_ylabel('Fairness Index', color='green')
        ax1.set_title('Load Balance Metrics')
        ax1.set_xticks(x)
        ax1.set_xticklabels(algorithms)

        # Color the y-axis labels
        ax1.tick_params(axis='y', labelcolor='skyblue')
        ax1_twin.tick_params(axis='y', labelcolor='green')

        # Utilization range
        ax2.plot(algorithms, min_utils, marker='o', label='Min Utilization', linewidth=2, color='blue')
        ax2.plot(algorithms, max_utils, marker='s', label='Max Utilization', linewidth=2, color='red')
        ax2.fill_between(algorithms, min_utils, max_utils, alpha=0.2, color='gray', label='Utilization Range')

        ax2.set_xlabel('Algorithm')
        ax2.set_ylabel('Utilization (%)')
        ax2.set_title('Utilization Range')
        ax2.set_ylim(0, 100)
        ax2.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_radar_comparison(self, results: Dict[str, ComparisonResult],
                             save_path: Optional[str] = None):
        """
        Plot radar chart comparing all metrics.

        Args:
            results: Dictionary of comparison results
            save_path: Path to save the plot (optional)
        """
        algorithms = list(results.keys())

        # Normalize metrics to 0-1 range
        metrics_data = {}
        for alg in algorithms:
            metrics_data[alg] = {
                'Latency (inv)': 1.0 / (results[alg].metrics.latency.average + 0.001),
                'Throughput': results[alg].metrics.throughput.total / 1000.0,
                'Congestion (inv)': 1.0 - results[alg].metrics.congestion.ratio,
                'Load Balance': results[alg].metrics.load_balance.fairness_index,
                'Reliability': 1.0 - results[alg].metrics.reliability.packet_loss_rate,
            }

        # Normalize to 0-1
        for metric in metrics_data[algorithms[0]].keys():
            values = [metrics_data[alg][metric] for alg in algorithms]
            min_val = min(values)
            max_val = max(values)
            if max_val > min_val:
                for alg in algorithms:
                    metrics_data[alg][metric] = (metrics_data[alg][metric] - min_val) / (max_val - min_val)

        # Create radar chart
        categories = list(metrics_data[algorithms[0]].keys())
        N = len(categories)

        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=self.figsize, subplot_kw=dict(projection='polar'))

        colors = plt.cm.Set3(np.linspace(0, 1, len(algorithms)))

        for i, alg in enumerate(algorithms):
            values = [metrics_data[alg][cat] for cat in categories]
            values += values[:1]

            ax.plot(angles, values, 'o-', linewidth=2, label=alg, color=colors[i])
            ax.fill(angles, values, alpha=0.15, color=colors[i])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('Multi-Metric Comparison (Radar Chart)', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_weight_evolution(self, weight_history: List[np.ndarray],
                             algorithm_name: str = "GPAR",
                             save_path: Optional[str] = None):
        """
        Plot weight evolution over time.

        Args:
            weight_history: List of weight arrays [α, β, γ, δ]
            algorithm_name: Name of the algorithm
            save_path: Path to save the plot (optional)
        """
        if not weight_history:
            print("No weight history available")
            return

        weight_array = np.array(weight_history)

        fig, ax = plt.subplots(figsize=self.figsize)

        labels = ['α (Current Util)', 'β (Predicted Util)', 'γ (Centrality)', 'δ (Burst Trend)']
        colors = ['blue', 'green', 'orange', 'red']

        for i in range(4):
            ax.plot(weight_array[:, i], label=labels[i], linewidth=2, color=colors[i])

        ax.set_xlabel('Training Step')
        ax.set_ylabel('Weight Value')
        ax.set_title(f'Weight Evolution - {algorithm_name}')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_loss_evolution(self, loss_history: List[float],
                          algorithm_name: str = "GPAR",
                          save_path: Optional[str] = None):
        """
        Plot loss evolution over time.

        Args:
            loss_history: List of loss values
            algorithm_name: Name of the algorithm
            save_path: Path to save the plot (optional)
        """
        if not loss_history:
            print("No loss history available")
            return

        fig, ax = plt.subplots(figsize=self.figsize)

        ax.plot(loss_history, linewidth=2, color='blue')
        ax.fill_between(range(len(loss_history)), loss_history, alpha=0.3, color='blue')

        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss Value')
        ax.set_title(f'Loss Evolution - {algorithm_name}')
        ax.grid(True, alpha=0.3)

        # Add moving average
        if len(loss_history) > 10:
            window = 10
            moving_avg = np.convolve(loss_history, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(loss_history)), moving_avg,
                   linewidth=2, color='red', linestyle='--', label=f'Moving Avg (window={window})')
            ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_network_topology(self, G: nx.Graph,
                            link_utilizations: Optional[Dict[Tuple[str, str], float]] = None,
                            save_path: Optional[str] = None):
        """
        Plot network topology with optional link utilization coloring.

        Args:
            G: Network topology graph
            link_utilizations: Dictionary of link utilizations (optional)
            save_path: Path to save the plot (optional)
        """
        fig, ax = plt.subplots(figsize=(12, 10))

        # Get node positions
        pos = nx.spring_layout(G, seed=42)

        # Draw nodes
        nx.draw_networkx_nodes(G, pos, node_size=500, node_color='lightblue',
                              edgecolors='black', linewidths=2, ax=ax)

        # Draw edges with utilization coloring
        if link_utilizations:
            edge_colors = []
            edge_widths = []

            for u, v in G.edges():
                util = link_utilizations.get((u, v), 0.0)
                edge_colors.append(util)
                edge_widths.append(1 + util * 3)  # Thicker for higher utilization

            edges = nx.draw_networkx_edges(G, pos, edge_color=edge_colors,
                                          edge_cmap=plt.cm.RdYlGn_r,
                                          edge_vmin=0, edge_vmax=1,
                                          width=edge_widths, ax=ax)

            # Add colorbar
            sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn_r,
                                      norm=plt.Normalize(vmin=0, vmax=1))
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
            cbar.set_label('Link Utilization', rotation=270, labelpad=20)
        else:
            nx.draw_networkx_edges(G, pos, edge_color='gray', width=2, ax=ax)

        # Draw labels
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', ax=ax)

        ax.set_title('Network Topology')
        ax.axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def create_summary_dashboard(self, results: Dict[str, ComparisonResult],
                               save_path: Optional[str] = None):
        """
        Create a comprehensive summary dashboard.

        Args:
            results: Dictionary of comparison results
            save_path: Path to save the plot (optional)
        """
        algorithms = list(results.keys())

        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Latency comparison
        ax1 = fig.add_subplot(gs[0, 0])
        avg_latencies = [results[alg].metrics.latency.average for alg in algorithms]
        ax1.bar(algorithms, avg_latencies, color='skyblue')
        ax1.set_ylabel('Latency (ms)')
        ax1.set_title('Average Latency')
        ax1.tick_params(axis='x', rotation=45)

        # Throughput comparison
        ax2 = fig.add_subplot(gs[0, 1])
        total_throughputs = [results[alg].metrics.throughput.total for alg in algorithms]
        ax2.bar(algorithms, total_throughputs, color='lightcoral')
        ax2.set_ylabel('Throughput (Mbps)')
        ax2.set_title('Total Throughput')
        ax2.tick_params(axis='x', rotation=45)

        # Congestion comparison
        ax3 = fig.add_subplot(gs[0, 2])
        congestion_ratios = [results[alg].metrics.congestion.ratio * 100 for alg in algorithms]
        ax3.bar(algorithms, congestion_ratios, color='orange')
        ax3.set_ylabel('Congestion Ratio (%)')
        ax3.set_title('Congestion Ratio')
        ax3.tick_params(axis='x', rotation=45)
        ax3.axhline(y=70, color='red', linestyle='--', linewidth=2, label='Threshold')
        ax3.legend()

        # Load balance variance
        ax4 = fig.add_subplot(gs[1, 0])
        variances = [results[alg].metrics.load_balance.variance for alg in algorithms]
        ax4.bar(algorithms, variances, color='lightgreen')
        ax4.set_ylabel('Variance')
        ax4.set_title('Load Balance Variance')
        ax4.tick_params(axis='x', rotation=45)

        # Fairness index
        ax5 = fig.add_subplot(gs[1, 1])
        fairness_indices = [results[alg].metrics.load_balance.fairness_index for alg in algorithms]
        ax5.bar(algorithms, fairness_indices, color='purple')
        ax5.set_ylabel('Fairness Index')
        ax5.set_title('Load Balance Fairness')
        ax5.set_ylim(0, 1)
        ax5.tick_params(axis='x', rotation=45)

        # Packet loss rate
        ax6 = fig.add_subplot(gs[1, 2])
        loss_rates = [results[alg].metrics.reliability.packet_loss_rate * 100 for alg in algorithms]
        ax6.bar(algorithms, loss_rates, color='red')
        ax6.set_ylabel('Packet Loss Rate (%)')
        ax6.set_title('Packet Loss Rate')
        ax6.tick_params(axis='x', rotation=45)

        # Execution time
        ax7 = fig.add_subplot(gs[2, 0])
        exec_times = [results[alg].execution_time for alg in algorithms]
        ax7.bar(algorithms, exec_times, color='gray')
        ax7.set_ylabel('Execution Time (s)')
        ax7.set_title('Execution Time')
        ax7.tick_params(axis='x', rotation=45)

        # Radar chart
        ax8 = fig.add_subplot(gs[2, 1:], projection='polar')

        # Normalize metrics
        metrics_data = {}
        for alg in algorithms:
            metrics_data[alg] = {
                'Latency (inv)': 1.0 / (results[alg].metrics.latency.average + 0.001),
                'Throughput': results[alg].metrics.throughput.total / 1000.0,
                'Congestion (inv)': 1.0 - results[alg].metrics.congestion.ratio,
                'Load Balance': results[alg].metrics.load_balance.fairness_index,
                'Reliability': 1.0 - results[alg].metrics.reliability.packet_loss_rate,
            }

        # Normalize to 0-1
        for metric in metrics_data[algorithms[0]].keys():
            values = [metrics_data[alg][metric] for alg in algorithms]
            min_val = min(values)
            max_val = max(values)
            if max_val > min_val:
                for alg in algorithms:
                    metrics_data[alg][metric] = (metrics_data[alg][metric] - min_val) / (max_val - min_val)

        categories = list(metrics_data[algorithms[0]].keys())
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        colors = plt.cm.Set3(np.linspace(0, 1, len(algorithms)))

        for i, alg in enumerate(algorithms):
            values = [metrics_data[alg][cat] for cat in categories]
            values += values[:1]
            ax8.plot(angles, values, 'o-', linewidth=2, label=alg, color=colors[i])
            ax8.fill(angles, values, alpha=0.15, color=colors[i])

        ax8.set_xticks(angles[:-1])
        ax8.set_xticklabels(categories, fontsize=8)
        ax8.set_ylim(0, 1)
        ax8.set_title('Multi-Metric Comparison', pad=20)
        ax8.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax8.grid(True)

        fig.suptitle('Routing Algorithm Performance Dashboard', fontsize=16, fontweight='bold')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()
