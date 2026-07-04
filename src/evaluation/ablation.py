"""
Ablation study framework for GPAR routing.

This module provides tools for conducting ablation studies to understand
the contribution of each component in the GPAR routing system.
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum

from ..routing.gpar import GPARRouter, GPARConfig
from ..prediction.engine import PredictionEngine
from ..routing.potential import BurstDetector, PotentialConfig
from ..routing.gradient_learning import WeightLearner, LossConfig, GradientConfig
from .baseline import BaselineComparator, TrafficPattern, SimulationConfig
from .metrics import RoutingMetrics


class AblationComponent(Enum):
    """Components that can be ablated in the GPAR system."""
    PREDICTION = "prediction"  # Remove prediction engine
    BURST_DETECTION = "burst_detection"  # Remove burst detection
    CENTRALITY = "centrality"  # Remove centrality from potential
    GRADIENT_LEARNING = "gradient_learning"  # Remove gradient learning
    LOAD_BALANCING = "load_balancing"  # Remove load balancing
    PROACTIVE_REROUTING = "proactive_rerouting"  # Remove proactive rerouting


@dataclass
class AblationConfig:
    """Configuration for ablation study."""
    components_to_remove: List[AblationComponent] = field(default_factory=list)
    custom_weights: Optional[Dict[str, float]] = None  # Custom potential weights


@dataclass
class AblationResult:
    """Result of a single ablation experiment."""
    config: AblationConfig
    metrics: RoutingMetrics
    execution_time: float
    removed_components: List[str]

    def to_dict(self) -> Dict:
        """Convert result to dictionary."""
        return {
            'removed_components': self.removed_components,
            'metrics': self.metrics.to_dict(),
            'execution_time': self.execution_time,
        }


@dataclass
class AblationStudy:
    """Results of a complete ablation study."""
    baseline: AblationResult  # Full GPAR system
    ablations: List[AblationResult]  # Individual ablations
    combined_ablations: List[AblationResult]  # Combined ablations
    summary: Dict  # Summary statistics

    def get_component_importance(self) -> Dict[str, float]:
        """
        Get importance of each component based on performance degradation.

        Returns:
            Dictionary mapping component names to importance scores
        """
        importance = {}

        baseline_latency = self.baseline.metrics.latency.average

        for ablation in self.ablations:
            if len(ablation.removed_components) == 1:
                component = ablation.removed_components[0]
                ablation_latency = ablation.metrics.latency.average
                degradation = (ablation_latency - baseline_latency) / baseline_latency
                importance[component] = max(0.0, degradation)

        return importance

    def get_best_configuration(self) -> Tuple[str, AblationResult]:
        """
        Get the best performing configuration.

        Returns:
            Tuple of (configuration_name, result)
        """
        all_results = [('baseline', self.baseline)] + [
            (f"ablation_{i}", ablation) for i, ablation in enumerate(self.ablations)
        ] + [
            (f"combined_{i}", ablation) for i, ablation in enumerate(self.combined_ablations)
        ]

        best_name = 'baseline'
        best_result = self.baseline
        best_latency = self.baseline.metrics.latency.average

        for name, result in all_results:
            if result.metrics.latency.average < best_latency:
                best_latency = result.metrics.latency.average
                best_name = name
                best_result = result

        return best_name, best_result

    def format_summary(self) -> str:
        """Format ablation study summary as human-readable string."""
        lines = [
            "=" * 80,
            "Ablation Study Summary",
            "=" * 80,
            f"\nBaseline (Full GPAR):",
            f"  Average Latency: {self.baseline.metrics.latency.average:.4f}ms",
            f"  Total Throughput: {self.baseline.metrics.throughput.total:.2f} Mbps",
            f"  Congestion Ratio: {self.baseline.metrics.congestion.ratio:.2%}",
            f"  Load Variance: {self.baseline.metrics.load_balance.variance:.4f}",
        ]

        lines.append("\nIndividual Ablations:")
        for ablation in self.ablations:
            component = ", ".join(ablation.removed_components)
            lines.append(f"\n  Removed: {component}")
            lines.append(f"    Average Latency: {ablation.metrics.latency.average:.4f}ms")
            lines.append(f"    Total Throughput: {ablation.metrics.throughput.total:.2f} Mbps")
            lines.append(f"    Congestion Ratio: {ablation.metrics.congestion.ratio:.2%}")
            lines.append(f"    Load Variance: {ablation.metrics.load_balance.variance:.4f}")

            # Compute degradation
            latency_degradation = (ablation.metrics.latency.average - self.baseline.metrics.latency.average) / self.baseline.metrics.latency.average
            lines.append(f"    Latency Degradation: {latency_degradation:+.2%}")

        lines.append("\nComponent Importance:")
        importance = self.get_component_importance()
        for component, score in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"  {component}: {score:.2%}")

        best_name, best_result = self.get_best_configuration()
        lines.append(f"\nBest Configuration: {best_name}")
        lines.append(f"  Average Latency: {best_result.metrics.latency.average:.4f}ms")

        lines.append("=" * 80)
        return "\n".join(lines)


class AblationStudyRunner:
    """
    Runner for ablation studies.

    This class provides methods for running ablation studies to understand
    the contribution of each component in the GPAR routing system.
    """

    def __init__(self, G: nx.Graph, config: Optional[SimulationConfig] = None):
        """
        Initialize ablation study runner.

        Args:
            G: Network topology graph
            config: Simulation configuration
        """
        self.G = G
        self.config = config or SimulationConfig()

    def run_ablation_study(self,
                          traffic_patterns: List[TrafficPattern],
                          components_to_ablate: Optional[List[AblationComponent]] = None) -> AblationStudy:
        """
        Run complete ablation study.

        Args:
            traffic_patterns: Traffic patterns for simulation
            components_to_ablate: List of components to ablate (default: all)

        Returns:
            AblationStudy with results
        """
        if components_to_ablate is None:
            components_to_ablate = list(AblationComponent)

        # Run baseline (full GPAR)
        baseline_result = self._run_configuration(
            AblationConfig(components_to_remove=[]),
            traffic_patterns
        )

        # Run individual ablations
        individual_ablations = []
        for component in components_to_ablate:
            ablation_config = AblationConfig(components_to_remove=[component])
            result = self._run_configuration(ablation_config, traffic_patterns)
            individual_ablations.append(result)

        # Run combined ablations (pairs)
        combined_ablations = []
        for i, comp1 in enumerate(components_to_ablate):
            for comp2 in components_to_ablate[i+1:]:
                ablation_config = AblationConfig(components_to_remove=[comp1, comp2])
                result = self._run_configuration(ablation_config, traffic_patterns)
                combined_ablations.append(result)

        # Compute summary
        summary = self._compute_summary(baseline_result, individual_ablations, combined_ablations)

        return AblationStudy(
            baseline=baseline_result,
            ablations=individual_ablations,
            combined_ablations=combined_ablations,
            summary=summary
        )

    def _run_configuration(self,
                          ablation_config: AblationConfig,
                          traffic_patterns: List[TrafficPattern]) -> AblationResult:
        """
        Run simulation with a specific ablation configuration.

        Args:
            ablation_config: Ablation configuration
            traffic_patterns: Traffic patterns for simulation

        Returns:
            AblationResult with performance metrics
        """
        # Create GPAR configuration based on ablation
        gpar_config = GPARConfig()

        # Apply ablations
        if AblationComponent.LOAD_BALANCING in ablation_config.components_to_remove:
            gpar_config.load_balance = False

        if AblationComponent.PROACTIVE_REROUTING in ablation_config.components_to_remove:
            gpar_config.congestion_threshold = 1.0  # Disable proactive rerouting

        # Create potential configuration
        potential_config = PotentialConfig()

        if AblationComponent.CENTRALITY in ablation_config.components_to_remove:
            potential_config.gamma = 0.0

        if ablation_config.custom_weights:
            potential_config.alpha = ablation_config.custom_weights.get('alpha', 0.4)
            potential_config.beta = ablation_config.custom_weights.get('beta', 0.3)
            potential_config.gamma = ablation_config.custom_weights.get('gamma', 0.2)
            potential_config.delta = ablation_config.custom_weights.get('delta', 0.1)

        # Create GPAR router
        gpar = GPARRouter(self.G, gpar_config)
        gpar.potential_engine.config = potential_config

        # Add prediction engine if not ablated
        if AblationComponent.PREDICTION not in ablation_config.components_to_remove:
            if AblationComponent.BURST_DETECTION in ablation_config.components_to_remove:
                burst_detector = None
            else:
                burst_detector = BurstDetector(window_size=10, burst_threshold=0.05)

            prediction_engine = PredictionEngine(
                self.G,
                predictor_type='adaptive',
                burst_detector=burst_detector,
                window_size=10,
                alpha=0.3
            )
            gpar.set_prediction_engine(prediction_engine)

        # Add gradient learning if not ablated
        if AblationComponent.GRADIENT_LEARNING not in ablation_config.components_to_remove:
            weight_learner = WeightLearner(
                LossConfig(),
                GradientConfig(learning_rate=0.01, momentum=0.9)
            )
            gpar.set_weight_learner(weight_learner)

        # Run simulation
        comparator = BaselineComparator(self.G, self.config)
        comparator.add_algorithm("GPAR-Ablation", gpar)

        result = comparator.simulate_algorithm("GPAR-Ablation", traffic_patterns)

        # Create ablation result
        removed_components = [c.value for c in ablation_config.components_to_remove]

        return AblationResult(
            config=ablation_config,
            metrics=result.metrics,
            execution_time=result.execution_time,
            removed_components=removed_components
        )

    def _compute_summary(self,
                        baseline: AblationResult,
                        individual_ablations: List[AblationResult],
                        combined_ablations: List[AblationResult]) -> Dict:
        """
        Compute summary statistics for ablation study.

        Args:
            baseline: Baseline result
            individual_ablations: Individual ablation results
            combined_ablations: Combined ablation results

        Returns:
            Dictionary with summary statistics
        """
        summary = {
            'baseline_latency': baseline.metrics.latency.average,
            'baseline_throughput': baseline.metrics.throughput.total,
            'component_impact': {},
            'worst_ablation': None,
            'best_ablation': None,
        }

        worst_degradation = 0.0
        best_improvement = 0.0

        for ablation in individual_ablations:
            if len(ablation.removed_components) == 1:
                component = ablation.removed_components[0]

                # Compute latency degradation
                latency_degradation = (ablation.metrics.latency.average - baseline.metrics.latency.average) / baseline.metrics.latency.average
                summary['component_impact'][component] = latency_degradation

                # Track worst and best
                if latency_degradation > worst_degradation:
                    worst_degradation = latency_degradation
                    summary['worst_ablation'] = component

                if latency_degradation < best_improvement:
                    best_improvement = latency_degradation
                    summary['best_ablation'] = component

        return summary

    def run_custom_ablation(self,
                           custom_config: AblationConfig,
                           traffic_patterns: List[TrafficPattern]) -> AblationResult:
        """
        Run a custom ablation experiment.

        Args:
            custom_config: Custom ablation configuration
            traffic_patterns: Traffic patterns for simulation

        Returns:
            AblationResult with performance metrics
        """
        return self._run_configuration(custom_config, traffic_patterns)
