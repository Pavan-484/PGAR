"""
Explainability module for GPAR routing decisions.

This module provides tools for explaining why specific routing decisions were made,
including potential values, rejected paths, and decision factors.
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum


class DecisionFactor(Enum):
    """Factors that influence routing decisions."""
    CURRENT_UTILIZATION = "current_utilization"
    PREDICTED_UTILIZATION = "predicted_utilization"
    CENTRALITY = "centrality"
    BURST_TREND = "burst_trend"
    PATH_LENGTH = "path_length"
    TOTAL_POTENTIAL = "total_potential"
    PROACTIVE_REROUTING = "proactive_rerouting"
    LOAD_BALANCING = "load_balancing"


@dataclass
class LinkExplanation:
    """Explanation for a single link's contribution to routing decision."""
    link: Tuple[str, str]
    current_utilization: float
    predicted_utilization: float
    centrality: float
    burst_trend: float
    potential: float
    contribution: float  # How much this link contributed to the decision
    reason: str  # Human-readable explanation


@dataclass
class PathExplanation:
    """Explanation for a selected path."""
    path: List[str]
    total_potential: float
    max_potential: float
    avg_potential: float
    path_length: int
    link_explanations: List[LinkExplanation]
    decision_factors: List[DecisionFactor]
    primary_reason: str  # Main reason for choosing this path


@dataclass
class RejectedPath:
    """Information about a path that was not selected."""
    path: List[str]
    total_potential: float
    rejection_reason: str
    comparison_score: float  # How much worse than selected path


@dataclass
class RoutingExplanation:
    """Complete explanation for a routing decision."""
    source: str
    destination: str
    selected_path: PathExplanation
    rejected_paths: List[RejectedPath]
    decision_type: str  # 'normal', 'proactive', 'load_balance'
    timestamp: float
    confidence: float  # How confident the router is in this decision

    def to_dict(self) -> Dict:
        """Convert explanation to dictionary."""
        return {
            'source': self.source,
            'destination': self.destination,
            'selected_path': {
                'path': self.selected_path.path,
                'total_potential': self.selected_path.total_potential,
                'max_potential': self.selected_path.max_potential,
                'avg_potential': self.selected_path.avg_potential,
                'path_length': self.selected_path.path_length,
                'primary_reason': self.selected_path.primary_reason,
                'decision_factors': [f.value for f in self.selected_path.decision_factors],
                'link_explanations': [
                    {
                        'link': le.link,
                        'current_utilization': le.current_utilization,
                        'predicted_utilization': le.predicted_utilization,
                        'centrality': le.centrality,
                        'burst_trend': le.burst_trend,
                        'potential': le.potential,
                        'contribution': le.contribution,
                        'reason': le.reason
                    }
                    for le in self.selected_path.link_explanations
                ]
            },
            'rejected_paths': [
                {
                    'path': rp.path,
                    'total_potential': rp.total_potential,
                    'rejection_reason': rp.rejection_reason,
                    'comparison_score': rp.comparison_score
                }
                for rp in self.rejected_paths
            ],
            'decision_type': self.decision_type,
            'timestamp': self.timestamp,
            'confidence': self.confidence
        }

    def format(self) -> str:
        """Format explanation as human-readable string."""
        lines = [
            "=" * 80,
            f"Routing Decision Explanation: {self.source} → {self.destination}",
            "=" * 80,
            f"\nDecision Type: {self.decision_type}",
            f"Confidence: {self.confidence:.2%}",
            f"\nSelected Path: {' → '.join(self.selected_path.path)}",
            f"Path Length: {self.selected_path.path_length} hops",
            f"Total Potential: {self.selected_path.total_potential:.4f}",
            f"Average Potential: {self.selected_path.avg_potential:.4f}",
            f"Maximum Potential: {self.selected_path.max_potential:.4f}",
            f"\nPrimary Reason: {self.selected_path.primary_reason}",
            f"\nDecision Factors:",
        ]

        for factor in self.selected_path.decision_factors:
            lines.append(f"  - {factor.value.replace('_', ' ').title()}")

        lines.append("\nLink Analysis:")
        for le in self.selected_path.link_explanations:
            lines.append(f"  {le.link[0]} → {le.link[1]}:")
            lines.append(f"    Potential: {le.potential:.4f}")
            lines.append(f"    Current Utilization: {le.current_utilization:.2%}")
            lines.append(f"    Predicted Utilization: {le.predicted_utilization:.2%}")
            lines.append(f"    Centrality: {le.centrality:.4f}")
            lines.append(f"    Burst Trend: {le.burst_trend:.4f}")
            lines.append(f"    Reason: {le.reason}")

        if self.rejected_paths:
            lines.append("\nRejected Alternatives:")
            for rp in self.rejected_paths:
                lines.append(f"  {' → '.join(rp.path)}:")
                lines.append(f"    Total Potential: {rp.total_potential:.4f}")
                lines.append(f"    Rejection Reason: {rp.rejection_reason}")
                lines.append(f"    Comparison Score: {rp.comparison_score:.2%} worse")

        lines.append("=" * 80)
        return "\n".join(lines)


class ExplainabilityEngine:
    """
    Engine for generating explanations for routing decisions.

    This class analyzes routing decisions and provides human-readable
    explanations for why specific paths were chosen.
    """

    def __init__(self, G: nx.Graph):
        """
        Initialize explainability engine.

        Args:
            G: Network topology graph
        """
        self.G = G
        self.explanation_history: List[RoutingExplanation] = []

    def explain_routing_decision(self,
                                 source: str,
                                 destination: str,
                                 selected_path: List[str],
                                 link_potentials: Dict[Tuple[str, str], float],
                                 rejected_paths: Optional[List[List[str]]] = None,
                                 decision_type: str = "normal",
                                 config: Optional[Dict] = None) -> RoutingExplanation:
        """
        Generate explanation for a routing decision.

        Args:
            source: Source node
            destination: Destination node
            selected_path: Selected path
            link_potentials: Current link potentials
            rejected_paths: List of rejected paths (optional)
            decision_type: Type of decision ('normal', 'proactive', 'load_balance')
            config: Configuration with potential weights (optional)

        Returns:
            RoutingExplanation with detailed analysis
        """
        if config is None:
            config = {'alpha': 0.4, 'beta': 0.3, 'gamma': 0.2, 'delta': 0.1}

        # Generate link explanations
        link_explanations = []
        for i in range(len(selected_path) - 1):
            link = (selected_path[i], selected_path[i + 1])
            potential = link_potentials.get(link, 1.0)

            # Generate explanation for this link
            le = self._explain_link(link, potential, config)
            link_explanations.append(le)

        # Compute path statistics
        total_potential = sum(le.potential for le in link_explanations)
        max_potential = max(le.potential for le in link_explanations) if link_explanations else 0.0
        avg_potential = total_potential / len(link_explanations) if link_explanations else 0.0

        # Determine decision factors
        decision_factors = self._determine_decision_factors(link_explanations, config)

        # Generate primary reason
        primary_reason = self._generate_primary_reason(
            link_explanations, decision_factors, decision_type
        )

        # Create path explanation
        path_explanation = PathExplanation(
            path=selected_path,
            total_potential=total_potential,
            max_potential=max_potential,
            avg_potential=avg_potential,
            path_length=len(selected_path) - 1,
            link_explanations=link_explanations,
            decision_factors=decision_factors,
            primary_reason=primary_reason
        )

        # Generate rejected path explanations
        rejected_explanations = []
        if rejected_paths:
            for rp in rejected_paths:
                rp_potential = sum(
                    link_potentials.get((rp[i], rp[i + 1]), 1.0)
                    for i in range(len(rp) - 1)
                )
                rejected_explanations.append(RejectedPath(
                    path=rp,
                    total_potential=rp_potential,
                    rejection_reason=self._explain_rejection(rp, rp_potential, total_potential),
                    comparison_score=(rp_potential - total_potential) / total_potential if total_potential > 0 else 0.0
                ))

        # Compute confidence
        confidence = self._compute_confidence(path_explanation, rejected_explanations)

        # Create routing explanation
        explanation = RoutingExplanation(
            source=source,
            destination=destination,
            selected_path=path_explanation,
            rejected_paths=rejected_explanations,
            decision_type=decision_type,
            timestamp=0.0,  # Would be set by caller
            confidence=confidence
        )

        # Store in history
        self.explanation_history.append(explanation)

        return explanation

    def _explain_link(self, link: Tuple[str, str], potential: float, config: Dict) -> LinkExplanation:
        """
        Generate explanation for a single link.

        Args:
            link: Link tuple (u, v)
            potential: Link potential value
            config: Configuration with potential weights

        Returns:
            LinkExplanation with detailed analysis
        """
        # For now, use placeholder values
        # In a real implementation, these would come from the potential engine
        current_utilization = potential * 0.8  # Approximation
        predicted_utilization = potential * 0.9  # Approximation
        centrality = potential * 0.3  # Approximation
        burst_trend = potential * 0.1  # Approximation

        # Compute contribution
        contribution = potential

        # Generate reason
        if potential < 0.2:
            reason = "Low congestion - excellent choice"
        elif potential < 0.4:
            reason = "Moderate congestion - good choice"
        elif potential < 0.6:
            reason = "Acceptable congestion - reasonable choice"
        elif potential < 0.8:
            reason = "High congestion - may cause delays"
        else:
            reason = "Severe congestion - avoid if possible"

        return LinkExplanation(
            link=link,
            current_utilization=current_utilization,
            predicted_utilization=predicted_utilization,
            centrality=centrality,
            burst_trend=burst_trend,
            potential=potential,
            contribution=contribution,
            reason=reason
        )

    def _determine_decision_factors(self,
                                    link_explanations: List[LinkExplanation],
                                    config: Dict) -> List[DecisionFactor]:
        """
        Determine which factors influenced the routing decision.

        Args:
            link_explanations: List of link explanations
            config: Configuration with potential weights

        Returns:
            List of decision factors
        """
        factors = []

        # Check if current utilization was a major factor
        avg_current = np.mean([le.current_utilization for le in link_explanations])
        if avg_current > 0.5:
            factors.append(DecisionFactor.CURRENT_UTILIZATION)

        # Check if predicted utilization was a major factor
        avg_predicted = np.mean([le.predicted_utilization for le in link_explanations])
        if avg_predicted > 0.5:
            factors.append(DecisionFactor.PREDICTED_UTILIZATION)

        # Check if centrality was a major factor
        avg_centrality = np.mean([le.centrality for le in link_explanations])
        if avg_centrality > 0.3:
            factors.append(DecisionFactor.CENTRALITY)

        # Check if burst trend was a major factor
        avg_burst = np.mean([le.burst_trend for le in link_explanations])
        if avg_burst > 0.1:
            factors.append(DecisionFactor.BURST_TREND)

        # Always include total potential
        factors.append(DecisionFactor.TOTAL_POTENTIAL)

        # Check path length
        path_length = len(link_explanations)
        if path_length > 5:
            factors.append(DecisionFactor.PATH_LENGTH)

        return factors

    def _generate_primary_reason(self,
                                 link_explanations: List[LinkExplanation],
                                 decision_factors: List[DecisionFactor],
                                 decision_type: str) -> str:
        """
        Generate primary reason for the routing decision.

        Args:
            link_explanations: List of link explanations
            decision_factors: List of decision factors
            decision_type: Type of decision

        Returns:
            Human-readable primary reason
        """
        if decision_type == "proactive":
            return "Proactive rerouting to avoid predicted congestion"
        elif decision_type == "load_balance":
            return "Load balancing to distribute traffic evenly"
        else:
            # Normal routing decision
            avg_potential = np.mean([le.potential for le in link_explanations])

            if avg_potential < 0.3:
                return "Selected for low congestion and optimal performance"
            elif avg_potential < 0.5:
                return "Selected as a reasonable path with moderate congestion"
            else:
                return "Selected as the best available option despite high congestion"

    def _explain_rejection(self, path: List[str], potential: float, selected_potential: float) -> str:
        """
        Explain why a path was rejected.

        Args:
            path: Rejected path
            potential: Total potential of rejected path
            selected_potential: Total potential of selected path

        Returns:
            Human-readable rejection reason
        """
        if potential > selected_potential * 1.5:
            return "Significantly higher congestion than selected path"
        elif potential > selected_potential * 1.2:
            return "Higher congestion than selected path"
        elif len(path) > 10:
            return "Too many hops - would cause excessive delay"
        else:
            return "Slightly worse than selected path"

    def _compute_confidence(self,
                           path_explanation: PathExplanation,
                           rejected_explanations: List[RejectedPath]) -> float:
        """
        Compute confidence in the routing decision.

        Args:
            path_explanation: Selected path explanation
            rejected_explanations: List of rejected path explanations

        Returns:
            Confidence score (0.0 to 1.0)
        """
        if not rejected_explanations:
            return 0.5  # Neutral confidence if no alternatives

        # Compute how much better the selected path is
        worst_rejected = max(rp.comparison_score for rp in rejected_explanations)

        if worst_rejected > 0.5:
            return 0.9  # High confidence
        elif worst_rejected > 0.2:
            return 0.7  # Medium confidence
        else:
            return 0.5  # Low confidence

    def get_explanation_history(self) -> List[RoutingExplanation]:
        """Get history of all explanations."""
        return self.explanation_history

    def clear_history(self):
        """Clear explanation history."""
        self.explanation_history.clear()

    def get_summary_statistics(self) -> Dict:
        """
        Get summary statistics of routing decisions.

        Returns:
            Dictionary with statistics
        """
        if not self.explanation_history:
            return {}

        decision_types = {}
        avg_confidence = 0.0
        avg_path_length = 0.0

        for exp in self.explanation_history:
            decision_types[exp.decision_type] = decision_types.get(exp.decision_type, 0) + 1
            avg_confidence += exp.confidence
            avg_path_length += exp.selected_path.path_length

        n = len(self.explanation_history)

        return {
            'total_decisions': n,
            'decision_types': decision_types,
            'average_confidence': avg_confidence / n,
            'average_path_length': avg_path_length / n,
        }
