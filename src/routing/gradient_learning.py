"""
Gradient-based weight learning for GPAR routing.

This module implements gradient descent optimization to learn optimal potential weights
(α, β, γ, δ) based on network performance metrics.

Research-Level Design:
----------------------
Instead of using fixed weights for the potential function, we learn them using gradient
descent to minimize a loss function that combines average latency and congestion penalty.

Potential Function:
    P = α·U + β·Û + γ·C + δ·B

Loss Function:
    J = λ₁·average_latency + λ₂·congestion_penalty + λ₃·load_imbalance

Gradient Descent Update:
    α = α - η·∂J/∂α
    β = β - η·∂J/∂β
    γ = γ - η·∂J/∂γ
    δ = δ - η·∂J/∂δ

This creates a self-tuning routing system that adapts to network conditions.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from collections import deque
import time


@dataclass
class LossConfig:
    """Configuration for loss function computation."""
    lambda_latency: float = 1.0      # Weight for average latency
    lambda_congestion: float = 1.0   # Weight for congestion penalty
    lambda_imbalance: float = 0.5   # Weight for load imbalance
    congestion_threshold: float = 0.7  # Threshold for congestion penalty


@dataclass
class GradientConfig:
    """Configuration for gradient descent optimization."""
    learning_rate: float = 0.01      # Learning rate (η)
    momentum: float = 0.9            # Momentum coefficient
    weight_decay: float = 0.0001    # L2 regularization
    clip_value: float = 1.0          # Gradient clipping value
    min_weight: float = 0.0          # Minimum weight value
    max_weight: float = 1.0          # Maximum weight value


@dataclass
class NetworkMetrics:
    """Network performance metrics for loss computation."""
    average_latency: float = 0.0
    max_latency: float = 0.0
    congestion_ratio: float = 0.0    # Ratio of congested links
    load_variance: float = 0.0      # Variance of link utilization
    total_throughput: float = 0.0
    packet_loss_rate: float = 0.0
    timestamp: float = 0.0


@dataclass
class WeightUpdate:
    """Result of weight update."""
    weights: np.ndarray              # Updated weights [α, β, γ, δ]
    loss: float                     # Current loss value
    gradients: np.ndarray          # Gradients [∂J/∂α, ∂J/∂β, ∂J/∂γ, ∂J/∂δ]
    metrics: NetworkMetrics         # Network metrics
    converged: bool = False         # Whether weights have converged


class LossFunction:
    """
    Loss function for routing optimization.

    Combines multiple network performance metrics into a single loss value.
    """

    def __init__(self, config: Optional[LossConfig] = None):
        """
        Initialize loss function.

        Args:
            config: Loss function configuration
        """
        self.config = config or LossConfig()

    def compute_loss(self, metrics: NetworkMetrics) -> float:
        """
        Compute loss value from network metrics.

        Args:
            metrics: Network performance metrics

        Returns:
            Loss value (lower is better)
        """
        # Latency component
        latency_loss = self.config.lambda_latency * metrics.average_latency

        # Congestion penalty
        congestion_loss = self.config.lambda_congestion * metrics.congestion_ratio

        # Load imbalance penalty
        imbalance_loss = self.config.lambda_imbalance * metrics.load_variance

        # Total loss
        total_loss = latency_loss + congestion_loss + imbalance_loss

        return total_loss

    def compute_gradients(self, metrics: NetworkMetrics,
                         weights: np.ndarray,
                         feature_values: np.ndarray) -> np.ndarray:
        """
        Compute gradients of loss with respect to weights.

        The gradient computation uses the chain rule:
        ∂J/∂w = ∂J/∂P · ∂P/∂w

        Where:
        - J is the loss function
        - P is the potential function
        - w is the weight (α, β, γ, δ)

        Args:
            metrics: Network performance metrics
            weights: Current weights [α, β, γ, δ]
            feature_values: Feature values [U, Û, C, B] for each link

        Returns:
            Gradients [∂J/∂α, ∂J/∂β, ∂J/∂γ, ∂J/∂δ]
        """
        # Compute loss components
        latency_loss = self.config.lambda_latency * metrics.average_latency
        congestion_loss = self.config.lambda_congestion * metrics.congestion_ratio
        imbalance_loss = self.config.lambda_imbalance * metrics.load_variance

        # Compute gradients using finite differences
        # This is a simplified approach - in practice, you'd use backpropagation
        # through the routing decisions

        gradients = np.zeros(4)

        # Gradient for each weight component
        for i in range(4):
            # Perturb the weight
            epsilon = 0.01
            perturbed_weights = weights.copy()
            perturbed_weights[i] += epsilon

            # Compute perturbed loss
            perturbed_loss = self._compute_perturbed_loss(
                metrics, perturbed_weights, feature_values
            )

            # Finite difference gradient
            gradients[i] = (perturbed_loss - self.compute_loss(metrics)) / epsilon

        return gradients

    def _compute_perturbed_loss(self, metrics: NetworkMetrics,
                                weights: np.ndarray,
                                feature_values: np.ndarray) -> float:
        """
        Compute loss with perturbed weights.

        This simulates how changing weights affects the loss by considering
        the impact on potential values.

        Args:
            metrics: Network performance metrics
            weights: Perturbed weights
            feature_values: Feature values for each link

        Returns:
            Perturbed loss value
        """
        # Compute weighted potential
        potential = np.dot(weights, feature_values)

        # Simulate impact on metrics
        # Higher potential → higher latency
        latency_impact = potential * 0.1

        # Higher potential → more congestion
        congestion_impact = potential * 0.05

        # Compute perturbed loss
        perturbed_metrics = NetworkMetrics(
            average_latency=metrics.average_latency + latency_impact,
            congestion_ratio=metrics.congestion_ratio + congestion_impact,
            load_variance=metrics.load_variance
        )

        return self.compute_loss(perturbed_metrics)


class GradientDescentOptimizer:
    """
    Gradient descent optimizer for learning optimal routing weights.

    Uses momentum and gradient clipping for stable convergence.
    """

    def __init__(self, config: Optional[GradientConfig] = None):
        """
        Initialize gradient descent optimizer.

        Args:
            config: Gradient descent configuration
        """
        self.config = config or GradientConfig()

        # Momentum terms
        self.velocity: Optional[np.ndarray] = None

        # Training history
        self.loss_history: deque = deque(maxlen=100)
        self.weight_history: deque = deque(maxlen=100)

    def update_weights(self, weights: np.ndarray, gradients: np.ndarray) -> np.ndarray:
        """
        Update weights using gradient descent with momentum.

        Args:
            weights: Current weights [α, β, γ, δ]
            gradients: Gradients [∂J/∂α, ∂J/∂β, ∂J/∂γ, ∂J/∂δ]

        Returns:
            Updated weights
        """
        # Initialize velocity if needed
        if self.velocity is None:
            self.velocity = np.zeros_like(weights)

        # Clip gradients
        clipped_gradients = np.clip(
            gradients, -self.config.clip_value, self.config.clip_value
        )

        # Update velocity with momentum
        self.velocity = (
            self.config.momentum * self.velocity -
            self.config.learning_rate * clipped_gradients
        )

        # Update weights
        updated_weights = weights + self.velocity

        # Apply weight decay (L2 regularization)
        updated_weights -= self.config.learning_rate * self.config.weight_decay * weights

        # Clip weights to valid range
        updated_weights = np.clip(
            updated_weights,
            self.config.min_weight,
            self.config.max_weight
        )

        # Normalize weights to sum to 1.0
        updated_weights = updated_weights / np.sum(updated_weights)

        return updated_weights

    def reset(self):
        """Reset optimizer state."""
        self.velocity = None
        self.loss_history.clear()
        self.weight_history.clear()


class WeightLearner:
    """
    Learns optimal potential weights using gradient descent.

    This is the main component that integrates gradient-based optimization
    with the GPAR routing system.
    """

    def __init__(self,
                 loss_config: Optional[LossConfig] = None,
                 gradient_config: Optional[GradientConfig] = None):
        """
        Initialize weight learner.

        Args:
            loss_config: Loss function configuration
            gradient_config: Gradient descent configuration
        """
        self.loss_function = LossFunction(loss_config)
        self.optimizer = GradientDescentOptimizer(gradient_config)

        # Current weights [α, β, γ, δ]
        self.weights = np.array([0.4, 0.3, 0.2, 0.1])

        # Training state
        self.is_training = False
        self.convergence_threshold = 0.001
        self.patience = 10
        self.no_improvement_count = 0
        self.best_loss = float('inf')

        # Metrics history
        self.metrics_history: List[NetworkMetrics] = []

    def update_metrics(self, metrics: NetworkMetrics):
        """
        Update network metrics.

        Args:
            metrics: Current network performance metrics
        """
        self.metrics_history.append(metrics)

        # Keep only recent metrics
        if len(self.metrics_history) > 100:
            self.metrics_history.pop(0)

    def compute_loss(self) -> float:
        """
        Compute current loss from recent metrics.

        Returns:
            Current loss value
        """
        if not self.metrics_history:
            return 0.0

        # Use average of recent metrics
        recent_metrics = self._average_metrics()
        return self.loss_function.compute_loss(recent_metrics)

    def _average_metrics(self) -> NetworkMetrics:
        """
        Compute average of recent metrics.

        Returns:
            Average network metrics
        """
        if not self.metrics_history:
            return NetworkMetrics()

        n = len(self.metrics_history)

        avg_metrics = NetworkMetrics(
            average_latency=sum(m.average_latency for m in self.metrics_history) / n,
            max_latency=max(m.max_latency for m in self.metrics_history),
            congestion_ratio=sum(m.congestion_ratio for m in self.metrics_history) / n,
            load_variance=sum(m.load_variance for m in self.metrics_history) / n,
            total_throughput=sum(m.total_throughput for m in self.metrics_history) / n,
            packet_loss_rate=sum(m.packet_loss_rate for m in self.metrics_history) / n,
            timestamp=time.time()
        )

        return avg_metrics

    def compute_gradients(self, feature_values: np.ndarray) -> np.ndarray:
        """
        Compute gradients of loss with respect to weights.

        Args:
            feature_values: Feature values [U, Û, C, B] for each link

        Returns:
            Gradients [∂J/∂α, ∂J/∂β, ∂J/∂γ, ∂J/∂δ]
        """
        if not self.metrics_history:
            return np.zeros(4)

        recent_metrics = self._average_metrics()
        return self.loss_function.compute_gradients(
            recent_metrics, self.weights, feature_values
        )

    def step(self, feature_values: np.ndarray) -> WeightUpdate:
        """
        Perform one gradient descent step.

        Args:
            feature_values: Feature values [U, Û, C, B] for each link

        Returns:
            Weight update result
        """
        # Compute current loss
        loss = self.compute_loss()

        # Compute gradients
        gradients = self.compute_gradients(feature_values)

        # Update weights
        updated_weights = self.optimizer.update_weights(self.weights, gradients)

        # Check convergence
        converged = self._check_convergence(loss)

        # Update best loss
        if loss < self.best_loss:
            self.best_loss = loss
            self.no_improvement_count = 0
        else:
            self.no_improvement_count += 1

        # Store history
        self.optimizer.loss_history.append(loss)
        self.optimizer.weight_history.append(updated_weights.copy())

        # Update weights
        self.weights = updated_weights

        # Get current metrics
        recent_metrics = self._average_metrics() if self.metrics_history else NetworkMetrics()

        return WeightUpdate(
            weights=self.weights.copy(),
            loss=loss,
            gradients=gradients,
            metrics=recent_metrics,
            converged=converged
        )

    def _check_convergence(self, loss: float) -> bool:
        """
        Check if weights have converged.

        Args:
            loss: Current loss value

        Returns:
            True if converged
        """
        # Check if loss improvement is below threshold
        if len(self.optimizer.loss_history) > 1:
            loss_change = abs(loss - self.optimizer.loss_history[-2])
            if loss_change < self.convergence_threshold:
                return True

        # Check patience
        if self.no_improvement_count >= self.patience:
            return True

        return False

    def get_weights(self) -> np.ndarray:
        """Get current weights."""
        return self.weights.copy()

    def set_weights(self, weights: np.ndarray):
        """
        Set weights manually.

        Args:
            weights: New weights [α, β, γ, δ]
        """
        # Normalize weights
        weights = weights / np.sum(weights)
        self.weights = weights

    def reset(self):
        """Reset learner state."""
        self.optimizer.reset()
        self.metrics_history.clear()
        self.no_improvement_count = 0
        self.best_loss = float('inf')

    def get_training_stats(self) -> Dict:
        """
        Get training statistics.

        Returns:
            Dictionary with training statistics
        """
        return {
            'current_weights': self.weights.tolist(),
            'current_loss': self.compute_loss(),
            'best_loss': self.best_loss,
            'no_improvement_count': self.no_improvement_count,
            'loss_history': list(self.optimizer.loss_history),
            'weight_history': [w.tolist() for w in self.optimizer.weight_history],
        }
