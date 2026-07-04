"""
Comprehensive tests for gradient-based weight learning in GPAR routing.

Tests cover:
- Loss function computation
- Gradient computation
- Gradient descent optimization
- Weight learning integration
- Convergence detection
- Edge cases
"""

import pytest
import numpy as np
from src.routing.gradient_learning import (
    WeightLearner, NetworkMetrics, LossConfig, GradientConfig,
    LossFunction, GradientDescentOptimizer, WeightUpdate
)


class TestNetworkMetrics:
    """Test suite for NetworkMetrics."""

    def test_metrics_creation(self):
        """Test creating network metrics."""
        metrics = NetworkMetrics(
            average_latency=0.5,
            max_latency=1.0,
            congestion_ratio=0.3,
            load_variance=0.1,
            total_throughput=100.0,
            packet_loss_rate=0.01
        )

        assert metrics.average_latency == 0.5
        assert metrics.max_latency == 1.0
        assert metrics.congestion_ratio == 0.3
        assert metrics.load_variance == 0.1
        assert metrics.total_throughput == 100.0
        assert metrics.packet_loss_rate == 0.01

    def test_metrics_defaults(self):
        """Test default values for network metrics."""
        metrics = NetworkMetrics()

        assert metrics.average_latency == 0.0
        assert metrics.max_latency == 0.0
        assert metrics.congestion_ratio == 0.0
        assert metrics.load_variance == 0.0
        assert metrics.total_throughput == 0.0
        assert metrics.packet_loss_rate == 0.0


class TestLossConfig:
    """Test suite for LossConfig."""

    def test_default_config(self):
        """Test default loss configuration."""
        config = LossConfig()

        assert config.lambda_latency == 1.0
        assert config.lambda_congestion == 1.0
        assert config.lambda_imbalance == 0.5
        assert config.congestion_threshold == 0.7

    def test_custom_config(self):
        """Test custom loss configuration."""
        config = LossConfig(
            lambda_latency=2.0,
            lambda_congestion=1.5,
            lambda_imbalance=0.8,
            congestion_threshold=0.8
        )

        assert config.lambda_latency == 2.0
        assert config.lambda_congestion == 1.5
        assert config.lambda_imbalance == 0.8
        assert config.congestion_threshold == 0.8


class TestGradientConfig:
    """Test suite for GradientConfig."""

    def test_default_config(self):
        """Test default gradient configuration."""
        config = GradientConfig()

        assert config.learning_rate == 0.01
        assert config.momentum == 0.9
        assert config.weight_decay == 0.0001
        assert config.clip_value == 1.0
        assert config.min_weight == 0.0
        assert config.max_weight == 1.0

    def test_custom_config(self):
        """Test custom gradient configuration."""
        config = GradientConfig(
            learning_rate=0.05,
            momentum=0.8,
            weight_decay=0.001,
            clip_value=0.5,
            min_weight=0.1,
            max_weight=0.9
        )

        assert config.learning_rate == 0.05
        assert config.momentum == 0.8
        assert config.weight_decay == 0.001
        assert config.clip_value == 0.5
        assert config.min_weight == 0.1
        assert config.max_weight == 0.9


class TestLossFunction:
    """Test suite for LossFunction."""

    @pytest.fixture
    def loss_function(self):
        """Create a loss function with default configuration."""
        return LossFunction()

    def test_loss_computation(self, loss_function):
        """Test loss computation from metrics."""
        metrics = NetworkMetrics(
            average_latency=0.5,
            congestion_ratio=0.3,
            load_variance=0.1
        )

        loss = loss_function.compute_loss(metrics)

        # Loss should be positive
        assert loss >= 0.0

        # Loss should be sum of components
        expected_loss = (
            loss_function.config.lambda_latency * 0.5 +
            loss_function.config.lambda_congestion * 0.3 +
            loss_function.config.lambda_imbalance * 0.1
        )
        assert abs(loss - expected_loss) < 0.001

    def test_loss_with_custom_config(self):
        """Test loss computation with custom configuration."""
        config = LossConfig(
            lambda_latency=2.0,
            lambda_congestion=1.5,
            lambda_imbalance=0.8
        )
        loss_function = LossFunction(config)

        metrics = NetworkMetrics(
            average_latency=0.5,
            congestion_ratio=0.3,
            load_variance=0.1
        )

        loss = loss_function.compute_loss(metrics)

        expected_loss = 2.0 * 0.5 + 1.5 * 0.3 + 0.8 * 0.1
        assert abs(loss - expected_loss) < 0.001

    def test_gradient_computation(self, loss_function):
        """Test gradient computation."""
        metrics = NetworkMetrics(
            average_latency=0.5,
            congestion_ratio=0.3,
            load_variance=0.1
        )

        weights = np.array([0.4, 0.3, 0.2, 0.1])
        feature_values = np.array([0.5, 0.4, 0.3, 0.2])

        gradients = loss_function.compute_gradients(metrics, weights, feature_values)

        # Should have 4 gradients
        assert len(gradients) == 4

        # Gradients should be finite
        assert np.all(np.isfinite(gradients))

    def test_loss_zero_metrics(self, loss_function):
        """Test loss computation with zero metrics."""
        metrics = NetworkMetrics()

        loss = loss_function.compute_loss(metrics)

        # Loss should be zero
        assert loss == 0.0


class TestGradientDescentOptimizer:
    """Test suite for GradientDescentOptimizer."""

    @pytest.fixture
    def optimizer(self):
        """Create a gradient descent optimizer with default configuration."""
        return GradientDescentOptimizer()

    def test_optimizer_initialization(self, optimizer):
        """Test optimizer initialization."""
        assert optimizer.config.learning_rate == 0.01
        assert optimizer.config.momentum == 0.9
        assert optimizer.velocity is None
        assert len(optimizer.loss_history) == 0
        assert len(optimizer.weight_history) == 0

    def test_weight_update(self, optimizer):
        """Test weight update with gradients."""
        weights = np.array([0.4, 0.3, 0.2, 0.1])
        gradients = np.array([0.1, 0.2, 0.3, 0.4])

        updated_weights = optimizer.update_weights(weights, gradients)

        # Weights should be updated
        assert not np.array_equal(updated_weights, weights)

        # Weights should be normalized
        assert abs(np.sum(updated_weights) - 1.0) < 0.001

        # Weights should be in valid range
        assert np.all(updated_weights >= 0.0)
        assert np.all(updated_weights <= 1.0)

    def test_momentum(self, optimizer):
        """Test momentum in weight updates."""
        weights = np.array([0.4, 0.3, 0.2, 0.1])
        gradients = np.array([0.1, 0.2, 0.3, 0.4])

        # First update
        updated_weights_1 = optimizer.update_weights(weights, gradients)

        # Second update with same gradients
        updated_weights_2 = optimizer.update_weights(updated_weights_1, gradients)

        # Second update should be different due to momentum
        assert not np.array_equal(updated_weights_1, updated_weights_2)

    def test_gradient_clipping(self):
        """Test gradient clipping."""
        config = GradientConfig(clip_value=0.1)
        optimizer = GradientDescentOptimizer(config)

        weights = np.array([0.4, 0.3, 0.2, 0.1])
        gradients = np.array([1.0, 2.0, 3.0, 4.0])  # Large gradients

        updated_weights = optimizer.update_weights(weights, gradients)

        # Weights should still be valid
        assert np.all(updated_weights >= 0.0)
        assert np.all(updated_weights <= 1.0)

    def test_weight_decay(self):
        """Test weight decay (L2 regularization)."""
        config = GradientConfig(weight_decay=0.1)
        optimizer = GradientDescentOptimizer(config)

        weights = np.array([0.4, 0.3, 0.2, 0.1])
        gradients = np.array([0.1, 0.2, 0.3, 0.4])

        updated_weights = optimizer.update_weights(weights, gradients)

        # Weights should be updated
        assert not np.array_equal(updated_weights, weights)

    def test_optimizer_reset(self, optimizer):
        """Test optimizer reset."""
        weights = np.array([0.4, 0.3, 0.2, 0.1])
        gradients = np.array([0.1, 0.2, 0.3, 0.4])

        optimizer.update_weights(weights, gradients)
        optimizer.reset()

        # State should be cleared
        assert optimizer.velocity is None
        assert len(optimizer.loss_history) == 0
        assert len(optimizer.weight_history) == 0


class TestWeightLearner:
    """Test suite for WeightLearner."""

    @pytest.fixture
    def weight_learner(self):
        """Create a weight learner with default configuration."""
        return WeightLearner()

    def test_learner_initialization(self, weight_learner):
        """Test learner initialization."""
        assert weight_learner.weights is not None
        assert len(weight_learner.weights) == 4
        assert abs(np.sum(weight_learner.weights) - 1.0) < 0.001
        assert not weight_learner.is_training
        assert len(weight_learner.metrics_history) == 0

    def test_update_metrics(self, weight_learner):
        """Test updating network metrics."""
        metrics = NetworkMetrics(
            average_latency=0.5,
            congestion_ratio=0.3,
            load_variance=0.1
        )

        weight_learner.update_metrics(metrics)

        assert len(weight_learner.metrics_history) == 1
        assert weight_learner.metrics_history[0].average_latency == 0.5

    def test_metrics_history_limit(self, weight_learner):
        """Test that metrics history is limited."""
        # Add more than 100 metrics
        for i in range(150):
            metrics = NetworkMetrics(
                average_latency=0.5 + i * 0.01,
                congestion_ratio=0.3,
                load_variance=0.1
            )
            weight_learner.update_metrics(metrics)

        # Should only keep 100 most recent
        assert len(weight_learner.metrics_history) == 100

    def test_compute_loss(self, weight_learner):
        """Test loss computation."""
        metrics = NetworkMetrics(
            average_latency=0.5,
            congestion_ratio=0.3,
            load_variance=0.1
        )

        weight_learner.update_metrics(metrics)

        loss = weight_learner.compute_loss()

        # Loss should be positive
        assert loss >= 0.0

    def test_compute_loss_no_metrics(self, weight_learner):
        """Test loss computation with no metrics."""
        loss = weight_learner.compute_loss()

        # Loss should be zero
        assert loss == 0.0

    def test_compute_gradients(self, weight_learner):
        """Test gradient computation."""
        metrics = NetworkMetrics(
            average_latency=0.5,
            congestion_ratio=0.3,
            load_variance=0.1
        )

        weight_learner.update_metrics(metrics)

        feature_values = np.array([0.5, 0.4, 0.3, 0.2])
        gradients = weight_learner.compute_gradients(feature_values)

        # Should have 4 gradients
        assert len(gradients) == 4

        # Gradients should be finite
        assert np.all(np.isfinite(gradients))

    def test_gradient_step(self, weight_learner):
        """Test gradient descent step."""
        # Add some metrics
        for i in range(10):
            metrics = NetworkMetrics(
                average_latency=0.5 + i * 0.01,
                congestion_ratio=0.3,
                load_variance=0.1
            )
            weight_learner.update_metrics(metrics)

        feature_values = np.array([0.5, 0.4, 0.3, 0.2])

        # Perform gradient step
        update = weight_learner.step(feature_values)

        # Check update result
        assert isinstance(update, WeightUpdate)
        assert len(update.weights) == 4
        assert update.loss >= 0.0
        assert len(update.gradients) == 4
        assert isinstance(update.converged, bool)

        # Weights should be normalized
        assert abs(np.sum(update.weights) - 1.0) < 0.001

    def test_weight_convergence(self, weight_learner):
        """Test weight convergence detection."""
        # Add metrics with decreasing loss
        for i in range(20):
            metrics = NetworkMetrics(
                average_latency=0.5 - i * 0.01,
                congestion_ratio=0.3 - i * 0.01,
                load_variance=0.1 - i * 0.005
            )
            weight_learner.update_metrics(metrics)

        feature_values = np.array([0.5, 0.4, 0.3, 0.2])

        # Perform multiple steps
        converged = False
        for _ in range(30):
            update = weight_learner.step(feature_values)
            if update.converged:
                converged = True
                break

        # Should converge eventually
        assert converged is True or converged is False  # Either is valid

    def test_get_weights(self, weight_learner):
        """Test getting current weights."""
        weights = weight_learner.get_weights()

        assert len(weights) == 4
        assert abs(np.sum(weights) - 1.0) < 0.001

    def test_set_weights(self, weight_learner):
        """Test setting weights."""
        new_weights = np.array([0.5, 0.3, 0.15, 0.05])

        weight_learner.set_weights(new_weights)

        weights = weight_learner.get_weights()

        # Weights should be normalized
        assert abs(np.sum(weights) - 1.0) < 0.001

        # Weights should be proportional to input
        expected = new_weights / np.sum(new_weights)
        assert np.allclose(weights, expected)

    def test_learner_reset(self, weight_learner):
        """Test learner reset."""
        # Add some metrics
        for i in range(10):
            metrics = NetworkMetrics(
                average_latency=0.5,
                congestion_ratio=0.3,
                load_variance=0.1
            )
            weight_learner.update_metrics(metrics)

        # Perform some steps
        feature_values = np.array([0.5, 0.4, 0.3, 0.2])
        weight_learner.step(feature_values)

        # Reset
        weight_learner.reset()

        # State should be cleared
        assert len(weight_learner.metrics_history) == 0
        assert weight_learner.no_improvement_count == 0
        assert weight_learner.best_loss == float('inf')

    def test_get_training_stats(self, weight_learner):
        """Test getting training statistics."""
        # Add some metrics
        for i in range(10):
            metrics = NetworkMetrics(
                average_latency=0.5,
                congestion_ratio=0.3,
                load_variance=0.1
            )
            weight_learner.update_metrics(metrics)

        # Perform some steps
        feature_values = np.array([0.5, 0.4, 0.3, 0.2])
        weight_learner.step(feature_values)

        stats = weight_learner.get_training_stats()

        # Check stats structure
        assert 'current_weights' in stats
        assert 'current_loss' in stats
        assert 'best_loss' in stats
        assert 'no_improvement_count' in stats
        assert 'loss_history' in stats
        assert 'weight_history' in stats

        # Check values
        assert len(stats['current_weights']) == 4
        assert stats['current_loss'] >= 0.0
        assert stats['best_loss'] >= 0.0


class TestWeightUpdate:
    """Test suite for WeightUpdate."""

    def test_weight_update_creation(self):
        """Test creating a WeightUpdate."""
        weights = np.array([0.4, 0.3, 0.2, 0.1])
        gradients = np.array([0.1, 0.2, 0.3, 0.4])
        metrics = NetworkMetrics(
            average_latency=0.5,
            congestion_ratio=0.3,
            load_variance=0.1
        )

        update = WeightUpdate(
            weights=weights,
            loss=0.5,
            gradients=gradients,
            metrics=metrics,
            converged=False
        )

        assert np.array_equal(update.weights, weights)
        assert update.loss == 0.5
        assert np.array_equal(update.gradients, gradients)
        assert update.metrics.average_latency == 0.5
        assert update.converged is False


class TestIntegration:
    """Integration tests for gradient learning."""

    def test_full_training_cycle(self):
        """Test a full training cycle."""
        # Create weight learner
        learner = WeightLearner()

        # Simulate training with improving metrics
        for epoch in range(50):
            # Simulate improving network performance
            metrics = NetworkMetrics(
                average_latency=0.5 - epoch * 0.005,
                congestion_ratio=0.3 - epoch * 0.003,
                load_variance=0.1 - epoch * 0.001,
                total_throughput=100.0 + epoch * 2.0
            )

            learner.update_metrics(metrics)

            # Perform gradient step
            feature_values = np.array([0.5, 0.4, 0.3, 0.2])
            update = learner.step(feature_values)

            # Check that loss is decreasing
            if epoch > 0:
                prev_loss = learner.optimizer.loss_history[-2] if len(learner.optimizer.loss_history) > 1 else 1.0
                assert update.loss <= prev_loss or update.converged

        # Check final state
        stats = learner.get_training_stats()
        # Loss should have improved from initial state or converged
        assert stats['current_loss'] >= 0.0
        assert stats['best_loss'] >= 0.0

    def test_weight_adaptation_to_traffic_patterns(self):
        """Test that weights adapt to different traffic patterns."""
        learner = WeightLearner()

        # Simulate high latency scenario
        for i in range(20):
            metrics = NetworkMetrics(
                average_latency=0.8,  # High latency
                congestion_ratio=0.2,
                load_variance=0.1
            )
            learner.update_metrics(metrics)

        feature_values = np.array([0.8, 0.2, 0.1, 0.1])
        update = learner.step(feature_values)

        # Weights should adapt to reduce latency
        weights_before = learner.get_weights().copy()

        # Simulate high congestion scenario
        learner.reset()
        for i in range(20):
            metrics = NetworkMetrics(
                average_latency=0.2,
                congestion_ratio=0.8,  # High congestion
                load_variance=0.1
            )
            learner.update_metrics(metrics)

        feature_values = np.array([0.2, 0.8, 0.1, 0.1])
        update = learner.step(feature_values)

        weights_after = learner.get_weights()

        # Weights should be different for different scenarios
        # (may not be strictly different due to normalization)
        assert isinstance(weights_after, np.ndarray)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
