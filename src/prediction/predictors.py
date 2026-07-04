"""
Time-series forecasting predictors for link utilization.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional
from collections import deque


class BasePredictor(ABC):
    """Base class for all time-series predictors."""

    def __init__(self, window_size: int = 10):
        """
        Initialize predictor.

        Args:
            window_size: Number of historical samples to consider
        """
        self.window_size = window_size
        self.history: deque = deque(maxlen=window_size)

    def add_sample(self, value: float):
        """Add a new sample to the history."""
        self.history.append(value)

    def predict(self, steps: int = 1) -> float:
        """
        Predict future value(s).

        Args:
            steps: Number of steps ahead to predict

        Returns:
            Predicted value
        """
        if len(self.history) < 2:
            return self.history[-1] if self.history else 0.0
        return self._predict(steps)

    @abstractmethod
    def _predict(self, steps: int) -> float:
        """Internal prediction method to be implemented by subclasses."""
        pass

    def reset(self):
        """Clear prediction history."""
        self.history.clear()


class SMAPredictor(BasePredictor):
    """Simple Moving Average predictor."""

    def _predict(self, steps: int) -> float:
        """
        Predict using simple moving average.

        For multi-step prediction, returns the same average value.
        """
        if not self.history:
            return 0.0
        return sum(self.history) / len(self.history)


class ExponentialSmoothingPredictor(BasePredictor):
    """Exponential Smoothing predictor (Holt-Winters simple)."""

    def __init__(self, window_size: int = 10, alpha: float = 0.3):
        """
        Initialize exponential smoothing predictor.

        Args:
            window_size: Number of historical samples to consider
            alpha: Smoothing factor (0.0 to 1.0), higher = more weight to recent data
        """
        super().__init__(window_size)
        self.alpha = alpha
        self._smoothed: Optional[float] = None

    def add_sample(self, value: float):
        """Add a new sample and update smoothed value."""
        super().add_sample(value)
        if self._smoothed is None:
            self._smoothed = value
        else:
            self._smoothed = self.alpha * value + (1 - self.alpha) * self._smoothed

    def _predict(self, steps: int) -> float:
        """
        Predict using exponential smoothing.

        For multi-step prediction, returns the same smoothed value.
        """
        if self._smoothed is None:
            return sum(self.history) / len(self.history) if self.history else 0.0
        return self._smoothed

    def reset(self):
        """Clear prediction history and smoothed value."""
        super().reset()
        self._smoothed = None


class LinearRegressionPredictor(BasePredictor):
    """Linear Regression trend predictor."""

    def __init__(self, window_size: int = 10):
        """
        Initialize linear regression predictor.

        Args:
            window_size: Number of historical samples to consider
        """
        super().__init__(window_size)
        self._slope: Optional[float] = None
        self._intercept: Optional[float] = None

    def _predict(self, steps: int) -> float:
        """
        Predict using linear regression.

        For multi-step prediction, extrapolates the trend.

        Args:
            steps: Number of steps ahead to predict

        Returns:
            Predicted value
        """
        if len(self.history) < 2:
            return self.history[-1] if self.history else 0.0

        # Fit linear regression
        x = np.arange(len(self.history))
        y = np.array(self.history)

        # Calculate slope and intercept
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        numerator = np.sum((x - x_mean) * (y - y_mean))
        denominator = np.sum((x - x_mean) ** 2)

        if denominator == 0:
            return y_mean

        slope = numerator / denominator
        intercept = y_mean - slope * x_mean

        # Cache for future use
        self._slope = slope
        self._intercept = intercept

        # Predict steps ahead
        predicted = slope * (len(self.history) - 1 + steps) + intercept

        # Clamp to valid range [0, 1]
        return max(0.0, min(1.0, predicted))

    def get_trend(self) -> float:
        """
        Get the current trend (slope).

        Returns:
            Trend value (positive = increasing, negative = decreasing)
        """
        if self._slope is None:
            self._predict(1)
        return self._slope if self._slope is not None else 0.0

    def reset(self):
        """Clear prediction history and cached parameters."""
        super().reset()
        self._slope = None
        self._intercept = None
