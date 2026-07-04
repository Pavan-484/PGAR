"""
Prediction engine for managing multiple time-series predictors.

Supports adaptive predictor selection with hysteresis based on burst detection:
- If burst detected for N consecutive steps: Uses LinearRegression (extrapolates rapid increases)
- If stable for M consecutive steps: Reverts to ExponentialSmoothing (balances noise reduction and responsiveness)

Hysteresis prevents rapid predictor switching and ensures stable predictions.

This connects Phase 2 (burst detection) with Phase 3 (prediction) for proactive routing.
"""

import networkx as nx
from typing import Dict, Tuple, Optional, List, Callable
from collections import deque
from .predictors import BasePredictor, SMAPredictor, ExponentialSmoothingPredictor, LinearRegressionPredictor


class PredictionEngine:
    """
    Engine for managing predictions across network links.

    Supports adaptive predictor selection:
    - 'adaptive': Uses LinearRegression during bursts, ExponentialSmoothing otherwise
    - 'exponential': Default choice, balances noise reduction and responsiveness
    - 'linear': For trending traffic patterns
    - 'sma': For stable traffic patterns

    Justification for Exponential Smoothing as default:
    - Reduces noise in utilization measurements
    - Responds quickly to traffic changes (configurable alpha)
    - Computationally efficient for real-time routing
    - Well-suited for network traffic which has both periodic and bursty components
    """

    def __init__(self, G: nx.Graph, predictor_type: str = 'exponential',
                 burst_detector=None, **predictor_kwargs):
        """
        Initialize prediction engine.

        Args:
            G: Network topology graph
            predictor_type: Type of predictor ('adaptive', 'exponential', 'linear', 'sma')
            burst_detector: Optional BurstDetector instance for adaptive selection
            predictor_kwargs: Additional arguments for predictor initialization
        """
        self.G = G
        self.predictor_type = predictor_type
        self.predictor_kwargs = predictor_kwargs
        self.burst_detector = burst_detector

        # Create predictors for each link
        self.predictors: Dict[Tuple[str, str], BasePredictor] = {}
        self._create_predictors()

        # Track which predictor is active for each link (for adaptive mode)
        self.active_predictor: Dict[Tuple[str, str], str] = {}

    def _create_predictors(self):
        """Create predictor instances for all links."""
        if self.predictor_type == 'adaptive':
            # Create both predictors for adaptive mode
            self.exponential_predictors: Dict[Tuple[str, str], ExponentialSmoothingPredictor] = {}
            self.linear_predictors: Dict[Tuple[str, str], LinearRegressionPredictor] = {}
            self.active_predictor: Dict[Tuple[str, str], str] = {}

            # Filter kwargs for each predictor type
            exp_kwargs = {k: v for k, v in self.predictor_kwargs.items() if k != 'alpha'}
            lin_kwargs = {k: v for k, v in self.predictor_kwargs.items() if k in ['window_size']}

            for u, v in self.G.edges():
                exp_pred = ExponentialSmoothingPredictor(**self.predictor_kwargs)
                lin_pred = LinearRegressionPredictor(**lin_kwargs)

                self.exponential_predictors[(u, v)] = exp_pred
                self.exponential_predictors[(v, u)] = exp_pred

                self.linear_predictors[(u, v)] = lin_pred
                self.linear_predictors[(v, u)] = lin_pred

                # Default to exponential
                self.predictors[(u, v)] = exp_pred
                self.predictors[(v, u)] = exp_pred
                self.active_predictor[(u, v)] = 'exponential'
                self.active_predictor[(v, u)] = 'exponential'
        else:
            # Single predictor mode
            predictor_class = self._get_predictor_class()

            for u, v in self.G.edges():
                predictor = predictor_class(**self.predictor_kwargs)
                self.predictors[(u, v)] = predictor
                self.predictors[(v, u)] = predictor

    def _get_predictor_class(self) -> type:
        """Get the predictor class based on type."""
        predictor_map = {
            'sma': SMAPredictor,
            'exponential': ExponentialSmoothingPredictor,
            'linear': LinearRegressionPredictor,
        }
        if self.predictor_type not in predictor_map:
            raise ValueError(f"Unknown predictor type: {self.predictor_type}")
        return predictor_map[self.predictor_type]

    def add_sample(self, link: Tuple[str, str], utilization: float):
        """
        Add a utilization sample for a link.

        Args:
            link: Edge tuple (u, v)
            utilization: Link utilization (0.0 to 1.0)
        """
        if self.predictor_type == 'adaptive':
            # Add to both predictors in adaptive mode
            if link in self.exponential_predictors:
                self.exponential_predictors[link].add_sample(utilization)
            if link in self.linear_predictors:
                self.linear_predictors[link].add_sample(utilization)
        elif link in self.predictors:
            self.predictors[link].add_sample(utilization)

    def predict(self, link: Tuple[str, str], steps: int = 1) -> float:
        """
        Predict future utilization for a link.

        In adaptive mode, selects predictor based on burst state:
        - Burst detected → LinearRegression (extrapolates rapid increases)
        - No burst → ExponentialSmoothing (balances noise and responsiveness)

        Args:
            link: Edge tuple (u, v)
            steps: Number of steps ahead to predict

        Returns:
            Predicted utilization (0.0 to 1.0)
        """
        if self.predictor_type == 'adaptive':
            # Select predictor based on burst state
            if self.burst_detector and self.burst_detector.is_bursting(link):
                # Use linear regression during bursts
                if link in self.linear_predictors:
                    self.predictors[link] = self.linear_predictors[link]
                    self.active_predictor[link] = 'linear'
            else:
                # Use exponential smoothing for normal traffic
                if link in self.exponential_predictors:
                    self.predictors[link] = self.exponential_predictors[link]
                    self.active_predictor[link] = 'exponential'

        if link not in self.predictors:
            return 0.0
        return self.predictors[link].predict(steps)

    def get_all_predictions(self, steps: int = 1) -> Dict[Tuple[str, str], float]:
        """
        Get predictions for all links.

        Args:
            steps: Number of steps ahead to predict

        Returns:
            Dictionary mapping (u, v) edge tuples to predicted values
        """
        predictions = {}
        for link in self.predictors:
            predictions[link] = self.predict(link, steps)
        return predictions

    def get_trend(self, link: Tuple[str, str]) -> float:
        """
        Get the current trend for a link (if supported by predictor).

        Args:
            link: Edge tuple (u, v)

        Returns:
            Trend value (positive = increasing, negative = decreasing)
        """
        if link not in self.predictors:
            return 0.0
        predictor = self.predictors[link]
        if hasattr(predictor, 'get_trend'):
            return predictor.get_trend()
        return 0.0

    def reset(self, link: Optional[Tuple[str, str]] = None):
        """
        Reset prediction history.

        Args:
            link: Specific link to reset, or None to reset all
        """
        if self.predictor_type == 'adaptive':
            if link is None:
                for predictor in self.exponential_predictors.values():
                    predictor.reset()
                for predictor in self.linear_predictors.values():
                    predictor.reset()
            elif link in self.exponential_predictors:
                self.exponential_predictors[link].reset()
                self.linear_predictors[link].reset()
        else:
            if link is None:
                for predictor in self.predictors.values():
                    predictor.reset()
            elif link in self.predictors:
                self.predictors[link].reset()

    def get_predictor_info(self, link: Tuple[str, str]) -> Optional[Dict]:
        """
        Get information about a link's predictor.

        Args:
            link: Edge tuple (u, v)

        Returns:
            Dictionary with predictor information
        """
        if link not in self.predictors:
            return None

        predictor = self.predictors[link]
        info = {
            'type': self.active_predictor.get(link, self.predictor_type),
            'history': list(predictor.history),
            'window_size': predictor.window_size,
        }

        if hasattr(predictor, 'get_trend'):
            info['trend'] = predictor.get_trend()

        if hasattr(predictor, '_smoothed'):
            info['smoothed'] = predictor._smoothed

        if hasattr(predictor, '_slope'):
            info['slope'] = predictor._slope
            info['intercept'] = predictor._intercept

        # Add burst state if available
        if self.burst_detector:
            info['bursting'] = self.burst_detector.is_bursting(link)

        return info
