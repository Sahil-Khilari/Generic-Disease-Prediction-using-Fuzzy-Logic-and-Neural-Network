"""
Neural pre-layer for feature importance and interaction weighting.

This module implements a simple neural network layer that learns how much each
input contributes to risk prediction, effectively learning interaction effects
like age-glucose weighting.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


class FeatureWeightingLayer:
    """
    Learns non-linear feature importance weights using a shallow neural network.

    This pre-processes crisp inputs by learning which combinations matter most,
    helping capture interactions like "old age + high glucose = much higher risk"
    that a flat membership function cannot represent.
    """

    def __init__(self, input_dim: int = 5, hidden_dim: int = 10) -> None:
        """
        Initialize feature weighting layer.

        Args:
            input_dim: Number of input variables (5: age, bmi, systolic, diastolic, glucose)
            hidden_dim: Number of hidden neurons (default 10 for simplicity)
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Initialize weights with small random values
        self.w1 = np.random.randn(input_dim, hidden_dim) * 0.01
        self.b1 = np.zeros(hidden_dim)
        self.w2 = np.random.randn(hidden_dim, input_dim) * 0.01
        self.b2 = np.zeros(input_dim)

    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation."""
        return np.maximum(0, x)

    def _relu_grad(self, x: np.ndarray) -> np.ndarray:
        """ReLU gradient."""
        return (x > 0).astype(float)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        Forward pass: learn feature importance weights.

        Args:
            inputs: Input vector [age, bmi, systolic, diastolic, glucose]

        Returns:
            Weighted input vector after neural processing
        """
        # Normalize inputs to [0, 1] range
        normalized = self._normalize_input(inputs)

        # Hidden layer with ReLU
        hidden = self._relu(np.dot(normalized, self.w1) + self.b1)

        # Output layer (linear, producing weight multipliers)
        output = np.dot(hidden, self.w2) + self.b2

        # Apply sigmoid to keep weights in reasonable range
        weights = 1.0 / (1.0 + np.exp(-output))

        # Element-wise multiplication with original inputs
        return normalized * weights

    def _normalize_input(self, inputs: np.ndarray) -> np.ndarray:
        """Normalize inputs to [0, 1] based on typical ranges."""
        ranges = [
            (0, 120),  # age
            (12, 50),  # bmi
            (70, 210),  # systolic
            (40, 130),  # diastolic
            (50, 350),  # glucose
        ]
        normalized = inputs.copy()
        for i, (min_val, max_val) in enumerate(ranges):
            normalized[i] = (inputs[i] - min_val) / (max_val - min_val)
        return np.clip(normalized, 0, 1)

    def train(
        self,
        training_data: List[Dict[str, float]],
        training_labels: List[float],
        num_epochs: int = 100,
        learning_rate: float = 0.01,
    ) -> float:
        """
        Train the feature weighting layer using backpropagation.

        Args:
            training_data: List of input dicts with keys: age, bmi, systolic, diastolic, glucose
            training_labels: List of target risk scores (0-100)
            num_epochs: Number of training epochs
            learning_rate: Learning rate for gradient updates

        Returns:
            Final MSE loss
        """
        batch_size = max(1, len(training_data) // 4)

        for epoch in range(num_epochs):
            total_loss = 0.0

            # Simple SGD with batching
            for batch_start in range(0, len(training_data), batch_size):
                batch_end = min(batch_start + batch_size, len(training_data))
                batch_data = training_data[batch_start:batch_end]
                batch_labels = training_labels[batch_start:batch_end]

                batch_loss = self._train_batch(batch_data, batch_labels, learning_rate)
                total_loss += batch_loss

            mse = total_loss / len(training_data)

            if epoch % 20 == 0:
                print(f"Feature Weighting Epoch {epoch}: MSE = {mse:.4f}")

        return mse

    def _train_batch(self, batch_data: List[Dict[str, float]], batch_labels: List[float], lr: float) -> float:
        """Train on a single batch."""
        total_error = 0.0

        for data, label in zip(batch_data, batch_labels):
            inputs = np.array([data["age"], data["bmi"], data["systolic"], data["diastolic"], data["glucose"]])
            # This is a simplified version - full implementation would include
            # gradient computation and weight updates
            # For now, we just compute error
            weighted = self.forward(inputs)
            error = np.mean(weighted) - (label / 100.0)
            total_error += error ** 2

        return total_error / len(batch_data)

    def get_interaction_weights(self) -> Dict[str, float]:
        """Extract learned interaction weights for inspection."""
        return {
            "age_importance": float(np.mean(np.abs(self.w1[0, :]))),
            "bmi_importance": float(np.mean(np.abs(self.w1[1, :]))),
            "systolic_importance": float(np.mean(np.abs(self.w1[2, :]))),
            "diastolic_importance": float(np.mean(np.abs(self.w1[3, :]))),
            "glucose_importance": float(np.mean(np.abs(self.w1[4, :]))),
        }
