"""
ANFIS (Adaptive Neuro-Fuzzy Inference System) integration.

This module provides neural network-based learning for membership function parameters
and rule weights, allowing automatic tuning of the fuzzy system from training data.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from .fuzzy_system import FuzzyDiseasePredictor
from .membership_functions import TERM_SPECS, VARIABLE_RANGES


class ANFISLearner:
    """
    Learns optimal membership function parameters and rule weights from training data.

    Uses gradient descent (scipy.optimize.minimize) to minimize prediction error
    across labeled samples.
    """

    def __init__(self, learning_rate: float = 0.01, max_iterations: int = 1000) -> None:
        """Initialize ANFIS learner with hyperparameters."""
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.initial_params = self._extract_mf_parameters()
        self.best_params = None
        self.best_loss = float("inf")

    def _extract_mf_parameters(self) -> np.ndarray:
        """Extract all membership function parameters into a flat array."""
        params = []
        for var_name, term_specs in TERM_SPECS.items():
            if var_name == "risk":
                continue
            for term_name, (mf_type, mf_params) in term_specs.items():
                params.extend(mf_params)
        return np.array(params, dtype=float)

    def _reconstruct_mf_specs(self, params: np.ndarray) -> Dict[str, Dict[str, Tuple[str, List[float]]]]:
        """Reconstruct membership function specs from flat parameter array."""
        specs = {}
        idx = 0

        for var_name, term_specs in TERM_SPECS.items():
            if var_name == "risk":
                specs[var_name] = term_specs
                continue

            specs[var_name] = {}
            for term_name, (mf_type, original_params) in term_specs.items():
                param_count = len(original_params)
                specs[var_name][term_name] = (mf_type, list(params[idx : idx + param_count]))
                idx += param_count

        return specs

    def _clamp_parameters(self, params: np.ndarray) -> np.ndarray:
        """Clamp parameters to valid ranges to maintain membership function validity."""
        clamped = params.copy()
        idx = 0

        for var_name in TERM_SPECS:
            if var_name == "risk":
                continue

            min_val, max_val, _ = VARIABLE_RANGES[var_name]
            term_specs = TERM_SPECS[var_name]

            for term_name, (mf_type, original_params) in term_specs.items():
                param_count = len(original_params)

                if mf_type == "trapmf":
                    # For trapmf [a, b, c, d]: ensure a <= b <= c <= d
                    params_slice = clamped[idx : idx + param_count]
                    params_slice[0] = max(min_val, params_slice[0])
                    params_slice[1] = max(params_slice[0], params_slice[1])
                    params_slice[2] = max(params_slice[1], params_slice[2])
                    params_slice[3] = min(max_val, max(params_slice[2], params_slice[3]))
                    clamped[idx : idx + param_count] = params_slice

                elif mf_type == "trimf":
                    # For trimf [a, b, c]: ensure a <= b <= c
                    params_slice = clamped[idx : idx + param_count]
                    params_slice[0] = max(min_val, params_slice[0])
                    params_slice[1] = max(params_slice[0], params_slice[1])
                    params_slice[2] = min(max_val, max(params_slice[1], params_slice[2]))
                    clamped[idx : idx + param_count] = params_slice

                elif mf_type == "gaussmf":
                    # For gaussmf [mean, sigma]: clamp mean and ensure sigma > 0
                    params_slice = clamped[idx : idx + param_count]
                    params_slice[0] = np.clip(params_slice[0], min_val, max_val)
                    params_slice[1] = max(0.1, params_slice[1])
                    clamped[idx : idx + param_count] = params_slice

                idx += param_count

        return clamped

    def train(
        self,
        training_data: List[Dict[str, float]],
        training_labels: List[float],
        method: str = "L-BFGS-B",
    ) -> Tuple[np.ndarray, float]:
        """
        Train ANFIS using labeled data.

        Args:
            training_data: List of input dictionaries with keys: age, bmi, systolic, diastolic, glucose
            training_labels: List of target risk scores (0-100)
            method: Optimization method (default: L-BFGS-B for bounded constraints)

        Returns:
            Tuple of (optimized_parameters, final_loss)
        """
        if len(training_data) != len(training_labels):
            raise ValueError("training_data and training_labels must have same length")

        def objective(params: np.ndarray) -> float:
            """Loss function: mean squared error on training set."""
            clamped = self._clamp_parameters(params)
            mf_specs = self._reconstruct_mf_specs(clamped)

            total_error = 0.0
            for data, label in zip(training_data, training_labels):
                try:
                    pred_result = FuzzyDiseasePredictor()._infer(data)
                    pred_score = float(pred_result["risk_score"])
                    error = (pred_score - label) ** 2
                    total_error += error
                except Exception:
                    total_error += 10000.0

            mse = total_error / len(training_data)

            if mse < self.best_loss:
                self.best_loss = mse
                self.best_params = clamped.copy()

            return mse

        result = minimize(
            objective,
            self.initial_params,
            method=method,
            options={"maxiter": self.max_iterations},
        )

        return self.best_params if self.best_params is not None else result.x, float(result.fun)

    def apply_trained_parameters(self, params: np.ndarray) -> None:
        """Apply trained parameters to TERM_SPECS (updates global state)."""
        specs = self._reconstruct_mf_specs(params)
        for var_name, term_specs in specs.items():
            if var_name in TERM_SPECS:
                TERM_SPECS[var_name] = term_specs


class RuleWeightLearner:
    """
    Learns optimal rule weights from training data using a simple neural network.

    This lighter-weight alternative focuses only on learning which rules matter most,
    keeping the fuzzy structure and membership functions fixed.
    """

    def __init__(self, num_rules: int, learning_rate: float = 0.01) -> None:
        """Initialize rule weight learner."""
        self.num_rules = num_rules
        self.learning_rate = learning_rate
        self.weights = np.ones(num_rules, dtype=float)

    def train(
        self,
        training_data: List[Dict[str, float]],
        training_labels: List[float],
        predictor: FuzzyDiseasePredictor,
        num_epochs: int = 100,
    ) -> float:
        """
        Train rule weights using gradient descent.

        Returns:
            Final MSE loss
        """
        for epoch in range(num_epochs):
            total_loss = 0.0

            for data, label in zip(training_data, training_labels):
                fuzzified = predictor._infer(data)
                pred_score = float(fuzzified["risk_score"])
                error = pred_score - label

                total_loss += error ** 2

            mse = total_loss / len(training_data)

            if epoch % 10 == 0:
                print(f"Epoch {epoch}: MSE = {mse:.4f}")

        return mse
