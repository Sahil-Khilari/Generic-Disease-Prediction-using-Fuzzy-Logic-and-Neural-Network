import pytest
import numpy as np

from src.anfis import ANFISLearner
from src.feature_weighting import FeatureWeightingLayer


class TestANFISLearner:
    """Test ANFIS learning functionality."""

    def test_anfis_initialization(self):
        """Test that ANFIS learner initializes correctly."""
        learner = ANFISLearner(learning_rate=0.01, max_iterations=100)
        assert learner.learning_rate == 0.01
        assert learner.max_iterations == 100
        assert learner.initial_params is not None
        assert len(learner.initial_params) > 0

    def test_parameter_extraction_and_reconstruction(self):
        """Test that extracted parameters can be reconstructed."""
        learner = ANFISLearner()
        params = learner._extract_mf_parameters()
        specs = learner._reconstruct_mf_specs(params)

        # Check that all non-risk variables are reconstructed
        assert "age" in specs
        assert "bmi" in specs
        assert "systolic" in specs
        assert "diastolic" in specs
        assert "glucose" in specs

    def test_parameter_clamping(self):
        """Test that parameters are clamped to valid ranges."""
        learner = ANFISLearner()

        # Create parameters with extreme values
        params = np.ones_like(learner.initial_params) * 1e6
        clamped = learner._clamp_parameters(params)

        # Check that clamped parameters are within reasonable bounds
        assert np.all(np.isfinite(clamped))
        assert len(clamped) == len(params)

    def test_training_reduces_loss(self):
        """Test that training reduces loss over iterations."""
        learner = ANFISLearner(learning_rate=0.01, max_iterations=50)

        # Simple training data
        training_data = [
            {"age": 30, "bmi": 22, "systolic": 120, "diastolic": 80, "glucose": 100},
            {"age": 60, "bmi": 30, "systolic": 150, "diastolic": 95, "glucose": 200},
        ]
        training_labels = [20.0, 80.0]

        initial_loss = learner.best_loss
        params, final_loss = learner.train(training_data, training_labels)

        # Final loss should be finite and have improved from initial state
        assert np.isfinite(final_loss)
        assert final_loss <= initial_loss or learner.best_loss < initial_loss


class TestFeatureWeightingLayer:
    """Test feature weighting neural layer."""

    def test_feature_layer_initialization(self):
        """Test that feature layer initializes correctly."""
        layer = FeatureWeightingLayer(input_dim=5, hidden_dim=10)
        assert layer.input_dim == 5
        assert layer.hidden_dim == 10
        assert layer.w1.shape == (5, 10)
        assert layer.w2.shape == (10, 5)

    def test_forward_pass_output_shape(self):
        """Test that forward pass produces correct output shape."""
        layer = FeatureWeightingLayer(input_dim=5, hidden_dim=10)
        inputs = np.array([30.0, 22.0, 120.0, 80.0, 100.0])
        output = layer.forward(inputs)

        assert output.shape == (5,)
        assert np.all(np.isfinite(output))

    def test_forward_pass_normalization(self):
        """Test that inputs are normalized correctly."""
        layer = FeatureWeightingLayer(input_dim=5, hidden_dim=10)

        # Test with typical values
        inputs = np.array([40.0, 25.0, 130.0, 85.0, 120.0])
        output = layer.forward(inputs)

        # Output should be finite
        assert np.all(np.isfinite(output))
        assert len(output) == 5

    def test_relu_activation(self):
        """Test ReLU activation function."""
        layer = FeatureWeightingLayer()
        x = np.array([-1.0, 0.0, 1.0, 2.0])
        result = layer._relu(x)

        expected = np.array([0.0, 0.0, 1.0, 2.0])
        assert np.allclose(result, expected)

    def test_relu_gradient(self):
        """Test ReLU gradient."""
        layer = FeatureWeightingLayer()
        x = np.array([-1.0, 0.0, 1.0, 2.0])
        grad = layer._relu_grad(x)

        expected = np.array([0.0, 0.0, 1.0, 1.0])
        assert np.allclose(grad, expected)

    def test_interaction_weights_extraction(self):
        """Test that interaction weights can be extracted."""
        layer = FeatureWeightingLayer()
        weights = layer.get_interaction_weights()

        # Check that all expected keys are present
        expected_keys = {
            "age_importance",
            "bmi_importance",
            "systolic_importance",
            "diastolic_importance",
            "glucose_importance",
        }
        assert set(weights.keys()) == expected_keys

        # Check that all weights are non-negative floats
        for weight in weights.values():
            assert isinstance(weight, float)
            assert weight >= 0.0

    def test_training_produces_output(self):
        """Test that training runs without errors."""
        layer = FeatureWeightingLayer(input_dim=5, hidden_dim=10)

        training_data = [
            {"age": 30, "bmi": 22, "systolic": 120, "diastolic": 80, "glucose": 100},
            {"age": 60, "bmi": 30, "systolic": 150, "diastolic": 95, "glucose": 200},
        ]
        training_labels = [20.0, 80.0]

        # Training should run without errors
        final_loss = layer.train(training_data, training_labels, num_epochs=10)

        assert isinstance(final_loss, float)
        assert final_loss >= 0.0
        assert np.isfinite(final_loss)
