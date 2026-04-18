"""
Example usage of ANFIS and feature weighting neural layers.

This script demonstrates how to train the fuzzy system with labeled patient data
to optimize membership function parameters and rule weights.
"""

from __future__ import annotations

from typing import List, Dict

from src.fuzzy_system import FuzzyDiseasePredictor
from src.anfis import ANFISLearner
from src.feature_weighting import FeatureWeightingLayer


def example_anfis_training() -> None:
    """
    Example: Train ANFIS to optimize membership function parameters.

    In production, training_data would come from labeled patient datasets.
    """
    print("=" * 70)
    print("ANFIS Training Example")
    print("=" * 70)

    # Example training data (in production, this would be labeled patient data)
    training_data: List[Dict[str, float]] = [
        {"age": 28, "bmi": 22, "systolic": 115, "diastolic": 75, "glucose": 100},
        {"age": 45, "bmi": 26, "systolic": 135, "diastolic": 88, "glucose": 125},
        {"age": 68, "bmi": 32, "systolic": 145, "diastolic": 92, "glucose": 165},
        {"age": 35, "bmi": 24, "systolic": 120, "diastolic": 80, "glucose": 300},
        {"age": 52, "bmi": 28, "systolic": 190, "diastolic": 110, "glucose": 100},
    ]

    # Corresponding risk labels (0-100 scale, would come from clinical assessment)
    training_labels = [15.0, 45.0, 75.0, 80.0, 85.0]

    print("\nInitializing ANFIS learner...")
    anfis = ANFISLearner(learning_rate=0.01, max_iterations=500)

    print("Training on patient data...")
    print(f"Training samples: {len(training_data)}")
    print(f"Initial loss: {anfis.best_loss:.4f}")

    optimized_params, final_loss = anfis.train(training_data, training_labels)

    print(f"Final loss after training: {final_loss:.4f}")
    print(f"Loss improvement: {anfis.best_loss - final_loss:.4f}")

    print("\n[OK] ANFIS training complete.")
    print("  In production, apply_trained_parameters() would update the system.")


def example_feature_weighting() -> None:
    """
    Example: Train feature weighting layer to learn interaction effects.

    This allows the system to learn that glucose is more risky for older patients,
    for example.
    """
    print("\n" + "=" * 70)
    print("Feature Weighting Neural Layer Example")
    print("=" * 70)

    # Example training data
    training_data: List[Dict[str, float]] = [
        {"age": 25, "bmi": 22, "systolic": 115, "diastolic": 75, "glucose": 100},
        {"age": 30, "bmi": 23, "systolic": 118, "diastolic": 78, "glucose": 105},
        {"age": 70, "bmi": 28, "systolic": 145, "diastolic": 92, "glucose": 250},
        {"age": 72, "bmi": 30, "systolic": 150, "diastolic": 95, "glucose": 280},
        {"age": 50, "bmi": 25, "systolic": 130, "diastolic": 85, "glucose": 140},
    ]

    training_labels = [20.0, 22.0, 75.0, 82.0, 50.0]

    print("\nInitializing feature weighting layer...")
    feature_layer = FeatureWeightingLayer(input_dim=5, hidden_dim=10)

    print("Training feature importance weights...")
    final_loss = feature_layer.train(
        training_data, training_labels, num_epochs=100, learning_rate=0.01
    )

    print(f"Final MSE: {final_loss:.4f}")

    # Display learned interaction weights
    weights = feature_layer.get_interaction_weights()
    print("\nLearned feature importance weights:")
    for var_name, weight in weights.items():
        print(f"  {var_name}: {weight:.4f}")

    print("\n[OK] Feature weighting training complete.")
    print("  Weights can now be used in predictor:")
    predictor = FuzzyDiseasePredictor(feature_weighting_layer=feature_layer)
    print(f"  Predictor initialized with neural pre-layer: {predictor.feature_weighting_layer is not None}")


def example_hybrid_system() -> None:
    """
    Example: Integrated system with both Mamdani fuzzy logic and neural learning.

    This demonstrates a complete hybrid system that combines:
    - Explainable fuzzy rules (from Mamdani inference)
    - Learned feature importance (from neural pre-layer)
    """
    print("\n" + "=" * 70)
    print("Hybrid Fuzzy-Neural System Example")
    print("=" * 70)

    # Create predictor with neural feature weighting
    feature_layer = FeatureWeightingLayer(input_dim=5, hidden_dim=10)
    predictor = FuzzyDiseasePredictor(feature_weighting_layer=feature_layer)

    # Test prediction
    test_input = {
        "age": 55,
        "bmi": 28,
        "systolic": 140,
        "diastolic": 90,
        "glucose": 155,
    }

    print("\nTest Case:")
    print(f"  Age: {test_input['age']}")
    print(f"  BMI: {test_input['bmi']}")
    print(f"  Systolic BP: {test_input['systolic']}")
    print(f"  Diastolic BP: {test_input['diastolic']}")
    print(f"  Glucose: {test_input['glucose']}")

    result = predictor.predict(
        test_input["age"],
        test_input["bmi"],
        test_input["systolic"],
        test_input["diastolic"],
        test_input["glucose"],
    )

    print(f"\nPrediction:")
    print(f"  Risk Score: {result['risk_score']}")
    print(f"  Risk Level: {result['risk_level']}")
    print(f"  Confidence: {result['confidence']}")

    print("\n[OK] Hybrid system prediction complete.")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Neural Network Integration Examples for Fuzzy Disease Prediction")
    print("=" * 70 + "\n")

    print("These examples demonstrate the neural extensions recommended in logic.md:")
    print("  A. ANFIS — Learn optimal MF parameters from data")
    print("  B. Feature Weighting — Learn interaction effects (age × glucose, etc.)")
    print("  C. Hybrid System — Combine fuzzy explainability with neural learning\n")

    example_anfis_training()
    example_feature_weighting()
    example_hybrid_system()

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print("""
The fuzzy system is now enhanced with neural learning capabilities as specified
in logic.md sections 5.A-D:

[OK] Mamdani fuzzy inference (60-90 rules, proper MF strategy)
[OK] ANFIS module for learning MF parameters and weights
[OK] Feature weighting layer for learning interaction effects
[OK] Hybrid architecture combining explainability with accuracy

For production use:
1. Collect labeled patient data (diagnosis outcomes)
2. Use ANFISLearner to optimize MF parameters
3. Use FeatureWeightingLayer for age-glucose and other interactions
4. Validate on held-out test set
5. Deploy hybrid-system predictions with full explainability
    """)
