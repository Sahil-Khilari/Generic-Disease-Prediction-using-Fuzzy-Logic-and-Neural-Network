from __future__ import annotations

import argparse
from typing import Dict, List

from src.fuzzy_system import FuzzyDiseasePredictor


SAMPLE_CASES: List[Dict[str, float | str]] = [
    {"name": "Healthy_Young", "age": 28, "bmi": 22, "systolic": 115, "diastolic": 75, "glucose": 100, "expected": "Low"},
    {"name": "Borderline_Middle", "age": 45, "bmi": 26, "systolic": 135, "diastolic": 88, "glucose": 125, "expected": "Moderate"},
    {"name": "Overweight_Senior", "age": 68, "bmi": 32, "systolic": 145, "diastolic": 92, "glucose": 165, "expected": "High"},
    {"name": "Critical_Glucose", "age": 35, "bmi": 24, "systolic": 120, "diastolic": 80, "glucose": 300, "expected": "High"},
    {"name": "Critical_BP", "age": 52, "bmi": 28, "systolic": 190, "diastolic": 110, "glucose": 100, "expected": "High"},
    {"name": "Moderate_Multiple", "age": 50, "bmi": 28, "systolic": 138, "diastolic": 88, "glucose": 140, "expected": "Moderate"},
]


def _print_result(result: Dict[str, object]) -> None:
    print("\n" + str(result["disclaimer"]))
    inputs = result["inputs"]
    print(
        "Inputs -> "
        f"Age: {inputs['age']}, BMI: {inputs['bmi']}, "
        f"Systolic: {inputs.get('systolic', 'NA')}, Diastolic: {inputs.get('diastolic', 'NA')}, "
        f"BP Index: {round(float(inputs['bp_index']), 2)}, Glucose: {inputs['glucose']}"
    )
    print(f"Risk Score: {result['risk_score']}")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Confidence: {result['confidence']}")

    top_rules = result["top_rules"]
    if top_rules:
        print("Top Fired Rules:")
        for rule in top_rules:
            print(
                f"  Rule {rule['rule_id']} | strength={round(float(rule['strength']), 3)} | {rule['description']}"
            )


def run_interactive(predictor: FuzzyDiseasePredictor) -> None:
    print("Fuzzy Disease Risk Prediction - Interactive Mode")
    print("Type q anytime to exit.\n")

    while True:
        try:
            age = input("Enter Age (0-120): ").strip()
            if age.lower() == "q":
                break

            bmi = input("Enter BMI (10-50): ").strip()
            if bmi.lower() == "q":
                break

            systolic = input("Enter Systolic BP (70-200): ").strip()
            if systolic.lower() == "q":
                break

            diastolic = input("Enter Diastolic BP (40-130): ").strip()
            if diastolic.lower() == "q":
                break

            glucose = input("Enter Glucose (50-350): ").strip()
            if glucose.lower() == "q":
                break

            result = predictor.predict(age, bmi, systolic, diastolic, glucose)
            _print_result(result)

        except ValueError as exc:
            print(f"Input error: {exc}")

        print("\n" + "-" * 60 + "\n")


def run_batch(predictor: FuzzyDiseasePredictor) -> None:
    print("Fuzzy Disease Risk Prediction - Batch Sample Cases")
    print("\n" + predictor.predict(30, 22, 110, 70, 95)["disclaimer"])

    for idx, case in enumerate(SAMPLE_CASES, start=1):
        print("\n" + f"Case {idx}: {case['name']} (Expected: {case['expected']})")
        result = predictor.predict(
            age=float(case["age"]),
            bmi=float(case["bmi"]),
            systolic=float(case["systolic"]),
            diastolic=float(case["diastolic"]),
            glucose=float(case["glucose"]),
        )
        _print_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Disease Risk Prediction using Fuzzy Logic")
    parser.add_argument(
        "--mode",
        choices=["interactive", "batch"],
        default="interactive",
        help="Run mode: interactive or batch",
    )
    args = parser.parse_args()

    predictor = FuzzyDiseasePredictor()
    if args.mode == "batch":
        run_batch(predictor)
    else:
        run_interactive(predictor)


if __name__ == "__main__":
    main()
