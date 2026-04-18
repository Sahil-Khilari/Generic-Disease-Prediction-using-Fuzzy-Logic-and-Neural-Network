import pytest

from src.fuzzy_system import FuzzyDiseasePredictor


CASES = [
    ("Healthy_Young", 28, 22, 115, 75, 100, "Low"),
    ("Borderline_Middle", 45, 26, 135, 88, 125, "Moderate"),
    ("Overweight_Senior", 68, 32, 145, 92, 165, "High"),
    ("Critical_Glucose", 35, 24, 120, 80, 300, "High"),
    ("Critical_BP", 52, 28, 190, 110, 100, "High"),
    ("Moderate_Multiple", 50, 28, 138, 88, 140, "Borderline"),
    ("Age_Only", 85, 22, 120, 80, 100, "Moderate"),
]


@pytest.mark.parametrize(
    "case_name,age,bmi,systolic,diastolic,glucose,expected_level",
    CASES,
)
def test_demo_cases(case_name, age, bmi, systolic, diastolic, glucose, expected_level) -> None:
    predictor = FuzzyDiseasePredictor()
    result = predictor.predict(age, bmi, systolic, diastolic, glucose)
    assert result["risk_level"] == expected_level, f"Failed for case: {case_name}"
