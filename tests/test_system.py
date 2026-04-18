from src.fuzzy_system import FuzzyDiseasePredictor


def test_low_profile_predicts_low() -> None:
    predictor = FuzzyDiseasePredictor()
    result = predictor.predict(age=26, bmi=22, systolic=112, diastolic=72, glucose=95)
    assert result["risk_level"] == "Low"


def test_high_profile_predicts_high() -> None:
    predictor = FuzzyDiseasePredictor()
    result = predictor.predict(age=70, bmi=35, systolic=190, diastolic=110, glucose=300)
    assert result["risk_level"] == "High"


def test_prediction_is_deterministic_for_same_input() -> None:
    predictor = FuzzyDiseasePredictor()
    result_1 = predictor.predict(age=50, bmi=28, systolic=140, diastolic=90, glucose=145)
    result_2 = predictor.predict(age=50, bmi=28, systolic=140, diastolic=90, glucose=145)
    assert result_1["risk_score"] == result_2["risk_score"]
    assert result_1["risk_level"] == result_2["risk_level"]
