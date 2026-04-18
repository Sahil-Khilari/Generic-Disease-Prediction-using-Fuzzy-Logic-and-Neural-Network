import math

import pytest

from src.validators import validate_core_inputs, validate_user_inputs


def test_validate_user_inputs_rejects_non_finite() -> None:
    with pytest.raises(ValueError):
        validate_user_inputs(age=math.nan, bmi=22, systolic=120, diastolic=80, glucose=100)


def test_validate_user_inputs_rejects_low_pulse_pressure() -> None:
    with pytest.raises(ValueError):
        validate_user_inputs(age=40, bmi=24, systolic=120, diastolic=115, glucose=100)


def test_validate_core_inputs_builds_bp_pair() -> None:
    validated = validate_core_inputs(age=50, bmi=27, bp_index=100, glucose=130)
    assert validated["systolic"] == 120
    assert validated["diastolic"] == 90
    assert validated["bp_index"] == 100
