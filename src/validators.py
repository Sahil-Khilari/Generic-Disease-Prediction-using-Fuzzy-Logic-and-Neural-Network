from __future__ import annotations

import math
from typing import Dict


LIMITS = {
    "age": (0.0, 120.0),
    "bmi": (12.0, 50.0),
    "systolic": (70.0, 210.0),
    "diastolic": (40.0, 130.0),
    "glucose": (50.0, 350.0),
    "bp_index": (50.0, 180.0),
}


def _to_float(value: float | str, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a numeric value.") from exc

    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be a finite numeric value.")

    return parsed


def _validate_range(field_name: str, value: float) -> float:
    min_val, max_val = LIMITS[field_name]
    if value < min_val or value > max_val:
        raise ValueError(f"{field_name} must be in range [{min_val}, {max_val}].")
    return value


def compute_bp_index(systolic: float, diastolic: float) -> float:
    # Mean arterial pressure approximation used as a single BP indicator.
    return diastolic + (systolic - diastolic) / 3.0


def approximate_bp_from_index(bp_index: float) -> tuple[float, float]:
    # Builds a physiologically plausible pair preserving MAP relation.
    diastolic = bp_index - 10.0
    systolic = bp_index + 20.0
    return systolic, diastolic


def validate_core_inputs(age: float, bmi: float, bp_index: float, glucose: float) -> Dict[str, float]:
    age_value = _validate_range("age", _to_float(age, "age"))
    bmi_value = _validate_range("bmi", _to_float(bmi, "bmi"))
    bp_value = _validate_range("bp_index", _to_float(bp_index, "bp_index"))
    glucose_value = _validate_range("glucose", _to_float(glucose, "glucose"))

    systolic_value, diastolic_value = approximate_bp_from_index(bp_value)
    _validate_range("systolic", systolic_value)
    _validate_range("diastolic", diastolic_value)

    return {
        "age": age_value,
        "bmi": bmi_value,
        "systolic": systolic_value,
        "diastolic": diastolic_value,
        "bp_index": bp_value,
        "glucose": glucose_value,
    }


def validate_user_inputs(
    age: float | str,
    bmi: float | str,
    systolic: float | str,
    diastolic: float | str,
    glucose: float | str,
) -> Dict[str, float]:
    age_value = _validate_range("age", _to_float(age, "age"))
    bmi_value = _validate_range("bmi", _to_float(bmi, "bmi"))
    systolic_value = _validate_range("systolic", _to_float(systolic, "systolic"))
    diastolic_value = _validate_range("diastolic", _to_float(diastolic, "diastolic"))
    glucose_value = _validate_range("glucose", _to_float(glucose, "glucose"))

    if diastolic_value >= systolic_value:
        raise ValueError("diastolic must be less than systolic.")

    pulse_pressure = systolic_value - diastolic_value
    if pulse_pressure < 10.0:
        raise ValueError("pulse pressure (systolic - diastolic) must be at least 10.")

    if pulse_pressure > 120.0:
        raise ValueError("pulse pressure is implausibly large for this demo model.")

    bp_index_value = compute_bp_index(systolic_value, diastolic_value)
    _validate_range("bp_index", bp_index_value)

    return {
        "age": age_value,
        "bmi": bmi_value,
        "systolic": systolic_value,
        "diastolic": diastolic_value,
        "bp_index": bp_index_value,
        "glucose": glucose_value,
    }
