from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import skfuzzy as fuzz


VARIABLE_RANGES = {
    "age": (0.0, 120.0, 1.0),
    "bmi": (12.0, 50.0, 0.1),
    "systolic": (70.0, 210.0, 1.0),
    "diastolic": (40.0, 130.0, 1.0),
    "glucose": (50.0, 350.0, 1.0),
    "risk": (0.0, 100.0, 0.1),
}


TERM_SPECS = {
    "age": {
        "young": ("trapmf", [0, 0, 28, 38]),
        "middle": ("trapmf", [32, 40, 55, 65]),
        "old": ("trapmf", [60, 70, 120, 120]),
    },
    "bmi": {
        "low": ("trapmf", [12, 12, 18, 20]),
        "medium": ("trapmf", [18.5, 21, 24.9, 27]),
        "partly_high": ("trimf", [25, 28, 31.5]),
        "high": ("trapmf", [30, 33, 50, 50]),
    },
    "systolic": {
        "normal": ("trapmf", [70, 70, 118, 125]),
        "pre_high": ("trapmf", [120, 128, 138, 145]),
        "high": ("trapmf", [140, 150, 210, 210]),
    },
    "diastolic": {
        "normal": ("trapmf", [40, 40, 78, 84]),
        "pre_high": ("trapmf", [80, 86, 90, 96]),
        "high": ("trapmf", [92, 98, 130, 130]),
    },
    "glucose": {
        "low": ("gaussmf", [85, 14]),
        "normal": ("gaussmf", [112, 18]),
        "high": ("gaussmf", [280, 40]),
    },
    "risk": {
        "low": ("trapmf", [0, 0, 22, 32]),
        "moderate": ("trimf", [28, 42, 56]),
        "borderline": ("trimf", [50, 64, 78]),
        "high": ("trapmf", [72, 84, 100, 100]),
    },
}


RISK_LABELS = {
    "low": "Low",
    "moderate": "Moderate",
    "borderline": "Borderline",
    "high": "High",
}


def generate_universe(variable_name: str) -> np.ndarray:
    start, stop, step = VARIABLE_RANGES[variable_name]
    return np.arange(start, stop + step, step)


def _build_mf(universe: np.ndarray, mf_type: str, params: list[float]) -> np.ndarray:
    if mf_type == "trimf":
        return fuzz.trimf(universe, params)
    if mf_type == "trapmf":
        return fuzz.trapmf(universe, params)
    if mf_type == "gaussmf":
        mean, sigma = params
        return fuzz.gaussmf(universe, mean, sigma)
    raise ValueError(f"Unsupported membership type: {mf_type}")


def build_all_memberships() -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]]]:
    universes: Dict[str, np.ndarray] = {}
    memberships: Dict[str, Dict[str, np.ndarray]] = {}

    for variable_name, term_spec in TERM_SPECS.items():
        universe = generate_universe(variable_name)
        universes[variable_name] = universe
        memberships[variable_name] = {}

        for term_name, (mf_type, params) in term_spec.items():
            memberships[variable_name][term_name] = _build_mf(universe, mf_type, params)

    return universes, memberships


def interp_degree(universe: np.ndarray, mf: np.ndarray, value: float) -> float:
    degree = float(fuzz.interp_membership(universe, mf, value))
    return max(0.0, min(1.0, degree))


def fuzzify_inputs(
    inputs: Dict[str, float],
    universes: Dict[str, np.ndarray],
    memberships: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[str, float]]:
    fuzzified: Dict[str, Dict[str, float]] = {}

    for variable_name, value in inputs.items():
        fuzzified[variable_name] = {}
        for term_name, mf in memberships[variable_name].items():
            fuzzified[variable_name][term_name] = interp_degree(
                universes[variable_name], mf, value
            )

    return fuzzified


def classify_risk_score(
    risk_score: float,
    risk_universe: np.ndarray,
    risk_memberships: Dict[str, np.ndarray],
) -> Tuple[str, Dict[str, float]]:
    term_degrees: Dict[str, float] = {}
    for term_name, mf in risk_memberships.items():
        term_degrees[term_name] = interp_degree(risk_universe, mf, risk_score)

    best_term = max(term_degrees, key=term_degrees.get)
    return RISK_LABELS[best_term], term_degrees
