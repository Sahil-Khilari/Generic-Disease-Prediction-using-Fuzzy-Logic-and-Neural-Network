from __future__ import annotations

from typing import Dict, List, Optional

import skfuzzy as fuzz

from .membership_functions import (
    build_all_memberships,
    classify_risk_score,
    fuzzify_inputs,
)
from .rule_base import RULES, aggregate_output, evaluate_rules
from .validators import validate_core_inputs, validate_user_inputs


DISCLAIMER_TEXT = "EDUCATIONAL DEMO ONLY - Not for medical diagnosis."


class FuzzyDiseasePredictor:
    def __init__(self, feature_weighting_layer: Optional[object] = None) -> None:
        """
        Initialize FuzzyDiseasePredictor.

        Args:
            feature_weighting_layer: Optional neural pre-layer for learning feature importance.
                                     If provided, will be applied before fuzzification.
        """
        self.universes, self.memberships = build_all_memberships()
        self.feature_weighting_layer = feature_weighting_layer

    def _infer(self, fuzzy_input: Dict[str, float]) -> Dict[str, object]:
        fuzzified = fuzzify_inputs(fuzzy_input, self.universes, self.memberships)
        rule_results = evaluate_rules(fuzzified, RULES)

        risk_universe = self.universes["risk"]
        risk_mfs = self.memberships["risk"]
        aggregated = aggregate_output(rule_results, risk_universe, risk_mfs)

        if float(aggregated.max()) <= 0.0:
            risk_score = 0.0
        else:
            risk_score = float(fuzz.defuzz(risk_universe, aggregated, "centroid"))

        risk_level, level_memberships = classify_risk_score(risk_score, risk_universe, risk_mfs)

        fired_rules = [
            rule
            for rule in sorted(rule_results, key=lambda item: float(item["strength"]), reverse=True)
            if float(rule["strength"]) > 0.0
        ]
        top_rules = fired_rules[:3]

        return {
            "disclaimer": DISCLAIMER_TEXT,
            "risk_score": round(risk_score, 2),
            "risk_level": risk_level,
            "confidence": round(max(level_memberships.values()), 3),
            "input_fuzzification": fuzzified,
            "active_rules": fired_rules,
            "top_rules": top_rules,
            "rule_count_fired": len(fired_rules),
            "risk_membership_degrees": {k: round(v, 3) for k, v in level_memberships.items()},
        }

    def predict(self, age: float, bmi: float, systolic: float, diastolic: float, glucose: float) -> Dict[str, object]:
        validated = validate_user_inputs(age, bmi, systolic, diastolic, glucose)
        fuzzy_input = {
            "age": validated["age"],
            "bmi": validated["bmi"],
            "systolic": validated["systolic"],
            "diastolic": validated["diastolic"],
            "glucose": validated["glucose"],
        }
        result = self._infer(fuzzy_input)
        result["inputs"] = validated
        return result

    def predict_from_bp_index(self, age: float, bmi: float, bp_index: float, glucose: float) -> Dict[str, object]:
        validated = validate_core_inputs(age, bmi, bp_index, glucose)
        fuzzy_input = {
            "age": validated["age"],
            "bmi": validated["bmi"],
            "systolic": validated["systolic"],
            "diastolic": validated["diastolic"],
            "glucose": validated["glucose"],
        }
        result = self._infer(fuzzy_input)
        result["inputs"] = validated
        return result
