from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal

import numpy as np


Condition = str | tuple[str, ...]
Connective = Literal["and", "or_prob"]


VALID_TERMS: Dict[str, set[str]] = {
    "age": {"young", "middle", "old"},
    "bmi": {"low", "medium", "partly_high", "high"},
    "systolic": {"normal", "pre_high", "high"},
    "diastolic": {"normal", "pre_high", "high"},
    "glucose": {"low", "normal", "high"},
    "risk": {"low", "moderate", "borderline", "high"},
}


@dataclass(frozen=True)
class FuzzyRule:
    rule_id: int
    antecedents: Dict[str, Condition]
    consequent: str
    description: str
    weight: float = 1.0
    connective: Connective = "and"


def _normalize_condition(value: Condition) -> tuple[str, ...]:
    if isinstance(value, tuple):
        return value
    return (value,)


def validate_rule_base(rules: Iterable[FuzzyRule]) -> None:
    rule_list = list(rules)
    seen_rule_ids: set[int] = set()

    for rule in rule_list:
        if rule.rule_id in seen_rule_ids:
            raise ValueError(f"Duplicate rule_id detected: {rule.rule_id}")
        seen_rule_ids.add(rule.rule_id)

        if not rule.antecedents:
            raise ValueError(f"Rule {rule.rule_id} must have at least one antecedent.")

        if not 0.0 <= rule.weight <= 1.0:
            raise ValueError(f"Rule {rule.rule_id} weight must be in range [0.0, 1.0].")

        if rule.connective not in {"and", "or_prob"}:
            raise ValueError(f"Rule {rule.rule_id} has unsupported connective '{rule.connective}'.")

        if rule.consequent not in VALID_TERMS["risk"]:
            raise ValueError(
                f"Rule {rule.rule_id} consequent '{rule.consequent}' is not a valid risk term."
            )

        for variable_name, condition in rule.antecedents.items():
            if variable_name not in VALID_TERMS or variable_name == "risk":
                raise ValueError(
                    f"Rule {rule.rule_id} uses unsupported antecedent variable '{variable_name}'."
                )

            normalized = _normalize_condition(condition)
            if not normalized:
                raise ValueError(f"Rule {rule.rule_id} has an empty term tuple for '{variable_name}'.")

            invalid_terms = [term for term in normalized if term not in VALID_TERMS[variable_name]]
            if invalid_terms:
                raise ValueError(
                    f"Rule {rule.rule_id} has invalid terms {invalid_terms} for '{variable_name}'."
                )


def _pack_condition(terms: tuple[str, ...]) -> Condition:
    return terms[0] if len(terms) == 1 else terms


def build_reduced_rule_base() -> List[FuzzyRule]:
    rules: List[FuzzyRule] = []
    rule_id = 1

    def add_rule(
        antecedents: Dict[str, Condition],
        consequent: str,
        description: str,
        weight: float,
        connective: Connective = "and",
    ) -> None:
        nonlocal rule_id
        rules.append(
            FuzzyRule(
                rule_id=rule_id,
                antecedents=antecedents,
                consequent=consequent,
                description=description,
                weight=weight,
                connective=connective,
            )
        )
        rule_id += 1

    # Singleton / near-singleton overrides for extreme signals.
    add_rule({"glucose": "high"}, "high", "High glucose independently drives high risk.", 1.0)
    add_rule({"systolic": "high"}, "high", "High systolic pressure is a high-risk override.", 0.93)
    add_rule({"diastolic": "high"}, "high", "High diastolic pressure is a high-risk override.", 0.93)
    add_rule({"bmi": "high"}, "borderline", "High BMI raises baseline risk.", 0.88)
    add_rule(
        {"age": "old", "glucose": "high"},
        "high",
        "Old age with high glucose strongly indicates high risk.",
        0.95,
    )
    add_rule(
        {"systolic": "high", "diastolic": "high"},
        "high",
        "Either severe systolic or diastolic elevation should trigger high risk.",
        0.98,
        connective="or_prob",
    )

    # Structured reduced rule grid (81 rules): 3 age groups x 3 BMI groups x 3 BP states x 3 glucose states.
    age_groups: list[tuple[str, tuple[str, ...], float]] = [
        ("young", ("young",), 0.0),
        ("middle", ("middle",), 1.0),
        ("old", ("old",), 2.0),
    ]
    bmi_groups: list[tuple[str, tuple[str, ...], float]] = [
        ("lean_or_normal", ("low", "medium"), 0.4),
        ("partly_high", ("partly_high",), 1.1),
        ("high", ("high",), 2.0),
    ]
    bp_templates: list[tuple[str, Condition, Condition, float]] = [
        ("stable", "normal", "normal", 0.0),
        ("pre_high", "pre_high", ("normal", "pre_high"), 1.5),
        ("hypertensive", ("pre_high", "high"), "high", 3.0),
    ]
    glucose_groups: list[tuple[str, float]] = [
        ("low", 0.0),
        ("normal", 1.2),
        ("high", 3.2),
    ]

    for age_name, age_terms, age_score in age_groups:
        for bmi_name, bmi_terms, bmi_score in bmi_groups:
            for bp_name, systolic_condition, diastolic_condition, bp_score in bp_templates:
                for glucose_term, glucose_score in glucose_groups:
                    total_score = age_score + bmi_score + bp_score + glucose_score

                    if total_score < 2.2:
                        consequent = "low"
                    elif total_score < 4.6:
                        consequent = "moderate"
                    elif total_score < 6.8:
                        consequent = "borderline"
                    else:
                        consequent = "high"

                    weight = min(0.7, 0.56 + (total_score / 20.0))
                    if glucose_term == "high":
                        weight = min(0.7, weight + 0.05)

                    add_rule(
                        antecedents={
                            "age": _pack_condition(age_terms),
                            "bmi": _pack_condition(bmi_terms),
                            "systolic": systolic_condition,
                            "diastolic": diastolic_condition,
                            "glucose": glucose_term,
                        },
                        consequent=consequent,
                        description=(
                            f"{age_name} age, {bmi_name} BMI, {bp_name} BP, and {glucose_term} glucose."
                        ),
                        weight=round(weight, 3),
                    )

    # Compensatory OR rules for strong multi-factor extremes.
    add_rule(
        {"glucose": "high", "systolic": "high"},
        "high",
        "High glucose or high systolic pressure should strongly elevate risk.",
        0.95,
        connective="or_prob",
    )
    add_rule(
        {"glucose": "high", "diastolic": "high"},
        "high",
        "High glucose or high diastolic pressure should strongly elevate risk.",
        0.95,
        connective="or_prob",
    )
    add_rule(
        {"bmi": "high", "glucose": "high"},
        "high",
        "Either high BMI or high glucose keeps risk elevated.",
        0.92,
        connective="or_prob",
    )

    validate_rule_base(rules)
    return rules


RULES: List[FuzzyRule] = build_reduced_rule_base()


def _resolve_condition(
    fuzzy_values: Dict[str, Dict[str, float]],
    variable_name: str,
    term_condition: Condition,
) -> float:
    if isinstance(term_condition, tuple):
        return max(fuzzy_values[variable_name].get(term, 0.0) for term in term_condition)
    return fuzzy_values[variable_name].get(term_condition, 0.0)


def _probabilistic_or(left: float, right: float) -> float:
    return left + right - (left * right)


def _combine_strengths(strengths: List[float], connective: Connective) -> float:
    if not strengths:
        return 0.0
    if connective == "and":
        return float(min(strengths))

    combined = strengths[0]
    for value in strengths[1:]:
        combined = _probabilistic_or(combined, value)
    return float(max(0.0, min(1.0, combined)))


def evaluate_rules(
    fuzzy_values: Dict[str, Dict[str, float]], rules: Iterable[FuzzyRule] | None = None
) -> List[Dict[str, float | int | str]]:
    active_rules: List[Dict[str, float | int | str]] = []
    rules_to_apply = list(rules if rules is not None else RULES)

    for rule in rules_to_apply:
        strengths = []
        for variable_name, condition in rule.antecedents.items():
            strengths.append(_resolve_condition(fuzzy_values, variable_name, condition))

        base_strength = _combine_strengths(strengths, rule.connective)
        firing_strength = base_strength * rule.weight
        active_rules.append(
            {
                "rule_id": rule.rule_id,
                "strength": firing_strength,
                "consequent": rule.consequent,
                "description": rule.description,
                "weight": rule.weight,
                "connective": rule.connective,
            }
        )

    return active_rules


def aggregate_output(
    rule_results: List[Dict[str, float | int | str]],
    risk_universe: np.ndarray,
    risk_memberships: Dict[str, np.ndarray],
) -> np.ndarray:
    aggregated = np.zeros_like(risk_universe, dtype=float)

    for result in rule_results:
        strength = float(result["strength"])
        consequent = str(result["consequent"])
        clipped = np.fmin(strength, risk_memberships[consequent])
        aggregated = np.fmax(aggregated, clipped)

    return aggregated
