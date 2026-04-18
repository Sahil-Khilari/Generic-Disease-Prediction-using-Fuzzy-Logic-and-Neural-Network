from src.rule_base import RULES, aggregate_output, evaluate_rules
from src.membership_functions import build_all_memberships


def test_very_high_glucose_rule_fires() -> None:
    fuzzy_values = {
        "age": {"young": 0.0, "middle": 0.0, "old": 1.0},
        "bmi": {"low": 0.0, "medium": 0.0, "partly_high": 0.2, "high": 1.0},
        "systolic": {"normal": 0.0, "pre_high": 0.2, "high": 0.7},
        "diastolic": {"normal": 0.0, "pre_high": 0.3, "high": 0.6},
        "glucose": {"low": 0.0, "normal": 0.1, "high": 0.9},
    }
    results = evaluate_rules(fuzzy_values)
    by_id = {int(item["rule_id"]): float(item["strength"]) for item in results}
    assert by_id[1] == 0.9


def test_rule_base_has_reduced_grid_scale() -> None:
    assert len(RULES) >= 60


def test_aggregation_output_shape_matches_risk_universe() -> None:
    universes, memberships = build_all_memberships()
    fuzzy_values = {
        "age": {"young": 1.0, "middle": 0.0, "old": 0.0},
        "bmi": {"low": 0.0, "medium": 1.0, "partly_high": 0.0, "high": 0.0},
        "systolic": {"normal": 1.0, "pre_high": 0.0, "high": 0.0},
        "diastolic": {"normal": 1.0, "pre_high": 0.0, "high": 0.0},
        "glucose": {"low": 0.0, "normal": 1.0, "high": 0.0},
    }
    results = evaluate_rules(fuzzy_values)
    aggregated = aggregate_output(results, universes["risk"], memberships["risk"])
    assert aggregated.shape == universes["risk"].shape
