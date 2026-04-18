from src.membership_functions import build_all_memberships, classify_risk_score, fuzzify_inputs


def test_membership_builder_contains_all_variables() -> None:
    universes, memberships = build_all_memberships()
    assert set(universes.keys()) == {"age", "bmi", "systolic", "diastolic", "glucose", "risk"}
    assert set(memberships["risk"].keys()) == {"low", "moderate", "borderline", "high"}


def test_fuzzification_prefers_young_for_low_age() -> None:
    universes, memberships = build_all_memberships()
    fuzzified = fuzzify_inputs(
        {"age": 22.0, "bmi": 22.0, "systolic": 118.0, "diastolic": 76.0, "glucose": 95.0},
        universes,
        memberships,
    )
    assert fuzzified["age"]["young"] > fuzzified["age"]["old"]


def test_classify_risk_score_returns_valid_label() -> None:
    universes, memberships = build_all_memberships()
    label, term_degrees = classify_risk_score(70.0, universes["risk"], memberships["risk"])
    assert label in {"Low", "Moderate", "Borderline", "High"}
    assert all(0.0 <= value <= 1.0 for value in term_degrees.values())
