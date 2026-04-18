from __future__ import annotations

import streamlit as st

from src.fuzzy_system import FuzzyDiseasePredictor


st.set_page_config(page_title="Fuzzy Disease Risk Predictor", page_icon="+", layout="centered")

st.title("Disease Risk Prediction using Fuzzy Logic")
st.caption("Educational demo only. Not for medical diagnosis.")


def _dominant_term(degrees: dict[str, float]) -> tuple[str, float]:
    term = max(degrees, key=degrees.get)
    return term, float(degrees[term])


def _overall_interpretation(risk_level: str, risk_score: float) -> str:
    if risk_level == "Low":
        return f"Low risk pattern (score {risk_score}). Current profile is generally stable in this model."
    if risk_level == "Moderate":
        return f"Moderate risk pattern (score {risk_score}). Some factors are outside ideal ranges in this model."
    if risk_level == "Borderline":
        return f"Borderline risk pattern (score {risk_score}). The profile is near a high-risk transition zone."
    return f"High risk pattern (score {risk_score}). Multiple strong risk signals are active in this model."


def _factor_note(variable_name: str, term: str) -> str:
    factor_messages = {
        "age": {
            "young": "Age is interpreted in the younger-risk band.",
            "middle": "Age is interpreted in the middle-risk band.",
            "old": "Age is interpreted in the older-risk band.",
        },
        "bmi": {
            "low": "BMI is in the low band.",
            "medium": "BMI is in the model's medium/healthy band.",
            "partly_high": "BMI is in the partly-high transition band.",
            "high": "BMI is in the high-risk band.",
        },
        "systolic": {
            "normal": "Systolic pressure is in the normal band.",
            "pre_high": "Systolic pressure is in the pre-high band.",
            "high": "Systolic pressure is in the high band.",
        },
        "diastolic": {
            "normal": "Diastolic pressure is in the normal band.",
            "pre_high": "Diastolic pressure is in the pre-high band.",
            "high": "Diastolic pressure is in the high band.",
        },
        "glucose": {
            "low": "Glucose is in the low band.",
            "normal": "Glucose is in the normal band.",
            "high": "Glucose is in the high band.",
        },
    }
    return factor_messages.get(variable_name, {}).get(term, "No interpretation available.")

predictor = FuzzyDiseasePredictor()

with st.form("risk_form"):
    age = st.slider("Age", min_value=0, max_value=120, value=30)
    bmi = st.slider("BMI", min_value=12.0, max_value=50.0, value=22.0, step=0.1)
    systolic = st.slider("Systolic BP", min_value=70, max_value=210, value=120)
    diastolic = st.slider("Diastolic BP", min_value=40, max_value=130, value=80)
    glucose = st.slider("Glucose", min_value=50, max_value=350, value=100)
    submitted = st.form_submit_button("Predict Risk")

if submitted:
    try:
        result = predictor.predict(age, bmi, systolic, diastolic, glucose)
        st.subheader("Prediction")
        st.write(result["disclaimer"])

        metric_col_1, metric_col_2, metric_col_3 = st.columns(3)
        metric_col_1.metric("Risk Score", result["risk_score"])
        metric_col_2.metric("Risk Level", result["risk_level"])
        metric_col_3.metric("Confidence", result["confidence"])

        bp_index = round(float(result["inputs"]["bp_index"]), 2)
        risk_score = float(result["risk_score"])
        confidence = float(result["confidence"])
        fuzzified = result["input_fuzzification"]

        age_term, age_deg = _dominant_term(fuzzified["age"])
        bmi_term, bmi_deg = _dominant_term(fuzzified["bmi"])
        systolic_term, systolic_deg = _dominant_term(fuzzified["systolic"])
        diastolic_term, diastolic_deg = _dominant_term(fuzzified["diastolic"])
        glucose_term, glucose_deg = _dominant_term(fuzzified["glucose"])

        st.subheader("Health Interpretation")
        st.write(_overall_interpretation(str(result["risk_level"]), risk_score))
        st.write(
            f"Model confidence is {confidence}. Higher values mean the selected risk level dominates more clearly."
        )
        st.write(f"Computed blood-pressure index used by the model: {bp_index}")

        st.markdown("**Factor-level interpretation**")
        st.write(f"Age: {age_term} ({round(age_deg, 3)}) - {_factor_note('age', age_term)}")
        st.write(f"BMI: {bmi_term} ({round(bmi_deg, 3)}) - {_factor_note('bmi', bmi_term)}")
        st.write(
            f"Systolic BP: {systolic_term} ({round(systolic_deg, 3)}) - "
            f"{_factor_note('systolic', systolic_term)}"
        )
        st.write(
            f"Diastolic BP: {diastolic_term} ({round(diastolic_deg, 3)}) - "
            f"{_factor_note('diastolic', diastolic_term)}"
        )
        st.write(
            f"Glucose: {glucose_term} ({round(glucose_deg, 3)}) - {_factor_note('glucose', glucose_term)}"
        )

        st.markdown("**Primary model reason**")
        if result["top_rules"]:
            strongest = result["top_rules"][0]
            st.info(
                f"Rule {strongest['rule_id']} was the strongest driver (strength {round(float(strongest['strength']), 3)}): "
                f"{strongest['description']}"
            )
        else:
            st.info("No rule fired strongly for this exact combination.")

        st.warning(
            "This output is an educational risk interpretation from a fuzzy-logic model. "
            "It is not a clinical diagnosis."
        )

        st.subheader("Top Fired Rules")
        for rule in result["top_rules"]:
            st.write(
                f"Rule {rule['rule_id']} | strength={round(float(rule['strength']), 3)} | {rule['description']}"
            )

        st.subheader("Risk Membership Degrees")
        st.json(result["risk_membership_degrees"])

    except ValueError as exc:
        st.error(str(exc))
