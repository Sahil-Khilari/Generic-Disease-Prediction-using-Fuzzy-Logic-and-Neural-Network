# Disease Risk Prediction using Fuzzy Logic

This repository implements a **Mamdani fuzzy inference system** for educational disease-risk estimation, enhanced with **neural network integration** for learning from data.

The model predicts:

- A continuous risk score in [0, 100]
- A categorical risk level: Low, Moderate, Borderline, High

The system is designed for explainability and demonstration, not for diagnosis.

## Important Notice

This project is for educational demonstration only. It is not a medical diagnosis system and must not be used for clinical decisions.

## Technical Highlights

- **Mamdani fuzzy inference** with min-max composition
- **Defuzzification** by centroid
- **5 input variables** with overlapping membership functions (trapmf, trimf, gaussmf)
- **90+ rule fuzzy knowledge base** with:
  - Singleton override rules for extreme values
  - Probabilistic OR for multi-factor risks
  - Weighted rules (0.5-1.0 range)
- **4 output risk levels**: Low, Moderate, Borderline, High
- **Explainable outputs**:
  - Fired rule list with firing strengths
  - Top 3 contributing rules
  - Output membership degrees
- **Neural extensions** (logic.md Section 5):
  - ANFIS: Learn optimal membership function parameters from data
  - Feature weighting layer: Learn interaction effects (age × glucose, etc.)
  - Hybrid fuzzy-neural architecture
- **Two user interfaces**:
  - CLI (interactive and batch)
  - Streamlit UI

## System Architecture

Following the comprehensive design in logic.md:

```
INPUTS (5 variables with physiologically-grounded ranges)
  Age: 0-120 years
  BMI: 12-50 kg/m²
  Systolic BP: 70-210 mmHg
  Diastolic BP: 40-130 mmHg
  Glucose: 50-350 mg/dL
        ↓
FUZZIFICATION LAYER
  Trapmf: Age ranges, BP categories, BMI categories (flat-top plateaus)
  Trimf: BMI/BP transitions (sharp peaks)
  Gaussmf: Glucose levels (smooth biomarker curves)
  Output: 5-dimensional membership degree vectors
        ↓
RULE BASE (90+ rules)
  Singleton extremes (weight 0.85-1.0):
    - High glucose → high risk
    - High systolic → high risk
    - High diastolic → high risk
  Compound patterns (weight 0.5-0.7):
    - 81-rule grid: (3 ages × 3 BMI groups × 3 BP states × 3 glucose states)
  Compensatory OR rules:
    - High glucose OR high systolic → high risk
    - High BMI OR high glucose → elevated risk
        ↓
INFERENCE ENGINE
  AND: min T-norm
  OR: Probabilistic sum: μ_OR = μ_A + μ_B - (μ_A × μ_B)
  Rule Weights: Firing strength × weight
        ↓
OPTIONAL NEURAL LAYER (ANFIS / Feature Weighting)
  Learn feature importance from data
  Learn membership function parameters
  Learn rule weights
        ↓
DEFUZZIFICATION & OUTPUT
  Centroid method → crisp risk score (0-100)
  Maximum membership → risk level classification
```

## Project Structure

```
SC-prj/
  src/
    __init__.py
    fuzzy_system.py           # Main FuzzyDiseasePredictor class
    membership_functions.py   # Universes, MF definitions, fuzzification
    rule_base.py              # 90+ rules with weights and conditions
    validators.py             # Input validation and BP conversion
    anfis.py                  # ANFIS learner (NEW)
    feature_weighting.py      # Neural feature weighting layer (NEW)
  tests/
    test_system.py
    test_membership.py
    test_rule_base.py
    test_validators.py
    test_cases.py
    test_neural_components.py # Tests for ANFIS and feature layer (NEW)
  console_demo.py             # CLI interface (interactive & batch)
  streamlit_app.py            # Web UI
  neural_integration_example.py # Examples of neural extensions (NEW)
  requirements.txt
  logic.md                    # Comprehensive design specification
  DISCLAIMER.txt
```

## Dependencies

Main runtime packages:

- numpy
- scipy
- scikit-fuzzy
- streamlit

Testing:

- pytest

Install all dependencies with:

```powershell
pip install -r requirements.txt
```

## How to Run

### Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Console App

Interactive mode:

```powershell
python console_demo.py --mode interactive
```

Batch sample mode:

```powershell
python console_demo.py --mode batch
```

### Streamlit UI

```powershell
streamlit run streamlit_app.py
```

### Test Suite

```powershell
pytest -v
```

### Neural Integration Examples

View examples of ANFIS and feature weighting:

```powershell
python neural_integration_example.py
```

## Inference Pipeline

1. **Input validation** → crisp values checked against domain limits
2. **Fuzzification** → convert crisp inputs to membership degrees for all terms
3. **Rule evaluation** → compute firing strength per rule (min for AND, probabilistic sum for OR)
4. **Output aggregation** → clip each rule's consequent by strength, max-aggregate all outputs
5. **Defuzzification** → centroid of aggregated output membership function
6. **Classification** → project risk score onto output terms, select highest membership
7. **Neural enhancement** (optional):
   - ANFIS: Optimize MF parameters and rule weights from labeled data
   - Feature layer: Learn feature importance and interactions

## Fuzzy Rule Examples

### Singleton Override Rules (extreme value detection)

```
Rule 1: IF glucose IS high THEN risk IS high (weight: 1.0)
Rule 2: IF systolic IS high THEN risk IS high (weight: 0.93)
Rule 3: IF diastolic IS high THEN risk IS high (weight: 0.93)
Rule 4: IF bmi IS high THEN risk IS borderline (weight: 0.88)
```

### Compound Pattern Rules (risk stratification)

```
Rule 8: IF age IS young AND bmi IS lean_or_normal AND systolic IS normal 
            AND diastolic IS normal AND glucose IS normal 
        THEN risk IS low (weight: 0.56)

Rule 47: IF age IS middle AND bmi IS partly_high AND systolic IS pre_high 
             AND diastolic IS normal_or_prehigh AND glucose IS normal 
         THEN risk IS moderate (weight: 0.62)

Rule 90: IF glucose IS high OR bmi IS high 
         THEN risk IS high (weight: 0.92, connective: or_prob)
```

### Total Rule Count: 90+ rules

- 6 singleton/compensatory override rules
- 81 grid-based compound rules (3×3×3×3 age-BMI-BP-glucose combinations)
- 3 multi-factor OR rules
- All weights properly distributed between compound (0.5-0.7) and singleton (0.85-1.0)

## Neural Extensions (From logic.md Section 5)

### A. ANFIS (Adaptive Neuro-Fuzzy Inference System)

```python
from src.anfis import ANFISLearner

# Train ANFIS with labeled patient data
anfis = ANFISLearner(learning_rate=0.01, max_iterations=1000)
optimized_params, final_loss = anfis.train(
    training_data=[...],  # Dicts with age, bmi, systolic, diastolic, glucose
    training_labels=[...]  # Target risk scores (0-100)
)

# Apply to system
anfis.apply_trained_parameters(optimized_params)
```

Benefits:
- Automatically learns optimal membership function parameters
- Learns rule weights from data
- Eliminates hand-tuned parameter bias
- Preserves Mamdani explainability

### B. Feature Weighting Layer

```python
from src.feature_weighting import FeatureWeightingLayer

# Learn feature interactions
feature_layer = FeatureWeightingLayer(input_dim=5, hidden_dim=10)
feature_layer.train(training_data, training_labels, num_epochs=100)

# Use in predictor
predictor = FuzzyDiseasePredictor(feature_weighting_layer=feature_layer)
```

Benefits:
- Learns age-glucose interaction
- Learns BMI-glucose interaction
- Adapts to population-specific patterns
- Shallow neural network (fast inference)

### C. Hybrid Architecture

Combine Mamdani transparency with neural accuracy:

```python
# Transparent fuzzy rules + learned interactions
predictor = FuzzyDiseasePredictor(feature_weighting_layer=trained_layer)
result = predictor.predict(age, bmi, systolic, diastolic, glucose)

# Output includes both:
# - Fuzzy membership degrees (why)
# - Top fired rules (explanation)
# - Learned interaction effects (accuracy boost)
```

## Membership Function Strategy

| Variable | Type | Reason |
|---|---|---|
| Age | trapezoid | Sustains across "young", "middle", "old" bands |
| BMI | trapezoid + triangle | Normal BMI (18.5-24.9) has flat top, transitions are sharp |
| Systolic BP | trapezoid | Clinical guidelines define ranges (e.g., 130-139 = Stage 1) |
| Diastolic BP | trapezoid | Same reasoning as Systolic |
| Glucose | Gaussian | Smooth biomarker distribution, avoids sharp cliffs |
| Output (Risk) | trapezoid + triangle | Boundaries (low/high) sustained, mid-zones peaked |

Why this mix?
- **trapmf**: Ranges with clinically-defined "safe zones" (flat peaks)
- **trimf**: Sharp transitions between categories
- **gaussmf**: Continuous biomarkers vary smoothly around ideal values

NOT uniform Gaussian: Would cause "low BMI weakly fires high BMI rule" — unacceptable for medical systems.

## Test Coverage

- **Unit tests** (30 total):
  - Membership function shapes and fuzzification
  - Rule firing and aggregation logic
  - Deterministic prediction
  - Input validation
  - Neural component initialization and training
- **Integration tests** (7 cases):
  - End-to-end prediction pipeline
  - Example patient profiles
  - Age-only and multi-factor cases
- **Regression tests**:
  - Canonical profiles (healthy, critical glucose, critical BP)
  - Deterministic output for identical inputs

Run all tests:

```powershell
pytest -v
```

## Known Limitations

- Educational heuristic model, not clinically validated
- ANFIS requires labeled training data (diagnoses with confirmed risk levels)
- No probabilistic calibration against real-world disease prevalence
- Defuzzification is deterministic; no uncertainty quantification in output
- Neural components are lightweight (10 hidden neurons); scale up if needed

## Future Improvements (Beyond logic.md)

1. **Temporal modeling**: Track risk over time (patient risk trajectories)
2. **Sensitivity analysis**: Which input change → largest risk change?
3. **Bayesian uncertainty**: Output confidence intervals (Bayesian fuzzy)
4. **Multi-condition prediction**: Extend to other diseases (diabetes, stroke)
5. **Continual learning**: Adapt system as new labeled data arrives
6. **Fairness analysis**: Detect if predictions vary by demographic factors

## Project Structure

```
SC-prj/
  src/
    __init__.py
    fuzzy_system.py
    membership_functions.py
    rule_base.py
    validators.py
  tests/
    test_membership.py
    test_rule_base.py
    test_system.py
    test_cases.py
  console_demo.py
  streamlit_app.py
  requirements.txt
  DISCLAIMER.txt
```

## Dependencies

Main runtime packages:

- numpy
- scipy
- scikit-fuzzy
- streamlit

Testing:

- pytest

Install all dependencies with:

```powershell
pip install -r requirements.txt
```

## End-to-End Inference Pipeline

The prediction path is deterministic and runs as follows.

1. Raw input collection
   - From CLI or Streamlit UI:
     - age
     - bmi
     - systolic
     - diastolic
     - glucose

2. Input validation and BP transformation
   - Numeric parsing and range checks
   - Constraint enforcement: diastolic < systolic
   - BP index computation (mean arterial pressure approximation):

     BP_index = diastolic + (systolic - diastolic) / 3

3. Universe and membership setup
   - Continuous universes are generated per variable
   - Membership arrays are generated from term specs using trimf and trapmf

4. Fuzzification
   - Each crisp input is converted into degrees for all terms of that variable
   - Degree interpolation is done with scikit-fuzzy interpolation

5. Rule evaluation
   - Each rule antecedent is resolved term-by-term
   - Rule firing strength = min(all antecedent degrees)
   - None in antecedent means wildcard (degree 1.0)
   - Tuple antecedent means OR over terms (max)

6. Output aggregation
   - For each fired rule:
     - clip consequent membership by firing strength (min)
     - aggregate with existing output by max

7. Defuzzification
   - If aggregated output is non-zero, risk score is centroid of aggregated output
   - If no rules contribute, score defaults to 0.0

8. Final classification
   - Score is projected onto risk term membership functions
   - Label = term with highest membership degree
   - Confidence = max risk-term degree

9. Explainability payload
   - all active rules
   - top 3 rules by strength
   - risk term membership degrees

## Variable Definitions and Term Sets

Defined in src/membership_functions.py.

Input universes:

- age: 0 to 120
- bmi: 10 to 50
- bp_index: 50 to 180
- glucose: 50 to 350

Output universe:

- risk: 0 to 100

Linguistic terms:

- age: young, middle, old
- bmi: normal, overweight, obese
- bp_index: low, normal, high, very_high
- glucose: normal, prediabetic, high, very_high
- risk: low, medium, high

Membership function types used:

- trimf (triangular)
- trapmf (trapezoidal)

## Rule Base (23 Rules)

Defined in src/rule_base.py.

### Critical override rules

1. glucose very_high -> high
2. bp_index very_high -> high

### High glucose logic

3. bp_index high and glucose high -> high
4. bmi obese and glucose high -> high
5. age old and glucose high -> high
6. bmi overweight and glucose high -> medium
7. glucose high -> medium

### Prediabetic glucose logic

8. bp_index high and glucose prediabetic -> high
9. bmi obese and glucose prediabetic -> high
10. age old and glucose prediabetic -> high
11. glucose prediabetic -> medium

### Normal glucose baseline by age/BMI/BP

12. age young, bmi normal, bp low/normal, glucose normal -> low
13. age young, bmi overweight, bp low/normal, glucose normal -> low
14. age young, bmi obese, bp low/normal, glucose normal -> medium
15. age young, bp high, glucose normal -> medium
16. age middle, bmi normal, bp low/normal, glucose normal -> low
17. age middle, bmi overweight, bp low/normal, glucose normal -> medium
18. age middle, bmi obese, bp low/normal, glucose normal -> medium
19. age middle, bp high, glucose normal -> medium
20. age old, bmi normal, bp low/normal, glucose normal -> medium
21. age old, bmi overweight, bp low/normal, glucose normal -> medium
22. age old, bmi obese, bp low/normal, glucose normal -> high
23. age old, bp high, glucose normal -> high

Notes:

- The rulebase intentionally uses overlapping rules to preserve fuzzy blending behavior.
- Critical variables (very high glucose, very high BP) are encoded as direct high-risk overrides.

## Function-Level Implementation Map

This section lists the main functions and their role in the pipeline.

### src/validators.py

- _to_float(value, field_name)
  - Converts input into float with explicit error handling.
- _validate_range(field_name, value)
  - Enforces configured min/max domain limits.
- compute_bp_index(systolic, diastolic)
  - Computes BP index from systolic and diastolic values.
- validate_core_inputs(age, bmi, bp_index, glucose)
  - Validation path when BP index is already available.
- validate_user_inputs(age, bmi, systolic, diastolic, glucose)
  - Main validation path for user-facing APIs.

### src/membership_functions.py

- generate_universe(variable_name)
  - Builds a numeric universe using configured range and step.
- _build_mf(universe, mf_type, params)
  - Creates trimf/trapmf arrays for a term.
- build_all_memberships()
  - Builds all variable universes and all term membership arrays.
- interp_degree(universe, mf, value)
  - Interpolates a crisp value against one membership function.
- fuzzify_inputs(inputs, universes, memberships)
  - Converts all crisp inputs into term-degree dictionaries.
- classify_risk_score(risk_score, risk_universe, risk_memberships)
  - Maps risk score to Low/Medium/High membership degrees and best label.

### src/rule_base.py

- _resolve_condition(fuzzy_values, variable_name, term_condition)
  - Resolves antecedent condition:
    - wildcard (None)
    - single term
    - OR tuple across terms
- evaluate_rules(fuzzy_values, rules=None)
  - Computes firing strength for each rule and returns per-rule result dict.
- aggregate_output(rule_results, risk_universe, risk_memberships)
  - Applies Mamdani clipping and max aggregation over output membership.

### src/fuzzy_system.py

- FuzzyDiseasePredictor.__init__()
  - Precomputes universes and membership arrays.
- FuzzyDiseasePredictor._infer(fuzzy_input)
  - Core inference engine:
    - fuzzify
    - evaluate rules
    - aggregate
    - defuzzify
    - classify
    - produce explainability bundle
- FuzzyDiseasePredictor.predict(age, bmi, systolic, diastolic, glucose)
  - Public API with full user input validation and BP conversion.
- FuzzyDiseasePredictor.predict_from_bp_index(age, bmi, bp_index, glucose)
  - Public API when BP index is already precomputed.

### console_demo.py

- _print_result(result)
  - Formats prediction details and top fired rules.
- run_interactive(predictor)
  - REPL-style CLI workflow.
- run_batch(predictor)
  - Executes built-in sample cases.
- main()
  - Command-line entrypoint and mode router.

### streamlit_app.py

- Streamlit form and submit workflow
  - Collects inputs, runs predictor.predict(...), and renders metrics plus rule explanation.

## How to Run

### Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Console App

Interactive mode:

```powershell
python console_demo.py --mode interactive
```

Batch sample mode:

```powershell
python console_demo.py --mode batch
```

### Streamlit UI

```powershell
streamlit run streamlit_app.py
```

### Test Suite

```powershell
pytest -v
```

## Test Coverage Summary

- Membership tests: term shapes and fuzzification behavior
- Rule-base tests: rule firing and output aggregation integrity
- System tests: deterministic prediction and expected category behavior
- Parametric case tests: regression checks on canonical profiles

## Known Limitations

- Educational heuristic model, not clinically validated
- Rule weights are implicit via membership design and overlap, not learned from data
- No probabilistic calibration against real-world prevalence
- Crisp boundaries still depend on handcrafted term specifications
