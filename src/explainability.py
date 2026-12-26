# src/explainability.py
# Optional bonus module: 3-band risk mapping, clinical rule-override checks,
# per-patient Logistic Regression feature contributions, What-If dose curve, and JSONL audit log.

import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
NUMERIC_COLS = ["Age", "Biomarker_Level", "Vaccine_Dose_mcg"]


def map_risk_band(probability: float) -> str:
    """Map binary risk probability into Low / Moderate / High bands for dashboard display."""
    if probability < 0.35:
        return "Low"
    elif probability <= 0.65:
        return "Moderate"
    return "High"


def check_clinical_rules(patient_dict: dict) -> dict:
    """
    Evaluate explicit safety rules directly from data/mrna_safety_guidelines.txt.
    Returns triggered warning flags and whether secondary clinician review is required.
    """
    age = float(patient_dict["Age"])
    biomarker = float(patient_dict["Biomarker_Level"])
    conditions = int(patient_dict["Pre_Existing_Conditions"])
    dose = float(patient_dict["Vaccine_Dose_mcg"])
    prior_rx = str(patient_dict["Prior_Reaction_History"])

    flags = []
    if dose > 100.0:
        flags.append(
            f"Candidate dose ({dose:.1f} mcg) exceeds 100 mcg high-reactogenicity threshold (Section 2.1)."
        )
    if age >= 65 and conditions >= 2:
        flags.append(
            f"Age {int(age)} (>=65) with {conditions} pre-existing conditions requires secondary clinician review (Section 2.2)."
        )
    if conditions >= 3:
        flags.append(
            f"{conditions} pre-existing conditions (>=3) requires secondary review (Section 3.2)."
        )
    if prior_rx == "Moderate":
        flags.append(
            "Prior history of moderate mRNA reaction requires secondary review even if resolved (Section 3.2)."
        )
    if biomarker > 7.0 and dose > 100.0:
        flags.append(
            f"Elevated biomarker ({biomarker:.2f} mg/L) combined with dose >100 mcg requires review/deferral (Sections 2.3 & 3.2)."
        )
    elif biomarker > 7.0:
        flags.append(
            f"Elevated inflammatory biomarker ({biomarker:.2f} mg/L): consider deferring dose or lowest tier with monitoring (Section 2.3)."
        )

    return {
        "flags": flags,
        "requires_secondary_review": len(flags) > 0,
    }


def explain_patient_prediction(patient_dict: dict, out_dir=None) -> dict:
    """
    Score a single patient with Module 1's serialized model and compute per-feature
    contributions to the predicted risk plus any Rule-vs-ML override status.
    """
    output_root = Path(out_dir) if out_dir is not None else ROOT_DIR / "outputs"
    model = joblib.load(output_root / "risk_model.joblib")
    prep = joblib.load(output_root / "preprocessor.joblib")
    scaler = prep["scaler"]
    encoder = prep["encoder"]
    feature_cols = prep["feature_cols"]

    row = pd.DataFrame([patient_dict])
    row["Prior_Reaction_History"] = encoder.transform(row["Prior_Reaction_History"])
    row[NUMERIC_COLS] = scaler.transform(row[NUMERIC_COLS])
    X_row = row[feature_cols]

    prob = float(model.predict_proba(X_row)[0][1])
    pred = int(model.predict(X_row)[0])
    binary_label = "High" if pred == 1 else "Low"
    risk_band = map_risk_band(prob)

    # Per-patient linear log-odds contribution for Logistic Regression
    x_vals = X_row.iloc[0].to_numpy(dtype=float)
    if hasattr(model, "coef_"):
        coefs = model.coef_[0]
        raw_contribs = coefs * x_vals
    elif hasattr(model, "feature_importances_"):
        raw_contribs = model.feature_importances_ * x_vals
    else:
        raw_contribs = np.zeros(len(feature_cols))

    contributions = [
        {"feature": col, "contribution": round(float(val), 4)}
        for col, val in zip(feature_cols, raw_contribs)
    ]
    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)

    rules = check_clinical_rules(patient_dict)
    rule_override = (binary_label == "Low") and rules["requires_secondary_review"]

    return {
        "binary_label": binary_label,
        "risk_band": risk_band,
        "probability": round(prob, 4),
        "contributions": contributions,
        "rule_flags": rules["flags"],
        "requires_secondary_review": rules["requires_secondary_review"],
        "rule_override": rule_override,
    }


def simulate_dose_curve(patient_dict: dict, out_dir=None, min_dose: int = 25, max_dose: int = 150, step: int = 5):
    """Sweep Vaccine_Dose_mcg from 25 to 150 mcg to show how predicted risk shifts across the 100 mcg bound."""
    output_root = Path(out_dir) if out_dir is not None else ROOT_DIR / "outputs"
    model = joblib.load(output_root / "risk_model.joblib")
    prep = joblib.load(output_root / "preprocessor.joblib")
    scaler = prep["scaler"]
    encoder = prep["encoder"]
    feature_cols = prep["feature_cols"]

    doses = list(range(min_dose, max_dose + 1, step))
    rows = []
    for d in doses:
        rec = dict(patient_dict)
        rec["Vaccine_Dose_mcg"] = float(d)
        rows.append(rec)

    df_sim = pd.DataFrame(rows)
    df_sim["Prior_Reaction_History"] = encoder.transform(df_sim["Prior_Reaction_History"])
    df_sim[NUMERIC_COLS] = scaler.transform(df_sim[NUMERIC_COLS])
    probs = model.predict_proba(df_sim[feature_cols])[:, 1]
    return doses, [round(float(p), 4) for p in probs]


def append_audit_log(patient_dict: dict, explanation: dict, report_dict: dict, out_dir=None) -> Path:
    """Append a timestamped JSONL clinician review audit record (bonus traceability feature)."""
    output_root = Path(out_dir) if out_dir is not None else ROOT_DIR / "outputs"
    log_path = output_root / "reports" / "audit_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "patient": patient_dict,
        "ml_binary_label": explanation["binary_label"],
        "risk_band": explanation["risk_band"],
        "probability": explanation["probability"],
        "rule_override": explanation["rule_override"],
        "eligible_for_vaccine": report_dict.get("Eligible_For_Vaccine"),
        "recommended_dose_mg": report_dict.get("Recommended_Dose_mg"),
        "disclaimer_present": bool(report_dict.get("Disclaimer")),
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return log_path
