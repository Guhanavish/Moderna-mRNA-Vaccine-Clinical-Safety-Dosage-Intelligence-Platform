# app.py
# Optional Bonus Feature: Minimal Monochrome Interactive Clinical Decision-Support Dashboard.
# Run with: streamlit run app.py

import sys
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from explainability import (
    explain_patient_prediction,
    simulate_dose_curve,
    append_audit_log,
)
from attention import (
    encode_sequence,
    self_attention,
    sinusoidal_positional_encoding,
)
from report_generator import (
    generate_report,
    save_report_pair,
    _offline_rule_backed_response,
)

st.set_page_config(
    page_title="mRNA-VIP | Clinical Safety & Dosage Intelligence",
    layout="wide",
)

# Minimal monochrome theme styling (no gradients)
st.markdown(
    """
    <style>
    .stApp { background-color: #FFFFFF; color: #111111; }
    section[data-testid="stSidebar"] { background-color: #F6F6F6; border-right: 1px solid #E2E2E2; }
    .mono-card {
        border: 1px solid #111111;
        padding: 14px 16px;
        margin-bottom: 12px;
        background-color: #FAFAFA;
    }
    .mono-banner {
        border: 2px solid #111111;
        background-color: #111111;
        color: #FFFFFF;
        padding: 12px 16px;
        margin: 10px 0;
        font-size: 0.92rem;
    }
    .mono-disclaimer {
        border-left: 3px solid #111111;
        padding: 8px 12px;
        background-color: #F4F4F4;
        font-size: 0.85rem;
        color: #333333;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("mRNA Vaccine Clinical Safety & Dosage Intelligence")
st.markdown(
    '<div class="mono-disclaimer">'
    "<strong>Educational Prototype Disclaimer:</strong> Student engineering project built on synthetic "
    "patient records and reference guidelines. Not intended for real clinical or medical decisions."
    "</div>",
    unsafe_allow_html=True,
)
st.write("")

tab1, tab2, tab3 = st.tabs([
    "1. Patient Risk & Dosage Review",
    "2. mRNA Self-Attention Explorer",
    "3. Pipeline Dashboard & Metrics",
])

# ---------------------------------------------------------
# TAB 1: Interactive Patient Risk + Rule Override + Explainability + Report
# ---------------------------------------------------------
with tab1:
    with st.sidebar:
        st.header("Patient Profile")
        age = st.slider("Age (years)", 18, 85, 68)
        biomarker = st.slider("Inflammatory Biomarker (mg/L)", 0.5, 16.0, 8.4, step=0.1)
        conditions = st.slider("Pre-Existing Conditions", 0, 4, 2)
        dose_mcg = st.slider("Candidate Vaccine Dose (mcg)", 25, 150, 120, step=5)
        prior_rx = st.selectbox("Prior Reaction History", ["None", "Mild", "Moderate"], index=2)
        st.divider()
        report_mode = st.radio(
            "Report Generator Mode",
            ["Offline (Rule-Backed)", "Live LLM (.env provider)"],
            index=0,
        )

    patient = {
        "Age": age,
        "Biomarker_Level": float(biomarker),
        "Pre_Existing_Conditions": int(conditions),
        "Vaccine_Dose_mcg": float(dose_mcg),
        "Prior_Reaction_History": prior_rx,
    }

    exp = explain_patient_prediction(patient)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ML Binary Class", f"{exp['binary_label']} Risk")
    c2.metric("3-Band Risk Tier", exp["risk_band"])
    c3.metric("Predicted Probability", f"{exp['probability']:.1%}")
    c4.metric(
        "Clinician Review",
        "Required" if exp["requires_secondary_review"] else "Standard",
    )

    if exp["rule_override"]:
        st.markdown(
            '<div class="mono-banner">'
            "<strong>RULE-VS-ML OVERRIDE ACTIVE:</strong> The ML classifier predicted Low risk, "
            "but one or more regulatory safety guidelines below still mandate secondary clinician review."
            "</div>",
            unsafe_allow_html=True,
        )

    if exp["rule_flags"]:
        st.subheader("Triggered Guideline Checks")
        for flag in exp["rule_flags"]:
            st.markdown(f"- {flag}")
    else:
        st.info("No guideline warning flags triggered for this profile.")

    col_left, col_right = st.columns(2)

    # Per-patient feature contribution bar chart
    with col_left:
        st.subheader("Per-Patient Feature Contributions")
        feats = [c["feature"] for c in exp["contributions"]][::-1]
        vals = [c["contribution"] for c in exp["contributions"]][::-1]
        colors = ["#111111" if v >= 0 else "#999999" for v in vals]

        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.barh(feats, vals, color=colors, edgecolor="#111111", linewidth=0.6)
        ax.axvline(0, color="#111111", linewidth=0.9)
        ax.set_xlabel("Log-Odds Contribution (+ increases risk, - reduces risk)")
        ax.set_title("Logistic Regression Feature Impact")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # What-If dose simulator curve
    with col_right:
        st.subheader("What-If Dose Simulator (25–150 mcg)")
        doses, probs = simulate_dose_curve(patient)
        fig2, ax2 = plt.subplots(figsize=(6, 3.8))
        ax2.plot(doses, probs, color="#111111", linewidth=2, label="Predicted Risk Prob.")
        ax2.axvline(100, color="#555555", linestyle="--", linewidth=1.2, label="100 mcg Guideline Limit")
        ax2.scatter([dose_mcg], [exp["probability"]], color="#111111", s=60, zorder=5, label="Selected Dose")
        ax2.set_ylim(0, 1.0)
        ax2.set_xlabel("Candidate Dose (mcg)")
        ax2.set_ylabel("Predicted Risk Probability")
        ax2.set_title("Risk Sensitivity Across Dosage")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.25)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.divider()
    st.subheader("Structured Clinical Safety Report (Module 4)")
    if st.button("Generate Validated Safety Report"):
        summary = (
            f"Age {age}, Biomarker_Level {biomarker} mg/L, {conditions} pre-existing conditions, "
            f"prior reaction: {prior_rx}, candidate dose: {dose_mcg} mcg"
        )
        try:
            if report_mode.startswith("Offline"):
                with open(ROOT_DIR / "data" / "mrna_safety_guidelines.txt", "r", encoding="utf-8") as f:
                    paras = [p.strip() for p in f.read().split("\n\n") if p.strip()]
                chunks = [
                    p for p in paras
                    if ("100 micrograms" in p or "65 and older" in p or "Precautions" in p)
                ][:3]
                caller = lambda s, u: _offline_rule_backed_response(
                    exp["binary_label"], exp["probability"], chunks, float(dose_mcg)
                )
            else:
                from rag_index import load_index, query_guidelines, PERSIST_DIR
                store = load_index(PERSIST_DIR)
                chunks, _ = query_guidelines(
                    store,
                    "What are the dosing limits, age 65 precautions, and elevated biomarker rules?",
                    k=3,
                )
                caller = None

            report, elapsed, attempts = generate_report(
                risk_label=exp["binary_label"],
                risk_probability=exp["probability"],
                guideline_chunks=chunks,
                patient_summary=summary,
                candidate_dose_mcg=float(dose_mcg),
                llm_callable=caller,
            )
            save_report_pair(report, ROOT_DIR / "outputs" / "reports" / "latest_dashboard_report")
            log_file = append_audit_log(patient, exp, report.model_dump())

            st.success(f"Validated report generated in {elapsed:.3f}s (attempts: {attempts}) and logged to `{log_file.name}`.")
            st.json(report.model_dump())
            st.download_button(
                "Download JSON Report",
                data=report.model_dump_json(indent=2),
                file_name="clinical_safety_report.json",
                mime="application/json",
            )
        except Exception as err:
            st.error(f"Report generation failed: {err}")

# ---------------------------------------------------------
# TAB 2: Interactive mRNA Self-Attention + Positional Encoding Toggle
# ---------------------------------------------------------
with tab2:
    st.subheader("Interactive mRNA Self-Attention Explorer (Module 2)")
    seq_input = st.text_input("mRNA Sequence (A, C, G, U only; 5–50 bases)", value="AUGCGAUUACCGUAUGCC")
    use_pos = st.checkbox("Add Sinusoidal Positional Encoding (breaks repeating base bands)", value=False)

    try:
        seq_clean = seq_input.strip().upper()
        if len(seq_clean) < 5 or len(seq_clean) > 50:
            st.warning("Enter between 5 and 50 nucleotide bases.")
        else:
            X = encode_sequence(seq_clean)
            if use_pos:
                X = X + 0.5 * sinusoidal_positional_encoding(len(seq_clean), X.shape[1])
            weights, _ = self_attention(X)
            row_ok = bool(np.allclose(weights.sum(axis=1), 1.0))

            st.caption(f"Sequence length: {len(seq_clean)} | Weights shape: {weights.shape} | Softmax rows sum to 1.0: {row_ok}")
            fig_a, ax_a = plt.subplots(figsize=(6.5, 5))
            im = ax_a.imshow(weights, cmap="gray_r")
            labels = [f"{i}:{b}" for i, b in enumerate(seq_clean)]
            ax_a.set_xticks(range(len(seq_clean)))
            ax_a.set_yticks(range(len(seq_clean)))
            ax_a.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            ax_a.set_yticklabels(labels, fontsize=8)
            ax_a.set_xlabel("Key Position")
            ax_a.set_ylabel("Query Position")
            ax_a.set_title("Self-Attention Weights" + (" (+ Positional Encoding)" if use_pos else ""))
            fig_a.colorbar(im, ax=ax_a)
            fig_a.tight_layout()
            st.pyplot(fig_a)
            plt.close(fig_a)
    except ValueError as err:
        st.error(str(err))

    pos_img = ROOT_DIR / "outputs" / "figures" / "attention_pos_comparison.png"
    if pos_img.exists():
        st.subheader("Side-by-Side Comparison: Without vs. With Positional Encoding")
        st.image(str(pos_img), use_container_width=True)

# ---------------------------------------------------------
# TAB 3: Pipeline Dashboard & Saved Metrics
# ---------------------------------------------------------
with tab3:
    st.subheader("Week 4 Multi-Panel Pipeline Dashboard (150 DPI)")
    dash_img = ROOT_DIR / "outputs" / "figures" / "dashboard.png"
    if dash_img.exists():
        st.image(str(dash_img), use_container_width=True)

    c_left, c_right = st.columns(2)
    cm_lr = ROOT_DIR / "outputs" / "figures" / "confusion_matrix_logistic_regression.png"
    cm_rf = ROOT_DIR / "outputs" / "figures" / "confusion_matrix_random_forest.png"
    if cm_lr.exists():
        c_left.image(str(cm_lr), caption="Logistic Regression (Selected Model)", use_container_width=True)
    if cm_rf.exists():
        c_right.image(str(cm_rf), caption="Random Forest Comparison", use_container_width=True)

    comp_txt = ROOT_DIR / "outputs" / "reports" / "model_comparison.txt"
    if comp_txt.exists():
        with st.expander("View Full Model Comparison & Classification Reports"):
            st.code(comp_txt.read_text(encoding="utf-8"))
