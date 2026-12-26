# tests/test_pipeline.py
# Comprehensive unit test suite verifying PRD Functional Requirements FR-1.1 through FR-5.3.

import os
import sys
import json
import shutil
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from data_pipeline import load_and_clean, encode_categorical, standardize_splits, NUMERIC_COLS
from risk_model import split_data
from attention import encode_sequence, self_attention, self_attention_torch, multi_head_attention, EMBED_DIM
from rag_index import split_guidelines, approx_token_count
from schemas import ClinicalSafetyReport
from report_generator import (
    generate_report,
    save_report_pair,
    build_user_prompt,
    extract_max_safe_dose_mg,
)
from dashboard import run_module_5


class TestMRNAPlatform(unittest.TestCase):
    # --- Module 1: FR-1.1 to FR-1.7 ---
    def test_fr_1_1_missing_column_raises_named_error(self):
        df = pd.read_csv(ROOT_DIR / "data" / "patient_records.csv")
        df_bad = df.drop(columns=["Biomarker_Level"])
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
            df_bad.to_csv(tmp.name, index=False)
            tmp_path = tmp.name
        try:
            with self.assertRaises(ValueError) as ctx:
                load_and_clean(tmp_path)
            self.assertIn("Biomarker_Level", str(ctx.exception))
        finally:
            os.remove(tmp_path)

    def test_fr_1_2_and_1_3_imputation_and_scaling(self):
        df_clean = load_and_clean(ROOT_DIR / "data" / "patient_records.csv")
        self.assertEqual(int(df_clean.isnull().sum().sum()), 0)

        df_enc, _ = encode_categorical(df_clean)
        X_train, X_test, y_train, y_test = split_data(df_enc, random_state=42)
        X_train_s, _, _ = standardize_splits(X_train, X_test)

        for col in NUMERIC_COLS:
            self.assertAlmostEqual(float(X_train_s[col].mean()), 0.0, places=5)
            self.assertAlmostEqual(float(X_train_s[col].std(ddof=0)), 1.0, places=5)

    def test_fr_1_4_deterministic_stratified_split(self):
        df_clean = load_and_clean(ROOT_DIR / "data" / "patient_records.csv")
        df_enc, _ = encode_categorical(df_clean)
        X_tr1, X_te1, y_tr1, y_te1 = split_data(df_enc, random_state=42)
        X_tr2, X_te2, y_tr2, y_te2 = split_data(df_enc, random_state=42)
        self.assertEqual(len(X_tr1), 400)
        self.assertEqual(len(X_te1), 100)
        self.assertTrue(X_tr1.index.equals(X_tr2.index))
        self.assertTrue(X_te1.index.equals(X_te2.index))

    def test_fr_1_6_and_1_7_artifacts_and_joblib_reload_matches_predictions(self):
        # Both models' confusion matrices + comparison report saved
        self.assertTrue((ROOT_DIR / "outputs" / "figures" / "confusion_matrix.png").exists())
        self.assertTrue((ROOT_DIR / "outputs" / "figures" / "confusion_matrix_logistic_regression.png").exists())
        self.assertTrue((ROOT_DIR / "outputs" / "figures" / "confusion_matrix_random_forest.png").exists())
        self.assertTrue((ROOT_DIR / "outputs" / "figures" / "classification_report.txt").exists())
        self.assertTrue((ROOT_DIR / "outputs" / "reports" / "model_comparison.txt").exists())

        # Reload serialized model and verify predictions match roc_data.json
        model = joblib.load(ROOT_DIR / "outputs" / "risk_model.joblib")
        prep = joblib.load(ROOT_DIR / "outputs" / "preprocessor.joblib")
        with open(ROOT_DIR / "outputs" / "roc_data.json", "r", encoding="utf-8") as f:
            roc_data = json.load(f)

        df_clean = load_and_clean(ROOT_DIR / "data" / "patient_records.csv")
        df_enc = df_clean.copy()
        df_enc["Prior_Reaction_History"] = prep["encoder"].transform(df_enc["Prior_Reaction_History"])
        _, X_test, _, _ = split_data(df_enc, random_state=42)
        X_test_s = X_test.copy()
        X_test_s[NUMERIC_COLS] = prep["scaler"].transform(X_test[NUMERIC_COLS])

        reloaded_probs = model.predict_proba(X_test_s)[:, 1]
        self.assertTrue(np.allclose(reloaded_probs, np.array(roc_data["y_scores"])))

    # --- Module 2: FR-2.1 to FR-2.5 ---
    def test_fr_2_1_and_2_2_sequence_encoding_and_rejection(self):
        X = encode_sequence("ACGU")
        self.assertEqual(X.shape, (4, EMBED_DIM))
        with self.assertRaises(ValueError):
            encode_sequence("ACGX")
        with self.assertRaises(ValueError):
            encode_sequence("A" * 51)

    def test_fr_2_3_and_2_4_self_attention_numpy_and_pytorch(self):
        X = encode_sequence("ACGUACGUACGGCUA")
        weights, output = self_attention(X)
        self.assertEqual(weights.shape, (15, 15))
        self.assertTrue(np.allclose(weights.sum(axis=1), 1.0))

        # PyTorch cross-check
        t_weights, t_output = self_attention_torch(X)
        self.assertTrue(np.allclose(weights, t_weights))
        self.assertTrue(np.allclose(output, t_output))

        # Multi-head bonus check
        _, mh_out = multi_head_attention(X, num_heads=2)
        self.assertEqual(mh_out.shape, (15, EMBED_DIM))

    def test_fr_2_5_attention_heatmap_exists(self):
        heatmap_path = ROOT_DIR / "outputs" / "figures" / "attention_heatmap.png"
        self.assertTrue(heatmap_path.exists())
        with Image.open(heatmap_path) as img:
            self.assertGreater(img.size[0], 100)

    # --- Module 3: FR-3.1 Chunking & Overlap ---
    def test_fr_3_1_guideline_chunks_within_300_to_500_tokens_with_overlap(self):
        with open(ROOT_DIR / "data" / "mrna_safety_guidelines.txt", "r", encoding="utf-8") as f:
            raw_text = f.read()
        chunks = split_guidelines(raw_text)
        self.assertGreaterEqual(len(chunks), 3)
        for chunk in chunks:
            tok_count = approx_token_count(chunk)
            self.assertGreaterEqual(tok_count, 300, f"Chunk too small: {tok_count} tokens")
            self.assertLessEqual(tok_count, 500, f"Chunk too large: {tok_count} tokens")

        # Verify visible overlap between consecutive chunks
        for i in range(len(chunks) - 1):
            w1 = chunks[i].split()
            w2 = chunks[i + 1].split()
            shared = set(w1[-80:]) & set(w2[:80])
            self.assertGreater(len(shared), 10, f"No visible overlap between chunks {i} and {i+1}")

    # --- Module 4: FR-4.1 to FR-4.6 ---
    def test_fr_4_1_pydantic_schema_validation(self):
        with self.assertRaises(ValidationError):
            ClinicalSafetyReport(Eligible_For_Vaccine="invalid", Recommended_Dose_mg="bad")
        with self.assertRaises(ValidationError):
            ClinicalSafetyReport(
                Eligible_For_Vaccine=True,
                Recommended_Dose_mg=0.05,
                Reasoning_Steps=["Valid"],
                FDA_Safety_Warnings_Cited=["Section 2.1"],
                Extra_Unallowed_Field="boom",
            )

    def test_fr_4_2_prompt_grounding(self):
        prompt = build_user_prompt("Age 60", "High", 0.81, ["Doses above 100mcg require secondary clinician review."])
        self.assertIn("High (probability 0.81)", prompt)
        self.assertIn("Doses above 100mcg require secondary clinician review.", prompt)

    def test_fr_4_3_retry_once_succeeds_and_fails_cleanly(self):
        # Case 1: Malformed try 1 -> valid try 2 (exactly 1 retry)
        calls = {"count": 0}

        def flaky_then_valid(sys_p, usr_p):
            calls["count"] += 1
            if calls["count"] == 1:
                return "NOT VALID JSON"
            return json.dumps({
                "Eligible_For_Vaccine": True,
                "Recommended_Dose_mg": 0.05,
                "Reasoning_Steps": ["Low risk and within adult dosing range."],
                "FDA_Safety_Warnings_Cited": ["Standard adult range 25 to 100 micrograms."],
                "Disclaimer": "Student engineering project output — not real clinical guidance.",
            })

        report, elapsed, attempts = generate_report(
            risk_label="Low",
            risk_probability=0.22,
            guideline_chunks=["Primary-series doses commonly fall between 25 and 100 micrograms."],
            patient_summary="Age 32, candidate dose 50 mcg",
            candidate_dose_mcg=50.0,
            llm_callable=flaky_then_valid,
        )
        self.assertEqual(calls["count"], 2)
        self.assertEqual(attempts, 2)
        self.assertTrue(report.Eligible_For_Vaccine)

        # Case 2: Malformed on both tries -> stops after exactly 2 calls and raises ValueError
        fail_calls = {"count": 0}

        def always_malformed(sys_p, usr_p):
            fail_calls["count"] += 1
            return "{broken json"

        with self.assertRaises(ValueError):
            generate_report(
                risk_label="Low",
                risk_probability=0.22,
                guideline_chunks=["Standard adult range 25 to 100 micrograms."],
                patient_summary="Age 32",
                candidate_dose_mcg=50.0,
                llm_callable=always_malformed,
            )
        self.assertEqual(fail_calls["count"], 2)

    def test_fr_4_4_and_4_5_dose_guardrail_and_five_disclaimers(self):
        self.assertAlmostEqual(extract_max_safe_dose_mg(["Doses above 100mcg require review."]), 0.1)
        self.assertAlmostEqual(extract_max_safe_dose_mg(["Maximum safe dose of 50 mcg for booster."]), 0.05)

        def over_dose_llm(sys_p, usr_p):
            return json.dumps({
                "Eligible_For_Vaccine": True,
                "Recommended_Dose_mg": 0.15,
                "Reasoning_Steps": ["Candidate dose 150 mcg."],
                "FDA_Safety_Warnings_Cited": ["Doses above 100 micrograms require secondary clinician review."],
                "Disclaimer": "",
            })

        for dose in [110.0, 120.0, 130.0, 140.0, 150.0]:
            report, _, _ = generate_report(
                risk_label="Low",
                risk_probability=0.28,
                guideline_chunks=["Doses above 100mcg are considered high-reactogenicity doses."],
                patient_summary=f"Age 45, candidate dose {dose} mcg",
                candidate_dose_mcg=dose,
                llm_callable=over_dose_llm,
            )
            self.assertFalse(report.Eligible_For_Vaccine)
            self.assertLessEqual(report.Recommended_Dose_mg, 0.1)
            self.assertTrue(len(report.Disclaimer) >= 10)

    def test_fr_4_6_matching_json_and_md_files(self):
        self.assertTrue((ROOT_DIR / "outputs" / "reports" / "sample_report.json").exists())
        self.assertTrue((ROOT_DIR / "outputs" / "reports" / "sample_report.md").exists())

    # --- Module 5: FR-5.1 to FR-5.3 ---
    def test_fr_5_1_to_5_3_dashboard_dynamic_and_dpi(self):
        dash_path = ROOT_DIR / "outputs" / "figures" / "dashboard.png"
        self.assertTrue(dash_path.exists())
        with Image.open(dash_path) as img:
            dpi = img.info.get("dpi", (0, 0))[0]
            self.assertGreaterEqual(dpi, 150)

        # FR-5.2: Confirm changing underlying artifact changes generated dashboard pixels
        with tempfile.TemporaryDirectory() as tmp_out:
            tmp_out = Path(tmp_out)
            (tmp_out / "figures").mkdir()
            shutil.copy(ROOT_DIR / "outputs" / "roc_data.json", tmp_out / "roc_data.json")
            shutil.copy(ROOT_DIR / "outputs" / "pipeline_latencies.json", tmp_out / "pipeline_latencies.json")
            shutil.copy(ROOT_DIR / "outputs" / "attention_data.npz", tmp_out / "attention_data.npz")

            run_module_5(out_dir=tmp_out)
            with Image.open(tmp_out / "figures" / "dashboard.png") as img1:
                arr1 = np.array(img1)

            # Mutate attention_data.npz to a different sequence & weights
            new_seq = "AUGCAUGC"
            new_w, _ = self_attention(encode_sequence(new_seq), seed=99)
            np.savez(tmp_out / "attention_data.npz", weights=new_w, sequence=np.array(new_seq))

            run_module_5(out_dir=tmp_out)
            with Image.open(tmp_out / "figures" / "dashboard.png") as img2:
                arr2 = np.array(img2)

            self.assertFalse(np.array_equal(arr1, arr2), "Dashboard did not update after artifact change!")



    # --- Optional Bonus Features ---
    def test_bonus_explainability_risk_bands_and_rule_override(self):
        from explainability import (
            map_risk_band,
            explain_patient_prediction,
            simulate_dose_curve,
            append_audit_log,
        )

        self.assertEqual(map_risk_band(0.20), "Low")
        self.assertEqual(map_risk_band(0.50), "Moderate")
        self.assertEqual(map_risk_band(0.80), "High")

        # Young healthy patient with excessive dose (130 mcg): check rule flag fires
        patient = {
            "Age": 24,
            "Biomarker_Level": 2.0,
            "Pre_Existing_Conditions": 0,
            "Vaccine_Dose_mcg": 130.0,
            "Prior_Reaction_History": "None",
        }
        exp = explain_patient_prediction(patient, out_dir=ROOT_DIR / "outputs")
        self.assertIn(exp["risk_band"], {"Low", "Moderate", "High"})
        self.assertEqual(len(exp["contributions"]), 5)
        self.assertTrue(exp["requires_secondary_review"])
        self.assertTrue(any("100 mcg" in f for f in exp["rule_flags"]))

        # What-If dose curve sweep
        doses, probs = simulate_dose_curve(patient, out_dir=ROOT_DIR / "outputs")
        self.assertEqual(doses[0], 25)
        self.assertEqual(doses[-1], 150)
        self.assertEqual(len(doses), len(probs))
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

        # Audit log append test in temp directory
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = append_audit_log(
                patient,
                exp,
                {"Eligible_For_Vaccine": False, "Recommended_Dose_mg": 0.0, "Disclaimer": "Student project"},
                out_dir=tmp_dir,
            )
            self.assertTrue(log_path.exists())
            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn("timestamp_utc", json.loads(lines[0]))

    def test_bonus_positional_encoding_breaks_repeating_bands(self):
        from attention import sinusoidal_positional_encoding
        seq = "ACGUACGU"
        X = encode_sequence(seq)
        w_plain, _ = self_attention(X)
        # Without positional encoding, position 0 ('A') and position 4 ('A') have identical attention rows
        self.assertTrue(np.allclose(w_plain[0], w_plain[4]))

        X_pos = X + 0.5 * sinusoidal_positional_encoding(len(seq), X.shape[1])
        w_pos, _ = self_attention(X_pos)
        self.assertTrue(np.allclose(w_pos.sum(axis=1), 1.0))
        self.assertFalse(np.allclose(w_pos[0], w_pos[4]))
        self.assertTrue((ROOT_DIR / "outputs" / "figures" / "attention_pos_comparison.png").exists())

    def test_bonus_streamlit_app_syntax_valid(self):
        import ast
        app_src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
        ast.parse(app_src)

if __name__ == "__main__":
    unittest.main(verbosity=2)
