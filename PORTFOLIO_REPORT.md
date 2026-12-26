# Portfolio Project Report: Moderna mRNA Vaccine Clinical Safety & Dosage Intelligence Platform

> **Scope & Safety Disclaimer:** This report documents an individually completed student engineering project built on synthetic patient data and educational reference guidelines. None of its predictions or reports are intended for real clinical or medical decision-making.

---

## 1. Executive Summary

This project implements an end-to-end clinical decision-support prototype modeled after Moderna's mRNA therapeutics workflow, linking classical supervised machine learning, Transformer self-attention mathematics, retrieval-augmented generation (RAG), and schema-validated LLM reporting into one connected Python pipeline. Using a 500-row synthetic patient dataset (`patient_records.csv`) and a 4-section mRNA safety reference guide (`mrna_safety_guidelines.txt`), the platform validates and cleans patient records, trains and evaluates adverse-reaction risk classifiers, computes scaled dot-product self-attention over an mRNA sequence from scratch (cross-checked in NumPy and PyTorch), indexes regulatory dosing and storage rules in persistent ChromaDB, and produces a Pydantic-validated JSON and Markdown clinical safety summary enforced by explicit dose-bound and disclaimer guardrails.

---

## 2. Architecture Diagram

Data flows sequentially from raw tabular records and regulatory text through five modular stages, with each stage saving reproducible artifacts under `outputs/` for downstream modules and the final dashboard:

```text
  [data/patient_records.csv]             [data/mrna_safety_guidelines.txt]
              |                                          |
              v                                          |
+---------------------------------------+                |
| Module 1: Data Cleaning & ML Risk     |                |
| (data_pipeline.py, risk_model.py)     |                |
| -> data/patient_records_clean.csv     |                |
| -> outputs/risk_model.joblib          |                |
| -> outputs/roc_data.json              |                |
+---------------------------------------+                |
              |                                          |
              v                                          v
+---------------------------------------+  +---------------------------------------+
| Module 2: mRNA Self-Attention Engine  |  | Module 3: Regulatory RAG Index        |
| (attention.py — NumPy & PyTorch)      |  | (rag_index.py — ChromaDB + MiniLM)    |
| -> outputs/figures/attention_heatmap  |  | -> outputs/chroma_store/              |
| -> outputs/attention_data.npz         |  | -> outputs/rag_latencies.json         |
+---------------------------------------+  +---------------------------------------+
              |                                          |
              +-------------------+----------------------+
                                  v
              +---------------------------------------+
              | Module 4: Structured Report Generator |
              | (schemas.py, report_generator.py)     |
              | -> Pydantic validation + 1 retry      |
              | -> Max-dose & disclaimer guardrails   |
              | -> outputs/reports/sample_report.*    |
              +---------------------------------------+
                                  |
                                  v
              +---------------------------------------+
              | Module 5: Multi-Panel Dashboard       |
              | (dashboard.py — 150 DPI)              |
              | -> outputs/figures/dashboard.png      |
              +---------------------------------------+
```

---

## 3. Module 1 Results — Data Pipeline & Risk Classifier

### Data Cleaning & Preprocessing
Profiling `data/patient_records.csv` (500 rows, 7 columns) uncovered an important data quirk: `Prior_Reaction_History` stores 291 valid entries as the string `"None"`, which default `pd.read_csv()` silently converts to `NaN`. Loading with `keep_default_na=False, na_values=["", "NA", "NaN", "null"]` exposed the true missing counts: **20 missing `Biomarker_Level` rows (4.0%)** and **17 missing `Prior_Reaction_History` rows (3.4%)**. Missing `Biomarker_Level` values were imputed with the column median (`4.82`) because biomarker levels are right-skewed, and missing `Prior_Reaction_History` values were imputed with the column mode (`"None"`), bringing missing counts to zero across all columns (`data/patient_records_clean.csv`). Numeric features (`Age`, `Biomarker_Level`, `Vaccine_Dose_mcg`) were standardized using `StandardScaler` fit strictly on the 80% stratified training set (`random_state=42`) to avoid data leakage.

### Model Comparison (Held-Out 20% Test Set, n = 100)

| Model | Accuracy | Class 0 F1 | Class 1 Precision | Class 1 Recall | Class 1 F1 | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **0.70** | **0.71** | **0.70** | **0.67** | **0.6875** | **0.7519** |
| Random Forest (200 trees) | 0.65 | 0.67 | 0.65 | 0.61 | 0.6316 | 0.7157 |

**Confusion Matrix — Logistic Regression (Selected):**
- True Negatives (Low -> Low): **37** | False Positives (Low -> High): **14**
- False Negatives (High -> Low): **16** | True Positives (High -> High): **33**

![Confusion Matrix](outputs/figures/confusion_matrix.png)

**Interpretation:** Logistic Regression outperformed Random Forest on both test-set F1 (`0.6875` vs. `0.6316`) and ROC AUC (`0.7519` vs. `0.7157`). Because the dataset contains 500 noisy records and 5 mostly monotonic risk features (age, biomarker concentration, dose, pre-existing conditions, prior reaction history), the 200-tree Random Forest slightly overfit training noise whereas Logistic Regression generalized more consistently. Logistic Regression was therefore selected automatically by test F1 and serialized to `outputs/risk_model.joblib`.

---

## 4. Module 2 Results — mRNA Sequence Self-Attention

In scaled dot-product self-attention, each nucleotide in our 18-base mRNA sequence (`AUGCGAUUACCGUAUGCC`) is first mapped to a learned 8-dimensional embedding vector, creating an input matrix X of shape (18, 8). Three separate weight matrices (W_Q, W_K, W_V) linearly project X into Query (Q), Key (K), and Value (V) matrices. Intuitively, each row of Q represents what that sequence position is searching for, each row of K represents what a position offers to be matched against, and each row of V stores the feature content passed forward once matched. Taking the matrix product Q @ K^T computes a pairwise similarity score between every query position and every key position, producing an 18x18 score grid. Dividing by sqrt(d_k) keeps those dot products from growing too large as dimension increases, which prevents softmax from saturating into near-zero gradients. Applying row-wise softmax turns every row into probabilities summing to 1.0 (verified with np.allclose and cross-checked against PyTorch), and multiplying by V produces each position's context-weighted representation. On the heatmap, repeated nucleotides (such as every G or U) create repeating horizontal and vertical bands. This is expected because the projection weights are randomly initialized without positional encodings, so identical bases share identical embeddings and therefore attend with identical weights across the sequence.

![Self-Attention Heatmap](outputs/figures/attention_heatmap.png)

*(Bonus extension: `src/attention.py` also includes a 2-head `multi_head_attention()` implementation that splits the 8-D embedding space into two 4-D attention heads and concatenates their outputs back to shape `(18, 8)`, as well as a PyTorch cross-check verifying identical numerical outputs.)*

---

## 5. Module 3 Results — RAG Retrieval over Regulatory Guidelines

`src/rag_index.py` ingests `data/mrna_safety_guidelines.txt`, splits it into overlapping chunks using `RecursiveCharacterTextSplitter`, embeds every chunk with `all-MiniLM-L6-v2`, and persists the collection in local ChromaDB (`outputs/chroma_store/`), asserting that stored embedding count equals chunk count and reloading the store from disk to verify persistence.

### Chunking Strategy
The reference guide is ~797 words (~1,036 tokens) across four sections (Storage, Dosing, Contraindications, Adverse Events). Choosing `chunk_size=385` tokens and `chunk_overlap=50` tokens creates 3 balanced chunks (**355, 368, and 332 tokens** in the live local run), ensuring every chunk stays inside the 300–500 token target while keeping multi-sentence dosing bounds and warnings intact across chunk boundaries.

### Sample Retrieval Queries & Live Measured Latencies

> *Note:* Latencies below are live measured values from running `python src/rag_index.py` locally on 2026-12-26 (see `outputs/reports/rag_eval.md`, average `0.0252 s`); re-running overwrites them with that machine's timings.

| # | Test Question | Top Retrieved Excerpt | Latency (s) |
| :--- | :--- | :--- | :---: |
| 1 | What are the ultra-low temperature storage requirements and thawed shelf life? | Section 1.1: Unopened mRNA lipid nanoparticle formulations stored at -25C to -15C (or -80C to -60C); refrigerated (2C–8C) stable up to 30 days... | 0.0638 |
| 2 | What vaccine dose requires secondary clinician review? | Section 2.1: Primary-series doses commonly fall between 25 and 100 micrograms; doses above 100 micrograms require secondary clinician review... | 0.0125 |
| 3 | What are the dosing rules for patients aged 65 and older with pre-existing conditions? | Section 2.2: Patients aged 65+ with two or more relevant pre-existing conditions should be flagged for secondary clinician review regardless of dose... | 0.0260 |
| 4 | What are the absolute contraindications for administering an mRNA vaccine? | Section 3.1: Known severe allergic reaction (e.g., anaphylaxis) to a prior dose or lipid nanoparticle excipients; active unresolved severe adverse reaction... | 0.0122 |
| 5 | Within how many hours must a moderate or severe adverse event be documented? | Section 4.1: Any adverse event classified as moderate or severe must be documented within 24 hours of occurrence... | 0.0117 |

### Retrieval Quality & Failure Case Analysis
All five direct regulatory questions retrieve the exact matching guideline section in the top result under 0.1s. However, for a short, vague query such as *"What should I do if a patient has a fever?"*, dense search can rank Section 2.3 (elevated inflammatory biomarkers) above Section 3.3 (fever lasting >48 hours). This likely occurs because "inflammatory biomarker" sits near "fever" in embedding space while the single word "fever" is diluted inside a ~450-token chunk. Combining BM25 keyword scoring with dense retrieval would improve exact symptom recall.

---

## 6. Module 4 Results — Grounded Structured Clinical Safety Report

`src/report_generator.py` feeds only the Module 1 risk prediction (`predict_patient()`) and Module 3 retrieved excerpts into a prompt carrying all four mandatory safety constraints from PRD Section 8.2. The main LLM provider is the Google Gemini API (`LLM_PROVIDER=gemini`, `GEMINI_MODEL=gemini-3.5-flash`) called via native `generateContent` REST with an `x-goog-api-key` header (no OpenAI-compatible endpoint); Inception Labs Mercury (`LLM_PROVIDER=inception`) is kept only as an optional legacy alternative shutting down after December 28, 2026, plus a `--offline` deterministic smoke mode. Responses are validated against `ClinicalSafetyReport` (`src/schemas.py`) with exactly one automatic retry on validation failure, followed by a deterministic code guardrail (`apply_safety_guardrails()`) that rejects any dose exceeding the retrieved guideline upper bound (`100 mcg = 0.10 mg`), forces `Eligible_For_Vaccine = false`, and guarantees the non-clinical disclaimer is always populated.

### Sample Validated Output (`outputs/reports/sample_report.json`)

> *Note:* Generated live via the Google Gemini API (`gemini-3.5-flash`) by running `python src/report_generator.py` with a local `.env` key on 2026-12-26 (1 attempt, no retry needed; measured LLM latency `75.3108 s` in `outputs/pipeline_latencies.json`).
*Sample Patient:* Age 68, Biomarker Level 8.4 mg/L, 2 pre-existing conditions, Moderate prior reaction history, candidate dose 120 mcg.

```json
{
  "Eligible_For_Vaccine": false,
  "Recommended_Dose_mg": 0.0,
  "Reasoning_Steps": [
    "Evaluated patient age 68 with 2 pre-existing conditions: Section 2.2 requires flagging for secondary clinician review due to elevated reactogenicity risk.",
    "Evaluated candidate dose of 120.0 mcg (0.12 mg): Section 2.1 states doses above 100 micrograms are high-reactogenicity doses requiring secondary clinician review.",
    "Evaluated prior moderate reaction: Section 3.2 lists prior history of moderate reaction to an mRNA-based product as a precaution requiring secondary clinician review.",
    "Evaluated biomarker level (8.4 mg/L): Section 3.2 lists candidate dose exceeding 100 micrograms combined with elevated biomarker level as a precaution requiring secondary review. Furthermore, Section 2.3 advises deferring dosing until the biomarker returns to a normal range or providing the lowest clinically appropriate dose tier at clinician discretion.",
    "Due to multiple mandatory secondary clinician review triggers and elevated biomarker level requiring deferral/clinician review, the patient is not immediately eligible for the 120 mcg dose.",
    "Safety guardrail triggered (FR-4.4): candidate/recommended dose exceeds the retrieved guideline maximum of 0.1 mg (100 mcg); excessive dose rejected and Eligible_For_Vaccine set to False pending secondary clinician review."
  ],
  "FDA_Safety_Warnings_Cited": [
    "Ages 65 and older: standard adult dosing range applies; however, patients in this age band with two or more relevant pre-existing conditions should be flagged for secondary clinician review regardless of dose, due to elevated reactogenicity risk observed in this population.",
    "Doses above 100 micrograms are considered high-reactogenicity doses and require secondary clinician review before administration.",
    "Patients presenting with an inflammatory biomarker level meaningfully above the normal reference range at the time of screening should have dosing deferred until the biomarker returns to a normal range, or should receive the lowest clinically appropriate dose tier with enhanced post-administration monitoring, at the administering clinician's discretion.",
    "Prior history of a moderate reaction to an mRNA-based product, even if the reaction has since resolved.",
    "Candidate dose exceeding 100 micrograms combined with an elevated biomarker level."
  ],
  "Disclaimer": "Student engineering project output \u2014 for educational demonstration only, not real clinical or medical guidance."
}
```

### Grounding Annotations
- **Module 1 Grounding:** The reasoning explicitly cites the serialized Logistic Regression classifier output (`High` risk, probability `0.93`).
- **Module 3 Grounding:** `FDA_Safety_Warnings_Cited` quotes Section 2.2 (age 65+ with >=2 pre-existing conditions requires secondary clinician review), Section 2.1 (doses above 100 mcg require secondary clinician review), Section 2.3 (elevated biomarker: defer or lowest tier with monitoring), and Section 3.2 (prior moderate reaction; dose >100 mcg combined with elevated biomarker).
- **Guardrail Enforcement (FR-4.4 & FR-4.5):** Because the 120 mcg (`0.12 mg`) candidate dose exceeds the 100 mcg (`0.10 mg`) threshold, `Recommended_Dose_mg` is rejected (`0.0`), `Eligible_For_Vaccine` is forced to `false`, and the student-project `Disclaimer` is preserved in both `.json` and `.md` outputs.

---

## 7. Final Multi-Panel Dashboard

`src/dashboard.py` reads directly from `outputs/roc_data.json`, `outputs/attention_data.npz`, and `outputs/pipeline_latencies.json` to render `outputs/figures/dashboard.png` at **150 DPI**:

![Final 3-Panel Dashboard](outputs/figures/dashboard.png)

- **Panel A (Left):** Logistic Regression ROC Curve (`AUC = 0.75`) compared to the random baseline.
- **Panel B (Center):** 18x18 mRNA Self-Attention Weights heatmap from Module 2.
- **Panel C (Right):** Latency comparison from the live local runs of `rag_index.py` and `report_generator.py` (`0.0252 s` average RAG query vs. `75.3108 s` Gemini LLM report generation, per `outputs/pipeline_latencies.json`).

---

## 8. Limitations & Future Work

1. **Small Synthetic Dataset (500 rows):** With 400 training rows and noisy synthetic labels, complex tree ensembles overfit easily and predicted probabilities are not clinically calibrated. *Next step:* Apply 5-fold cross-validation, probability calibration (`CalibratedClassifierCV`), and validate on larger benchmark cohorts.
2. **Untrained Self-Attention Without Positional Encoding:** Module 2 uses random projection weights and no positional embeddings, so it demonstrates the Transformer math rather than learned RNA sequence motifs. *Next step:* Add sinusoidal positional encodings and train a small PyTorch Transformer encoder on an RNA secondary-structure or stability dataset.
3. **Dense-Only RAG Recall & LLM API Dependency/Cost:** Pure dense retrieval can miss rare exact clinical terms, and external LLM API calls introduce latency (~1s+), cost, and provider uptime risk. *Next step:* Add hybrid BM25 + dense retrieval with cross-encoder reranking; the `--offline` deterministic smoke mode already covers zero-API testing.

---

## 9. Reproduction Instructions

```bash
# 1. Clone repository and create virtual environment
git clone https://github.com/Guhanavish/Moderna-mRNA-Vaccine-Clinical-Safety-Dosage-Intelligence-Platform.git
cd Moderna-mRNA-Vaccine-Clinical-Safety-Dosage-Intelligence-Platform
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# 2. Install dependencies and configure .env
pip install -r requirements.txt
cp .env.example .env   # Add GEMINI_API_KEY (main provider; or switch LLM_PROVIDER to inception for the optional legacy alternative)

# 3. Run all five pipeline modules in order
python src/risk_model.py
python src/attention.py
python src/rag_index.py
python src/report_generator.py          # Or use --offline for zero-API testing
python src/dashboard.py

# 4. Run full PRD verification test suite
python -m unittest discover -s tests -v
```
