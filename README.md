# Moderna mRNA Vaccine Clinical Safety & Dosage Intelligence Platform (mRNA-VIP)

![Python](https://img.shields.io/badge/Python-3.10%2B-111111?style=flat-square)
![Stack](https://img.shields.io/badge/Stack-Scikit--learn%20%7C%20PyTorch%20%7C%20LangChain%20%7C%20ChromaDB%20%7C%20Pydantic-111111?style=flat-square)
![Tests](https://img.shields.io/badge/PRD%20Tests-17%2F17%20Passing-111111?style=flat-square)
![Scope](https://img.shields.io/badge/Scope-Educational%20Prototype-555555?style=flat-square)

An end-to-end applied AI clinical decision-support prototype modeled after Moderna's mRNA workflow. The platform connects **classical tabular Machine Learning**, **from-scratch Transformer Self-Attention (NumPy + PyTorch)**, **Retrieval-Augmented Generation (LangChain + ChromaDB + Sentence-Transformers)**, and **Pydantic-validated LLM safety reporting** inside a single reproducible pipeline, accompanied by an optional monochrome **Streamlit** dashboard.

> **Scope & Safety Disclaimer:** This is an individual student engineering project built on synthetic patient records and educational reference guidelines. None of its predictions, risk scores, or generated reports are intended for real medical or clinical decision-making.

---

## Table of Contents

1. [Project Overview & Pipeline Architecture](#1-project-overview--pipeline-architecture)
2. [Key Results & Visual Preview](#2-key-results--visual-preview)
3. [Repository Structure](#3-repository-structure)
4. [PRD Functional Requirements Compliance (`FR-1.1` – `FR-5.3`)](#4-prd-functional-requirements-compliance-fr-11--fr-53)
5. [Quickstart & Environment Setup](#5-quickstart--environment-setup)
6. [Reproducing Every Module (Weeks 1–4)](#6-reproducing-every-module-weeks-14)
7. [Interactive Web Dashboard & Bonus Features](#7-interactive-web-dashboard--bonus-features)
8. [Running Automated Verification Tests](#8-running-automated-verification-tests)
9. [Project Report & Documentation](#9-project-report--documentation)

---

## 1. Project Overview & Pipeline Architecture

Rather than treating predictive ML, deep learning math, and generative AI as isolated exercises, each stage persists real artifacts under `outputs/` that feed directly into downstream modules and the final 3-panel dashboard:

```text
  data/patient_records.csv (500 rows)      data/mrna_safety_guidelines.txt (4 sections)
                  │                                             │
                  ▼                                             │
  ┌───────────────────────────────────────┐                     │
  │ Module 1: Data Cleaning & ML Risk     │                     │
  │ (data_pipeline.py, risk_model.py)     │                     │
  │ • Schema check, median/mode impute    │                     │
  │ • Train-only StandardScaler + 80/20   │                     │
  │ • LR vs. RF comparison -> risk_model  │                     │
  └───────────────────────────────────────┘                     │
                  │                                             │
                  ▼                                             ▼
  ┌───────────────────────────────────────┐   ┌───────────────────────────────────────┐
  │ Module 2: Self-Attention Engine       │   │ Module 3: Regulatory RAG Index        │
  │ (attention.py — NumPy & PyTorch)      │   │ (rag_index.py — ChromaDB + MiniLM)    │
  │ • A/C/G/U validation & embeddings     │   │ • 300–500 token chunks (~50 overlap)  │
  │ • Scaled dot-product + 2-head bonus   │   │ • Persistent local vector store       │
  │ • Softmax check + heatmap             │   │ • Top-k retrieval + latency logging   │
  └───────────────────────────────────────┘   └───────────────────────────────────────┘
                  │                                             │
                  └──────────────────────┬──────────────────────┘
                                         ▼
                  ┌───────────────────────────────────────┐
                  │ Module 4: Structured Report Generator │
                  │ (schemas.py, report_generator.py)     │
                  │ • Grounded strictly in Mod 1 + Mod 3  │
                  │ • 5-field Pydantic schema + 1 retry   │
                  │ • Max-dose guardrail + disclaimer     │
                  │ • Matching .json and .md outputs      │
                  └───────────────────────────────────────┘
                                         │
                                         ▼
                  ┌───────────────────────────────────────┐
                  │ Module 5: Multi-Panel Dashboard       │
                  │ (dashboard.py — 150 DPI)              │
                  │ • ROC Curve | Attention | Latencies   │
                  └───────────────────────────────────────┘
```

---

## 2. Key Results & Visual Preview

### Final 3-Panel Pipeline Dashboard (`outputs/figures/dashboard.png`, 150 DPI)

![Final 3-Panel Pipeline Dashboard](outputs/figures/dashboard.png)

### Module 1 — Classifier Benchmark (Held-Out 20% Test Set, `n = 100`)

| Model | Accuracy | Precision (Class 1) | Recall (Class 1) | Test F1 | ROC AUC | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.70** | **0.70** | **0.67** | **0.6875** | **0.7519** | **Yes (`outputs/risk_model.joblib`)** |
| Random Forest (200 trees) | 0.65 | 0.65 | 0.61 | 0.6316 | 0.7157 | No |

* **Data cleaning catch:** `Prior_Reaction_History` uses the literal string `"None"` for 291 valid records. Reading with `keep_default_na=False` preserves those rows and isolates the true missing counts: **20** missing `Biomarker_Level` (4.0%, imputed with median `4.82`) and **17** missing `Prior_Reaction_History` (3.4%, imputed with mode `"None"`).
* **Why Logistic Regression won:** On 500 noisy records with 5 mostly monotonic risk features, Random Forest slightly overfit training noise whereas Logistic Regression generalized more reliably across both F1 and ROC AUC.

| Selected Confusion Matrix | mRNA Self-Attention Heatmap |
| :---: | :---: |
| ![Confusion Matrix](outputs/figures/confusion_matrix.png) | ![Self-Attention Heatmap](outputs/figures/attention_heatmap.png) |

---

## 3. Repository Structure

```text
mrna-vip/
├── data/
│   ├── patient_records.csv                        # Provided 500-row dataset (untouched)
│   ├── mrna_safety_guidelines.txt                 # Provided 4-section regulatory guide
│   └── patient_records_clean.csv                  # Cleaned dataset (0 missing values)
├── notebooks/
│   ├── 01_data_eda.ipynb                          # Week 1 EDA (executed with 3 plots)
│   └── 02_attention_math.ipynb                    # Week 2 Q/K/V math + PyTorch check
├── src/
│   ├── data_pipeline.py                           # Schema check, imputation, scaling (FR-1.1–1.3)
│   ├── risk_model.py                              # Stratified split, LR vs RF, joblib (FR-1.4–1.7)
│   ├── attention.py                               # NumPy/PyTorch self-attention + bonus (FR-2.1–2.5)
│   ├── rag_index.py                               # ChromaDB + all-MiniLM-L6-v2 RAG (FR-3.1–3.5)
│   ├── schemas.py                                 # Strict 5-field Pydantic schema (FR-4.1, FR-4.5)
│   ├── report_generator.py                        # Grounded LLM report + guardrails (FR-4.2–4.6)
│   ├── dashboard.py                               # 3-panel 150 DPI summary figure (FR-5.1–5.3)
│   └── explainability.py                          # Bonus: 3-band risk, rule overrides, What-If & audit log
├── outputs/
│   ├── figures/                                   # EDA plots, confusion matrices, heatmaps, dashboard.png
│   ├── reports/                                   # model_comparison.txt, rag_eval.md, sample_report.json/.md
│   ├── risk_model.joblib                          # Serialized Logistic Regression classifier
│   ├── preprocessor.joblib                        # Saved StandardScaler & LabelEncoder
│   ├── roc_data.json                              # Module 1 test scores for dashboard Panel A
│   ├── attention_data.npz                         # Module 2 weights for dashboard Panel B
│   └── pipeline_latencies.json                    # Module 3 & 4 timings for dashboard Panel C
├── tests/
│   └── test_pipeline.py                           # 17 automated unit tests covering FR-1.1–FR-5.3 + bonuses
├── app.py                                         # Bonus: minimal monochrome Streamlit web dashboard
├── PORTFOLIO_REPORT.md                            # Complete 9-section portfolio project report
├── requirements.txt                               # Pinned dependencies
├── .env.example                                   # Environment variable template (copy to .env)
├── .gitignore                                     # Excludes .env, venv, __pycache__, chroma_store
└── README.md                                      # Project documentation
```

---

## 4. PRD Functional Requirements Compliance (`FR-1.1` – `FR-5.3`)

| Module | Requirement IDs | Implementation | Status |
| :--- | :---: | :--- | :---: |
| **1. Data & ML Classifier** | `FR-1.1` – `FR-1.7` | Named column validation, median/mode imputation, train-only `StandardScaler`, deterministic stratified 80/20 split, LR & RF training, saved confusion matrices & classification reports, best-F1 `joblib` serialization | Verified |
| **2. Self-Attention Engine** | `FR-2.1` – `FR-2.5` | Strict `{A, C, G, U}` validation (`len <= 50`), Q/K/V scaled dot-product attention in NumPy + PyTorch cross-check, softmax row-sum assertion (`1.0`), labeled heatmap + 2-head & positional-encoding bonuses | Verified |
| **3. RAG Retrieval Index** | `FR-3.1` – `FR-3.5` | 300–500 token overlapping chunks (`355`, `368`, `332` tokens in the live local run), `all-MiniLM-L6-v2` embeddings, persistent ChromaDB store with count check & reload, top-k (`k=3`) search + latency logging across 5 queries | Verified |
| **4. Structured LLM Report** | `FR-4.1` – `FR-4.6` | Strict 5-field `ClinicalSafetyReport` Pydantic schema (`extra="forbid"`), Module 1 + Module 3 grounding, all 4 safety constraints, exact 1-retry validation loop, max-dose (`100 mcg = 0.10 mg`) eligibility rejection, mandatory disclaimer, `.json` & `.md` export | Verified |
| **5. Multi-Panel Dashboard** | `FR-5.1` – `FR-5.3` | 3-panel `outputs/figures/dashboard.png` (ROC curve, attention heatmap, RAG vs. LLM latency) built dynamically from saved module outputs at `150 DPI` | Verified |

---

## 5. Quickstart & Environment Setup

### Prerequisites
* **Python 3.10 – 3.12** (recommended for prebuilt `torch` / `chromadb` wheels)
* A Google Gemini API key for live Week 4 report generation (`LLM_PROVIDER=gemini`, main provider); Inception Labs Mercury (`LLM_PROVIDER=inception`) is kept only as an optional legacy alternative shutting down after December 28, 2026

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Guhanavish/Moderna-mRNA-Vaccine-Clinical-Safety-Dosage-Intelligence-Platform.git
cd Moderna-mRNA-Vaccine-Clinical-Safety-Dosage-Intelligence-Platform

# 2. Create and activate a virtual environment
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# 3. Install pinned dependencies
pip install -r requirements.txt
```

### Configure `.env` (Never Commit Secrets)

Copy `.env.example` to `.env` in the repository root and configure your preferred LLM backend:

```env
# Option 1 (main provider): Google Gemini API via native generateContent REST
# (x-goog-api-key header; Google auth keys are supported)
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-gemini-api-key-here
GEMINI_MODEL=gemini-3.5-flash

# Option 2 (optional legacy alternative): Inception Labs Mercury API
# (shutting down after December 28, 2026)
# LLM_PROVIDER=inception
# INCEPTION_API_KEY=your-inception-api-key-here
# INCEPTION_MODEL=mercury-3
# INCEPTION_BASE_URL=https://api.inceptionlabs.ai/v1
```

---

## 6. Reproducing Every Module (Weeks 1–4)

Run each module in order from the repository root:

```bash
# Week 1: Clean patient_records.csv, save EDA plots, train & compare LR vs RF, export best model
python src/risk_model.py

# Week 2: Compute NumPy & PyTorch mRNA self-attention, save heatmap & positional comparison
python src/attention.py

# Week 3: Chunk safety guidelines (300–500 tokens), build ChromaDB index, run 5 test queries
python src/rag_index.py

# Week 4: Score sample patient, retrieve guidelines, generate validated JSON & Markdown report
python src/report_generator.py
# (Or run offline smoke mode without a live API key / ChromaDB server:)
python src/report_generator.py --offline

# Week 4 Dashboard: Regenerate 3-panel outputs/figures/dashboard.png (150 DPI)
python src/dashboard.py
```

---

## 7. Interactive Web Dashboard & Bonus Features

All compulsory PRD scripts stay clean and untouched for rubric grading. Four optional extensions are layered on top:

| Bonus Feature | File(s) | What It Adds |
| :--- | :--- | :--- |
| **Monochrome Web Dashboard** | `app.py` | Interactive Streamlit UI with sliders for Age, Biomarker, Conditions, Dose, and Prior Reaction; live JSON report download; interactive mRNA attention explorer |
| **3-Band Risk & Rule Override** | `src/explainability.py` | Maps probability into **Low (`<0.35`) / Moderate (`0.35–0.65`) / High (`>0.65`)** and flags **Rule-vs-ML Overrides** when clinical guidelines still require secondary clinician review |
| **Feature Contributions & What-If Simulator** | `src/explainability.py`, `app.py` | Per-patient Logistic Regression log-odds breakdown, 25–150 mcg dose risk sweep across the `100 mcg` threshold, and timestamped JSONL audit trail (`outputs/reports/audit_log.jsonl`) |
| **Positional Encoding Comparison** | `src/attention.py`, `src/report_generator.py` | Side-by-side heatmap (`outputs/figures/attention_pos_comparison.png`) proving how sinusoidal positional encodings break repeating base bands, plus Gemini-powered (native REST) safety report generation with `--offline` smoke mode |

Launch the interactive web app locally:

```bash
streamlit run app.py
```

---

## 8. Running Automated Verification Tests

Run the 17-test `unittest` suite validating `FR-1.1` through `FR-5.3` and all bonus modules:

```bash
python -m unittest discover -s tests -v
```

---

## 9. Project Report & Documentation

* **Full Portfolio Write-Up:** See [`PORTFOLIO_REPORT.md`](PORTFOLIO_REPORT.md) for all 9 PRD-required report sections (Executive Summary, Architecture, Module 1–4 Results & Annotations, Dashboard, Limitations & Future Work, and Reproduction Instructions).
* **Interactive Notebooks:** Open [`notebooks/01_data_eda.ipynb`](notebooks/01_data_eda.ipynb) and [`notebooks/02_attention_math.ipynb`](notebooks/02_attention_math.ipynb) directly on GitHub to view executed code cells and rendered figures.
* **RAG Evaluation Log:** See [`outputs/reports/rag_eval.md`](outputs/reports/rag_eval.md) for the 5-query evaluation table, chunking rationale, and failure-case analysis.
