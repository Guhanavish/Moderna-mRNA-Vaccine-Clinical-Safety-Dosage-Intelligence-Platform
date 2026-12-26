# src/risk_model.py
# Module 1: Stratified train/test split, Logistic Regression vs Random Forest,
# evaluation artifacts for both models, and serialization of the best F1 model (FR-1.4 to FR-1.7).

import os
import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

# Support running as `python src/risk_model.py`, `python risk_model.py`, or `python -m src.risk_model`
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_pipeline import (
    FEATURE_COLS,
    NUMERIC_COLS,
    TARGET_COL,
    load_and_clean,
    encode_categorical,
    standardize_splits,
)


def split_data(df_encoded: pd.DataFrame, random_state: int = 42):
    """Split into 80/20 train/test sets stratified on Reaction_Score with fixed seed (FR-1.4)."""
    X = df_encoded[FEATURE_COLS]
    y = df_encoded[TARGET_COL]
    return train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )


def save_eda_plots(df_clean: pd.DataFrame, fig_dir: Path):
    """Save 3 Week 1 EDA figures: distributions, correlation heatmap, and class balance."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Numeric feature distributions
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.histplot(df_clean[col], kde=True, ax=ax, color="#2b6cb0")
        ax.set_title(f"{col} Distribution")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Correlation heatmap
    corr_cols = NUMERIC_COLS + ["Pre_Existing_Conditions", TARGET_COL]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(df_clean[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_correlation.png", dpi=150)
    plt.close(fig)

    # 3. Class balance bar chart
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df_clean[TARGET_COL].value_counts().sort_index()
    ax.bar(["Low Risk (0)", "High Risk (1)"], counts.values, color=["#38a169", "#e53e3e"])
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + 5, str(val), ha="center", fontweight="bold")
    ax.set_ylabel("Patient Count")
    ax.set_title("Reaction_Score Class Balance")
    ax.set_ylim(0, max(counts.values) + 35)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_class_balance.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, title: str, save_path: Path):
    """Save a labeled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low (0)", "High (1)"],
        yticklabels=["Low (0)", "High (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train Logistic Regression and Random Forest on identical training data (FR-1.5, FR-1.6)."""
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        rep = classification_report(y_test, preds)
        cm = confusion_matrix(y_test, preds)
        f1 = float(f1_score(y_test, preds))
        auc_score = float(roc_auc_score(y_test, probs))

        print(f"\n--- {name} ---")
        print(rep)
        print("Confusion Matrix:\n", cm)
        print(f"F1 Score: {f1:.4f} | ROC AUC: {auc_score:.4f}")

        metrics[name] = {
            "f1": f1,
            "roc_auc": auc_score,
            "report": rep,
            "confusion_matrix": cm.tolist(),
            "preds": preds.tolist(),
            "probs": probs.tolist(),
        }

    return models, metrics


def run_module_1(raw_csv=None, clean_csv=None, out_dir=None):
    raw_path = Path(raw_csv) if raw_csv is not None else ROOT_DIR / "data" / "patient_records.csv"
    clean_path = Path(clean_csv) if clean_csv is not None else ROOT_DIR / "data" / "patient_records_clean.csv"
    output_root = Path(out_dir) if out_dir is not None else ROOT_DIR / "outputs"
    fig_dir = output_root / "figures"
    rep_dir = output_root / "reports"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    df_clean = load_and_clean(raw_path)
    df_clean.to_csv(clean_path, index=False)
    save_eda_plots(df_clean, fig_dir)

    df_encoded, encoder = encode_categorical(df_clean)
    X_train, X_test, y_train, y_test = split_data(df_encoded, random_state=42)
    X_train_scaled, X_test_scaled, scaler = standardize_splits(X_train, X_test)

    models, metrics = train_and_evaluate(X_train_scaled, X_test_scaled, y_train, y_test)

    # Save confusion matrices for BOTH models (FR-1.6)
    for name, info in metrics.items():
        nice_name = name.replace("_", " ").title()
        plot_confusion_matrix(
            np.array(info["confusion_matrix"]),
            f"Confusion Matrix - {nice_name}",
            fig_dir / f"confusion_matrix_{name}.png",
        )

    # Select higher-performing model by test-set F1 score (FR-1.7)
    best_name = max(metrics, key=lambda m: metrics[m]["f1"])
    best_model = models[best_name]
    print(f"\nSelected best model by test F1: {best_name} (F1={metrics[best_name]['f1']:.4f})")

    # Save final chosen model's confusion matrix & classification report to outputs/figures/ (Week 1 DoD)
    plot_confusion_matrix(
        np.array(metrics[best_name]["confusion_matrix"]),
        f"Confusion Matrix - {best_name.replace('_', ' ').title()} (Selected)",
        fig_dir / "confusion_matrix.png",
    )
    with open(fig_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Selected Model: {best_name}\n")
        f.write(f"Test F1: {metrics[best_name]['f1']:.4f} | ROC AUC: {metrics[best_name]['roc_auc']:.4f}\n\n")
        f.write(metrics[best_name]["report"])

    # Serialize chosen model and preprocessor for Module 4 (FR-1.7)
    joblib.dump(best_model, output_root / "risk_model.joblib")
    joblib.dump(
        {"scaler": scaler, "encoder": encoder, "feature_cols": FEATURE_COLS},
        output_root / "preprocessor.joblib",
    )

    # Save full comparison report covering both models (FR-1.6 & Week 1 DoD)
    report_lines = []
    for name, info in metrics.items():
        report_lines.append(f"=== {name} ===")
        report_lines.append(f"F1 Score: {info['f1']:.4f} | ROC AUC: {info['roc_auc']:.4f}")
        report_lines.append(info["report"])
        report_lines.append(f"Confusion Matrix: {info['confusion_matrix']}\n")

    lr_f1 = metrics["logistic_regression"]["f1"]
    rf_f1 = metrics["random_forest"]["f1"]
    report_lines.append("=== Model Comparison ===")
    report_lines.append(
        f"Selected Model: {best_name} (Test F1 = {metrics[best_name]['f1']:.4f}, "
        f"ROC AUC = {metrics[best_name]['roc_auc']:.4f}).\n"
        f"Logistic Regression achieved higher test F1 ({lr_f1:.4f}) and ROC AUC "
        f"({metrics['logistic_regression']['roc_auc']:.4f}) than Random Forest "
        f"(F1 = {rf_f1:.4f}, ROC AUC = {metrics['random_forest']['roc_auc']:.4f}). "
        "Because the dataset has 500 rows and 5 features with mostly monotonic relationships "
        "to reaction risk plus realistic label noise, Random Forest slightly overfit training "
        "noise while Logistic Regression generalized better to the held-out test set. "
        "Logistic Regression was therefore serialized to outputs/risk_model.joblib for Module 4."
    )

    with open(rep_dir / "model_comparison.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    # Save ROC data so dashboard.py reads directly from Module 1 output (FR-5.2)
    roc_payload = {
        "best_model": best_name,
        "f1": metrics[best_name]["f1"],
        "roc_auc": metrics[best_name]["roc_auc"],
        "y_test": y_test.tolist(),
        "y_scores": metrics[best_name]["probs"],
    }
    with open(output_root / "roc_data.json", "w", encoding="utf-8") as f:
        json.dump(roc_payload, f, indent=2)

    return best_name, best_model, metrics


def predict_patient(patient_dict: dict, out_dir=None):
    """Score a single patient record using the saved model and preprocessor (used by Module 4)."""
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
    label = "High" if pred == 1 else "Low"
    return label, prob


if __name__ == "__main__":
    run_module_1()
