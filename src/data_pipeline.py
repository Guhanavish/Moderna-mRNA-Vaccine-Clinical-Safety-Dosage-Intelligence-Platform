# src/data_pipeline.py
# Loads, validates, cleans, encodes, and scales patient_records.csv (FR-1.1 to FR-1.3).

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

ROOT_DIR = Path(__file__).resolve().parent.parent

REQUIRED_COLUMNS = [
    "Patient_ID",
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History",
    "Reaction_Score",
]

NUMERIC_COLS = ["Age", "Biomarker_Level", "Vaccine_Dose_mcg"]
CATEGORICAL_COL = "Prior_Reaction_History"
TARGET_COL = "Reaction_Score"
FEATURE_COLS = [
    "Age",
    "Biomarker_Level",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History",
    "Pre_Existing_Conditions",
]


def validate_columns(df: pd.DataFrame) -> None:
    """Validate that all 7 required columns exist; raise a named error if any are missing (FR-1.1)."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s) in dataset: {', '.join(missing_cols)}")


def load_and_clean(path=None) -> pd.DataFrame:
    """
    Load patient_records.csv, validate schema, and impute missing values (FR-1.1, FR-1.2).
    We pass keep_default_na=False so the literal category 'None' in Prior_Reaction_History
    is preserved rather than mistakenly treated as NaN.
    """
    csv_path = Path(path) if path is not None else ROOT_DIR / "data" / "patient_records.csv"
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=["", "NA", "NaN", "null"])
    validate_columns(df)

    # Ensure numeric columns have numeric dtypes
    for col in NUMERIC_COLS + ["Pre_Existing_Conditions", TARGET_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = df.isnull().sum()
    print("Missing values before cleaning:")
    print(missing_before)

    # Impute missing Biomarker_Level (and any other numeric nulls) with median.
    # Median is more robust than mean because biomarker values are right-skewed.
    for col in NUMERIC_COLS:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Impute missing Prior_Reaction_History with the column mode ('None').
    if df[CATEGORICAL_COL].isnull().any():
        mode_val = df[CATEGORICAL_COL].mode()[0]
        df[CATEGORICAL_COL] = df[CATEGORICAL_COL].fillna(mode_val)

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())
    return df


def encode_categorical(df: pd.DataFrame):
    """Encode Prior_Reaction_History into integer labels."""
    df_out = df.copy()
    encoder = LabelEncoder()
    df_out[CATEGORICAL_COL] = encoder.fit_transform(df_out[CATEGORICAL_COL])
    return df_out, encoder


def standardize_splits(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Standardize Age, Biomarker_Level, and Vaccine_Dose_mcg to mean ~ 0 and std ~ 1
    on the training set (FR-1.3). Fit strictly on X_train to avoid test-set leakage.
    """
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    scaler = StandardScaler()
    X_train_scaled[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test_scaled[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

    return X_train_scaled, X_test_scaled, scaler


if __name__ == "__main__":
    df_clean = load_and_clean()
    out_csv = ROOT_DIR / "data" / "patient_records_clean.csv"
    df_clean.to_csv(out_csv, index=False)
    print(f"\nSaved cleaned dataset to {out_csv}")
