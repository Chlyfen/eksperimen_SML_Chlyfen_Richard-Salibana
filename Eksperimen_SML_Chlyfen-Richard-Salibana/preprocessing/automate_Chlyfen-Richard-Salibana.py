"""
automate_Chlyfen-Richard-Salibana.py

Fungsi otomatisasi preprocessing untuk dataset Telco Customer Churn (Kaggle).
File ini adalah hasil konversi dari notebook eksperimen
`Eksperimen_Chlyfen-Richard-Salibana.ipynb`.

Cara pakai (CLI):
    python automate_Chlyfen-Richard-Salibana.py \
        --input ../telco_churn_raw/WA_Fn-UseC_-Telco-Customer-Churn.csv \
        --output ../telco_churn_raw/telco_churn_preprocessed.csv

Atau import sebagai modul:
    from automate_Chlyfen-Richard-Salibana import preprocess_data
    X_train, X_test, y_train, y_test = preprocess_data("path/to/raw.csv")
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

TARGET_COL = "Churn"
ID_COL = "customerID"


def load_data(path: str) -> pd.DataFrame:
    """Load raw Telco Customer Churn dataset from a CSV file."""
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning steps identified during the EDA in the experiment notebook."""
    df = df.copy()

    # TotalCharges kadang berisi string kosong pada baris tenure == 0
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Drop identifier column, tidak relevan untuk pemodelan
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # Drop duplikat baris jika ada
    df = df.drop_duplicates()

    return df


def encode_features(df: pd.DataFrame):
    """Encode categorical features using Label Encoding, scale numeric features."""
    df = df.copy()

    # Encode target
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if TARGET_COL in numeric_cols:
        numeric_cols.remove(TARGET_COL)

    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df, encoders, scaler


def preprocess_data(
    input_path: str,
    output_path: str = None,
    test_size: float = 0.2,
    random_state: int = 42,
    save_artifacts_dir: str = None,
):
    """
    Full automated preprocessing pipeline:
    load -> clean -> encode/scale -> split -> (optionally) save.

    Returns:
        X_train, X_test, y_train, y_test (pandas DataFrame/Series)
    """
    df = load_data(input_path)
    df = clean_data(df)
    df_encoded, encoders, scaler = encode_features(df)

    X = df_encoded.drop(columns=[TARGET_COL])
    y = df_encoded[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if output_path:
        processed_full = pd.concat([X, y], axis=1)
        processed_full.to_csv(output_path, index=False)
        print(f"[INFO] Dataset hasil preprocessing disimpan di: {output_path}")

    if save_artifacts_dir:
        os.makedirs(save_artifacts_dir, exist_ok=True)
        joblib.dump(scaler, os.path.join(save_artifacts_dir, "scaler.joblib"))
        joblib.dump(encoders, os.path.join(save_artifacts_dir, "encoders.joblib"))
        print(f"[INFO] Scaler & encoder disimpan di: {save_artifacts_dir}")

    return X_train, X_test, y_train, y_test


def main():
    parser = argparse.ArgumentParser(description="Automated preprocessing - Telco Customer Churn")
    parser.add_argument("--input", type=str, required=True, help="Path ke raw CSV dataset")
    parser.add_argument(
        "--output",
        type=str,
        default="telco_churn_preprocessing/telco_churn_preprocessed.csv",
        help="Path output CSV hasil preprocessing (full, belum displit)",
    )
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument(
        "--artifacts_dir",
        type=str,
        default="telco_churn_preprocessing/artifacts",
        help="Folder untuk menyimpan scaler & encoder",
    )
    args = parser.parse_args()

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    X_train, X_test, y_train, y_test = preprocess_data(
        input_path=args.input,
        output_path=args.output,
        test_size=args.test_size,
        random_state=args.random_state,
        save_artifacts_dir=args.artifacts_dir,
    )

    print(f"[INFO] Shape X_train: {X_train.shape}, X_test: {X_test.shape}")
    print("[INFO] Preprocessing selesai.")


if __name__ == "__main__":
    main()
