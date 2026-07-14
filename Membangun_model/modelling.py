"""
modelling.py
Kriteria 2 - Basic level.

Melatih model machine learning (Scikit-Learn) menggunakan MLflow Tracking UI
yang disimpan SECARA LOKAL, TANPA hyperparameter tuning, menggunakan
mlflow.sklearn.autolog().

Cara menjalankan:
    1. Jalankan MLflow UI lokal di terminal terpisah:
        mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
    2. Jalankan script ini:
        python modelling.py
    3. Buka http://127.0.0.1:5000 untuk melihat hasil tracking (screenshot ini
       untuk screenshoot_dashboard.jpg).

Catatan: MLflow versi terbaru menonaktifkan backend penyimpanan berbasis folder
biasa (file:./mlruns) secara default (masuk mode maintenance), sehingga kita
menggunakan SQLite (sqlite:///mlflow.db) sebagai local tracking store.
"""

import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

DATA_PATH = "namadataset_preprocessing/telco_churn_preprocessed.csv"
EXPERIMENT_NAME = "Telco_Churn_Basic"


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="random_forest_basic"):
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        acc = model.score(X_test, y_test)
        print(f"[INFO] Test accuracy: {acc:.4f}")

    print("[INFO] Training selesai. Cek MLflow UI untuk melihat hasil tracking.")


if __name__ == "__main__":
    main()
