"""
modelling_tuning.py
Kriteria 2 - Skilled & Advance level.

- Melakukan hyperparameter tuning (GridSearchCV) pada RandomForestClassifier.
- Menggunakan MANUAL LOGGING (bukan autolog) dengan metrik yang setara dengan
  autolog (accuracy, precision, recall, f1, params, model) DITAMBAH
  minimal 2 artefak tambahan (confusion matrix image & classification report,
  serta feature importance plot) -> memenuhi syarat Advance.
- Tracking disimpan ONLINE ke DagsHub (mlflow.set_tracking_uri ke DagsHub) ->
  memenuhi syarat Advance.

SETUP SEBELUM MENJALANKAN:
    1. Buat akun & repository di https://dagshub.com
    2. pip install dagshub mlflow
    3. Isi environment variable berikut (atau edit langsung di bawah):
        export MLFLOW_TRACKING_USERNAME="<dagshub_username>"
        export MLFLOW_TRACKING_PASSWORD="<dagshub_token>"
    4. Ganti REPO_OWNER dan REPO_NAME di bawah sesuai akun DagsHub Anda.

Cara menjalankan:
    python modelling_tuning.py
"""

import os

import dagshub
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split

DATA_PATH = "namadataset_preprocessing/telco_churn_preprocessed.csv"
EXPERIMENT_NAME = "Telco_Churn_Advance"

# --- Ganti sesuai akun DagsHub Anda ---
REPO_OWNER = "chlyfenrichard"   # TODO: sesuaikan dengan username DagsHub
REPO_NAME = "SMSML_Chlyfen-Richard-Salibana"  # TODO: sesuaikan dengan nama repo DagsHub

PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
}


def setup_dagshub_tracking():
    """Inisialisasi koneksi MLflow tracking ke DagsHub (online)."""
    dagshub.init(repo_owner=REPO_OWNER, repo_name=REPO_NAME, mlflow=True)
    # dagshub.init() otomatis mengatur MLFLOW_TRACKING_URI, tapi kita set eksplisit
    # sebagai fallback jika dijalankan di lingkungan CI.
    tracking_uri = f"https://dagshub.com/{REPO_OWNER}/{REPO_NAME}.mlflow"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_confusion_matrix(y_test, y_pred, output_dir):
    path = os.path.join(output_dir, "confusion_matrix.png")
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix - Telco Churn")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


def log_feature_importance(model, feature_names, output_dir):
    path = os.path.join(output_dir, "feature_importance.png")
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:15]

    plt.figure(figsize=(8, 6))
    sns.barplot(x=importances[idx], y=np.array(feature_names)[idx])
    plt.title("Top 15 Feature Importance - Random Forest")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def log_classification_report(y_test, y_pred, output_dir):
    path = os.path.join(output_dir, "classification_report.txt")
    report = classification_report(y_test, y_pred, target_names=["No Churn", "Churn"])
    with open(path, "w") as f:
        f.write(report)
    return path


def main():
    setup_dagshub_tracking()

    artifacts_dir = "artifacts_tmp"
    os.makedirs(artifacts_dir, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    with mlflow.start_run(run_name="random_forest_tuned_dagshub"):
        base_model = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(
            base_model, PARAM_GRID, cv=5, scoring="f1", n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_

        y_pred = best_model.predict(X_test)

        # ---- Manual logging: params (setara autolog) ----
        mlflow.log_params(best_params)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("scoring", "f1")

        # ---- Manual logging: metrics (setara autolog) ----
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("best_cv_score", grid_search.best_score_)

        # ---- Manual logging: model (setara autolog) ----
        mlflow.sklearn.log_model(best_model, artifact_path="model")

        # ---- Artefak tambahan #1: confusion matrix ----
        cm_path = log_confusion_matrix(y_test, y_pred, artifacts_dir)
        mlflow.log_artifact(cm_path)

        # ---- Artefak tambahan #2: feature importance plot ----
        fi_path = log_feature_importance(best_model, X.columns, artifacts_dir)
        mlflow.log_artifact(fi_path)

        # Artefak ekstra: classification report
        report_path = log_classification_report(y_test, y_pred, artifacts_dir)
        mlflow.log_artifact(report_path)

        print(f"[INFO] Best params: {best_params}")
        print(f"[INFO] Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        print("[INFO] Training + tuning selesai. Cek dashboard DagsHub MLflow untuk hasil tracking.")


if __name__ == "__main__":
    main()
