"""
7.inference.py
Kriteria 4 - Bukti serving & untuk men-generate traffic supaya metrik Prometheus/Grafana
punya data yang bisa di-screenshot.

Cara menjalankan:
    1. Pastikan model sudah di-serve (mlflow models serve / docker run) di port 5001.
    2. Pastikan exporter (3.prometheus_exporter.py) berjalan di port 8000.
    3. Jalankan: python 7.inference.py
"""

import json
import random
import time

import pandas as pd
import requests

EXPORTER_URL = "http://localhost:8000/invocations"
DATA_PATH = "../Membangun_model/namadataset_preprocessing/telco_churn_preprocessed.csv"


def load_sample_rows(n=5):
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["Churn"])
    sample = df.sample(n=n, random_state=random.randint(0, 10_000))
    return sample


def send_inference_request(df_sample):
    payload = {
        "dataframe_split": {
            "columns": df_sample.columns.tolist(),
            "data": df_sample.values.tolist(),
        }
    }
    response = requests.post(
        EXPORTER_URL,
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload),
        timeout=30,
    )
    return response.status_code, response.json()


def main(n_rounds=50, delay=1.0):
    for i in range(n_rounds):
        sample = load_sample_rows(n=random.randint(1, 5))
        status, result = send_inference_request(sample)
        print(f"[{i+1}/{n_rounds}] status={status} result={result}")
        time.sleep(delay)


if __name__ == "__main__":
    main()
