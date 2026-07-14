"""
3.prometheus_exporter.py
Kriteria 4 - Monitoring & Logging.

Exporter ini berperan sebagai proxy/wrapper di depan model yang sudah di-serve
(baik melalui `mlflow models serve` atau container Docker hasil kriteria 3),
lalu mengekspos metrik dalam format Prometheus di endpoint /metrics.

Cara menjalankan:
    1. Serve model MLflow terlebih dahulu, contoh:
        mlflow models serve -m runs:/<RUN_ID>/model -p 5001 --env-manager=local
       (atau jalankan Docker image hasil kriteria 3 pada port 5001)
    2. Jalankan exporter ini:
        python 3.prometheus_exporter.py
    3. Exporter akan listen di port 8000, endpoint:
        - POST http://localhost:8000/invocations  (proxy ke model, dipakai inference.py)
        - GET  http://localhost:8000/metrics       (di-scrape oleh Prometheus)
"""

import os
import time

import psutil
import requests
from flask import Flask, Response, jsonify, request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

app = Flask(__name__)

MODEL_SERVING_URL = os.environ.get("MODEL_SERVING_URL", "http://localhost:5001/invocations")
START_TIME = time.time()

# ----------------------------------------------------------------------------
# 10+ Metrik Prometheus
# ----------------------------------------------------------------------------
REQUEST_COUNT = Counter(
    "app_http_requests_total", "Total jumlah HTTP request masuk", ["endpoint", "http_status"]
)
REQUEST_LATENCY = Histogram(
    "app_request_latency_seconds", "Latency request end-to-end (proxy + model)"
)
MODEL_INFERENCE_LATENCY = Histogram(
    "model_inference_latency_seconds", "Waktu murni yang dihabiskan model untuk inferensi"
)
PREDICTION_COUNT = Counter(
    "model_prediction_total", "Total prediksi per kelas", ["predicted_class"]
)
PREDICTION_ERROR_COUNT = Counter(
    "model_prediction_errors_total", "Total error / kegagalan saat melakukan prediksi"
)
ACTIVE_REQUESTS = Gauge(
    "app_active_requests", "Jumlah request yang sedang diproses saat ini"
)
REQUEST_PAYLOAD_SIZE = Histogram(
    "app_request_payload_size_bytes", "Ukuran payload request masuk (bytes)"
)
LAST_PREDICTION_CONFIDENCE = Gauge(
    "model_last_prediction_confidence", "Confidence/probabilitas dari prediksi terakhir"
)
CPU_USAGE = Gauge("system_cpu_usage_percent", "Penggunaan CPU sistem (%)")
MEMORY_USAGE = Gauge("system_memory_usage_percent", "Penggunaan memori sistem (%)")
UPTIME = Gauge("app_uptime_seconds", "Lama waktu exporter/service telah berjalan (detik)")
THROUGHPUT = Counter(
    "app_processed_rows_total", "Total baris data yang berhasil diproses model"
)


def update_system_metrics():
    CPU_USAGE.set(psutil.cpu_percent(interval=None))
    MEMORY_USAGE.set(psutil.virtual_memory().percent)
    UPTIME.set(time.time() - START_TIME)


@app.route("/invocations", methods=["POST"])
def invocations():
    ACTIVE_REQUESTS.inc()
    start = time.time()
    payload = request.get_data()
    REQUEST_PAYLOAD_SIZE.observe(len(payload))

    status_code = 200
    try:
        model_start = time.time()
        resp = requests.post(
            MODEL_SERVING_URL,
            data=payload,
            headers={"Content-Type": request.headers.get("Content-Type", "application/json")},
            timeout=30,
        )
        MODEL_INFERENCE_LATENCY.observe(time.time() - model_start)

        status_code = resp.status_code
        result = resp.json()

        predictions = result.get("predictions", [])
        THROUGHPUT.inc(len(predictions))

        for pred in predictions:
            label = "churn" if int(pred) == 1 else "no_churn"
            PREDICTION_COUNT.labels(predicted_class=label).inc()

        if predictions:
            LAST_PREDICTION_CONFIDENCE.set(float(predictions[-1]))

        return jsonify(result), status_code

    except Exception as e:
        status_code = 500
        PREDICTION_ERROR_COUNT.inc()
        return jsonify({"error": str(e)}), 500

    finally:
        REQUEST_COUNT.labels(endpoint="/invocations", http_status=status_code).inc()
        REQUEST_LATENCY.observe(time.time() - start)
        ACTIVE_REQUESTS.dec()
        update_system_metrics()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/metrics", methods=["GET"])
def metrics():
    update_system_metrics()
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
