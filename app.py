# app.py
from flask import Flask, render_template, request, jsonify
from concurrent.futures import ThreadPoolExecutor
import uuid
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from poly_core import (
    generate_polynomial,
    find_roots_cpu,
    find_roots_gpu_opencl,
    GPU_AVAILABLE,
)

app = Flask(__name__)

# Пул потоков для запуска бенчмарка, чтобы не блокировать Flask
executor = ThreadPoolExecutor(max_workers=1)

# Простенький in-memory storage для задач
jobs = {}  # job_id -> {"status": ..., "progress": ..., "result": ..., "error": ...}


def run_benchmark_job(job_id, degrees, guaranteed_roots, search_rational):
    """
    Выполняет бенчмарк в отдельном потоке и записывает результаты в jobs[job_id].
    В случае ошибки — выводит полный traceback в консоль.
    """
    try:
        import time

        total = len(degrees)
        results = {
            "degrees": [],
            "cpu_times": [],
            "gpu_times": [],
        }

        for i, deg in enumerate(degrees, start=1):
            # генерируем многочлен
            coeffs, roots = generate_polynomial(deg, min(guaranteed_roots, deg))

            # CPU
            t0 = time.perf_counter()
            _ = find_roots_cpu(coeffs, search_rational)
            cpu_t = time.perf_counter() - t0

            # GPU
            t0 = time.perf_counter()
            _ = find_roots_gpu_opencl(coeffs, search_rational)
            gpu_t = time.perf_counter() - t0

            # записываем результат
            results["degrees"].append(deg)
            results["cpu_times"].append(cpu_t)
            results["gpu_times"].append(gpu_t)

            # обновляем прогресс 0..1
            jobs[job_id]["progress"] = i / total

        # всё успешно
        jobs[job_id]["status"] = "finished"
        jobs[job_id]["result"] = results

    except Exception as e:
        # выводим полный traceback в консоль
        import traceback
        print("\n" + "="*70)
        print(" BENCHMARK ERROR (job_id =", job_id, ")")
        print("="*70)
        print(traceback.format_exc())
        print("="*70 + "\n")

        # записываем статус ошибки для фронта
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)



@app.route("/")
def index():
    return render_template("index.html", gpu_available=GPU_AVAILABLE)


@app.route("/api/run_benchmark", methods=["POST"])
def api_run_benchmark():
    data = request.json

    max_degree = int(data.get("maxDegree", 40))
    step = int(data.get("step", 5))
    guaranteed_roots = int(data.get("guaranteedRoots", 3))
    search_rational = bool(data.get("searchRational", True))

    degrees = list(range(step, max_degree + 1, step))

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "running",
        "progress": 0.0,
        "result": None,
        "error": None,
    }

    executor.submit(run_benchmark_job, job_id, degrees, guaranteed_roots, search_rational)

    return jsonify({"jobId": job_id})

@app.route("/api/solve_poly", methods=["POST"])
def api_solve_poly():
    data = request.json

    coeffs = data.get("coeffs")     # список коэффициентов
    use_gpu = data.get("useGpu", True)
    search_rational = data.get("searchRational", True)

    if not coeffs or not isinstance(coeffs, list):
        return jsonify({"error": "coeffs must be a list"}), 400

    try:
        # CPU
        cpu_roots = find_roots_cpu(coeffs, search_rational)

        # GPU (OpenCL)
        if use_gpu:
            gpu_roots = find_roots_gpu_opencl(coeffs, search_rational)
        else:
            gpu_roots = None

        return jsonify({
            "coeffs": coeffs,
            "cpu_roots": cpu_roots,
            "gpu_roots": gpu_roots,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/status/<job_id>")
def api_status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404
    return jsonify(job)


if __name__ == "__main__":
    # host="0.0.0.0" чтобы можно было зайти с других устройств в сети
    app.run(debug=True, host="0.0.0.0", port=5000)
