# poly_core.py
import random
import math
import time
from typing import List, Tuple
import pyopencl as cl
import numpy as np


# ====================== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ======================

def multiply_polynomials(a: List[int], b: List[int]) -> List[int]:
    """Перемножает два многочлена (коэффициенты от старшего к младшему)."""
    res = [0] * (len(a) + len(b) - 1)
    for i in range(len(a)):
        for j in range(len(b)):
            res[i + j] += a[i] * b[j]
    return res


def poly_from_roots(roots: List[int]) -> List[int]:
    """Строит многочлен с заданными целыми корнями (старший коэф = 1)."""
    coeffs = [1]
    for r in roots:
        coeffs = multiply_polynomials(coeffs, [1, -r])
    return coeffs


def random_poly_of_degree(deg: int, coef_range=(-5, 5)) -> List[int]:
    """
    Случайный многочлен заданной степени с целыми коэффициентами.
    Гарантируем, что старший и свободный коэффициенты не нули.
    """
    if deg < 0:
        raise ValueError("Degree must be >= 0")

    if deg == 0:
        while True:
            c = random.randint(*coef_range)
            if c != 0:
                return [c]

    while True:
        coeffs = [random.randint(*coef_range) for _ in range(deg + 1)]
        if coeffs[0] != 0 and coeffs[-1] != 0:
            return coeffs


def generate_polynomial(degree: int,
                        guaranteed_roots_count: int,
                        root_range: Tuple[int, int] = (-5, 5)) -> Tuple[List[int], List[int]]:
    """
    Генератор многочлена:
      - заданная степень (degree),
      - заданное количество гарантированных ЦЕЛЫХ корней,
      - остальные коэффициенты случайны.

    Возвращает:
      (coeffs, roots)
        coeffs — список коэффициентов (от старшего к младшему),
        roots  — список гарантированных целых корней.
    """
    if guaranteed_roots_count > degree:
        raise ValueError("Количество корней не может быть больше степени.")

    roots = set()
    while len(roots) < guaranteed_roots_count:
        r = random.randint(*root_range)
        if r != 0:
            roots.add(r)

    roots = list(roots)

    poly_root_part = poly_from_roots(roots)
    root_deg = len(poly_root_part) - 1

    remaining_deg = degree - root_deg
    if remaining_deg > 0:
        extra_poly = random_poly_of_degree(remaining_deg)
        full_poly = multiply_polynomials(poly_root_part, extra_poly)
    else:
        full_poly = poly_root_part

    return full_poly, roots


# ====================== CPU ВАРИАНТ (СЕТКА) ======================

def eval_poly(coeffs: List[int], x: float) -> float:
    """Вычисление многочлена в точке x (схема Горнера)."""
    res = 0.0
    for c in coeffs:
        res = res * x + c
    return res


def eval_poly_array_cpu(coeffs: List[int], xs: np.ndarray) -> np.ndarray:
    """
    Векторизованное вычисление значений многочлена на CPU
    для всех точек xs (используем Horner по всем x).
    """
    xs = np.asarray(xs, dtype=np.float64)
    res = np.zeros_like(xs, dtype=np.float64)
    for c in coeffs:
        res = res * xs + c
    return res


def roots_from_grid(xs: np.ndarray, ys: np.ndarray, tol: float = 1e-6) -> List[float]:
    """
    Поиск корней по вычисленным значениям на сетке:
      - если |y_i| < tol → считаем x_i корнем,
      - если y_i * y_{i+1} < 0 → корень между ними, приближаем линейной интерполяцией.
    Дополнительно схлопываем близко расположенные корни.
    """
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)

    roots = []
    n = len(xs)

    for i in range(n - 1):
        x1, x2 = xs[i], xs[i + 1]
        y1, y2 = ys[i], ys[i + 1]

        # Точка сетки близко к корню
        if abs(y1) < tol:
            roots.append(x1)

        # Смена знака - корень на отрезке [x1, x2]
        if y1 * y2 < 0:
            # Линейная интерполяция
            dx = x2 - x1
            dy = y2 - y1
            if dy != 0:
                xr = x1 - y1 * dx / dy
            else:
                xr = 0.5 * (x1 + x2)
            roots.append(xr)

    # Проверяем последнюю точку
    if n > 0 and abs(ys[-1]) < tol:
        roots.append(xs[-1])

    # Схлопываем близкие корни
    roots_sorted = sorted(roots)
    unique_roots = []
    eps = tol * 10
    for r in roots_sorted:
        if not unique_roots or abs(r - unique_roots[-1]) > eps:
            unique_roots.append(r)

    return unique_roots


def find_roots_cpu(coeffs: List[int],
                   search_rational: bool = True,
                   tol: float = 1e-6,
                   x_min: float = -10.0,
                   x_max: float = 10.0,
                   grid_size: int = 50000) -> List[float]:
    """
    Поиск корней на CPU по СЕТКЕ:
      1) Строим равномерную сетку на [x_min, x_max] из grid_size точек,
      2) Считаем значения многочлена на всех точках,
      3) Ищем смены знака и точки, где |p(x)| < tol.
    Параметр search_rational оставлен только для совместимости и тут не используется.
    """
    xs = np.linspace(x_min, x_max, grid_size, dtype=np.float64)
    ys = eval_poly_array_cpu(coeffs, xs)
    roots = roots_from_grid(xs, ys, tol)
    return roots


# ====================== OPENCL GPU ПО СЕТКЕ ======================

def find_roots_gpu_opencl(
    coeffs: List[int],
    search_rational: bool = True,
    tol: float = 1e-6,
    x_min: float = -10.0,
    x_max: float = 10.0,
    grid_size: int = 50000,
) -> List[float]:
    """
    Поиск корней на GPU (OpenCL) по СЕТКЕ:
      1) Строим сетку xs на CPU,
      2) На GPU считаем значения p(xs) для всех точек (массовый параллелизм),
      3) На CPU анализируем ys: смена знака / |y| < tol → корни.
    Параметр search_rational оставлен только для совместимости и тут не используется.
    """

    # 1. Сетка по X
    xs_np = np.linspace(x_min, x_max, grid_size, dtype=np.float64)
    coeffs_np = np.asarray(coeffs, dtype=np.float64)
    n = xs_np.size
    ys_np = np.zeros(n, dtype=np.float64)

    # 2. Ищем GPU-устройство
    platforms = cl.get_platforms()
    gpu_device = None
    for p in platforms:
        devs = p.get_devices(device_type=cl.device_type.GPU)
        if devs:
            gpu_device = devs[0]
            break

    if gpu_device is None:
        # Фоллбэк: если GPU нет, считаем на CPU
        return find_roots_cpu(coeffs, search_rational, tol, x_min, x_max, grid_size)

    ctx = cl.Context([gpu_device])
    queue = cl.CommandQueue(ctx)

    mf = cl.mem_flags
    coeffs_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=coeffs_np)
    xs_buf     = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=xs_np)
    ys_buf     = cl.Buffer(ctx, mf.WRITE_ONLY, ys_np.nbytes)

    kernel_code = """
    #pragma OPENCL EXTENSION cl_khr_fp64 : enable

    __kernel void poly_eval_grid(
        __global const double* coeffs,
        const int coeff_count,
        __global const double* xs,
        __global double* ys,
        const int n
    ) {
        int i = get_global_id(0);
        if (i >= n) return;

        double x = xs[i];
        double acc = 0.0;

        // схема Горнера
        for (int j = 0; j < coeff_count; ++j) {
            acc = acc * x + coeffs[j];
        }

        ys[i] = acc;
    }
    """;

    program = cl.Program(ctx, kernel_code).build()

    local_size = 256
    global_size = ((n + local_size - 1) // local_size) * local_size

    program.poly_eval_grid(
        queue,
        (global_size,),
        (local_size,),
        coeffs_buf,
        np.int32(coeffs_np.size),
        xs_buf,
        ys_buf,
        np.int32(n),
    )

    cl.enqueue_copy(queue, ys_np, ys_buf)
    queue.finish()

    # 3. Анализируем сетку на CPU, чтобы выделить корни
    roots = roots_from_grid(xs_np, ys_np, tol)
    return roots


# ====================== ОБЁРТКА ДЛЯ ОДНОГО МНОГОЧЛЕНА ======================

def solve_single_polynomial(coeffs, use_gpu: bool = True, search_rational: bool = True):
    """
    Решает один многочлен:
      - CPU по сетке,
      - GPU по сетке (если use_gpu=True).
    """
    cpu = find_roots_cpu(coeffs, search_rational)
    gpu = find_roots_gpu_opencl(coeffs, search_rational) if use_gpu else None
    return cpu, gpu


# ====================== БЕНЧМАРК ======================

def benchmark(degrees: List[int],
              guaranteed_roots: int = 3,
              search_rational: bool = True) -> dict:
    """
    Бенчмарк: для списка степеней
      - генерирует многочлены,
      - измеряет время CPU и GPU поиска корней на сетке.

    Используются фиксированные параметры сетки:
      x ∈ [-10, 10], grid_size = 50_000
    """

    cpu_times = []
    gpu_times = []

    for deg in degrees:
        coeffs, roots = generate_polynomial(deg, min(guaranteed_roots, deg))

        # CPU по сетке
        t0 = time.perf_counter()
        _ = find_roots_cpu(coeffs, search_rational,
                           tol=1e-6, x_min=-10.0, x_max=10.0, grid_size=50000)
        cpu_times.append(time.perf_counter() - t0)

        # GPU по сетке
        t0 = time.perf_counter()
        _ = find_roots_gpu_opencl(coeffs, search_rational,
                                  tol=1e-6, x_min=-10.0, x_max=10.0, grid_size=50000)
        gpu_times.append(time.perf_counter() - t0)

    return {
        "degrees": degrees,
        "cpu_times": cpu_times,
        "gpu_times": gpu_times,
    }
