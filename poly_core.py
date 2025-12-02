# poly_core.py
import random
import math
import time
from typing import List, Tuple
import pyopencl as cl
import numpy as np

import numpy as np

# Пытаемся подключить CUDA
try:
    from numba import cuda
    GPU_AVAILABLE = cuda.is_available()
except Exception:
    GPU_AVAILABLE = False


# ====================== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ======================

def multiply_polynomials(a: List[int], b: List[int]) -> List[int]:
    """
    Перемножает два многочлена с целыми коэффициентами.
    Коэффициенты задаются от старшего к младшему.
    """
    res = [0] * (len(a) + len(b) - 1)
    for i in range(len(a)):
        for j in range(len(b)):
            res[i + j] += a[i] * b[j]
    return res


def poly_from_roots(roots: List[int]) -> List[int]:
    """
    Строит многочлен с заданными целыми корнями (коэффициент при x^n = 1).
    """
    coeffs = [1]
    for r in roots:
        coeffs = multiply_polynomials(coeffs, [1, -r])  # (x - r)
    return coeffs


def random_poly_of_degree(deg: int, coef_range=(-5, 5)) -> List[int]:
    """
    Случайный многочлен заданной степени с целыми коэффициентами.
    Гарантируем, что старший и свободный коэффициенты НЕ нули.
    """
    if deg < 0:
        raise ValueError("Degree must be >= 0")

    if deg == 0:
        # просто ненулевой свободный член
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
      - заданное количество гарантированных ЦЕЛЫХ корней (без кратности),
      - диапазон для корней root_range.

    Возвращает:
      (coeffs, roots)
        coeffs — список коэффициентов (от старшего к младшему),
        roots  — список гарантированных корней (целые).
    """
    if guaranteed_roots_count > degree:
        raise ValueError("Количество корней не может быть больше степени.")

    roots = set()
    while len(roots) < guaranteed_roots_count:
        r = random.randint(*root_range)
        # избегаем корня 0, чтобы свободный коэффициент не обнулялся
        if r != 0:
            roots.add(r)

    roots = list(roots)

    # Многочлен, заданный корнями
    poly_root_part = poly_from_roots(roots)
    root_deg = len(poly_root_part) - 1

    remaining_deg = degree - root_deg
    if remaining_deg > 0:
        extra_poly = random_poly_of_degree(remaining_deg)
        full_poly = multiply_polynomials(poly_root_part, extra_poly)
    else:
        full_poly = poly_root_part

    return full_poly, roots


# ====================== CPU ВАРИАНТ ======================

def eval_poly(coeffs: List[int], x: float) -> float:
    """
    Вычисление многочлена в точке x (схема Горнера).
    coeffs — от старшего к младшему.
    """
    res = 0.0
    for c in coeffs:
        res = res * x + c
    return res


def divisors(n: int) -> List[int]:
    """
    Все целые делители числа n (±).
    Предполагается, что n != 0 (мы это гарантируем при генерации).
    """
    n = abs(n)
    if n == 0:
        # по идее сюда не попадём, но на всякий случай
        return [0]
    divs = set()
    for i in range(1, int(math.sqrt(n)) + 1):
        if n % i == 0:
            divs.add(i)
            divs.add(n // i)
    # добавляем отрицательные
    all_divs = set()
    for d in divs:
        all_divs.add(d)
        all_divs.add(-d)
    return sorted(all_divs)


def find_roots_cpu(coeffs: List[int],
                   search_rational: bool = True,
                   tol: float = 1e-8) -> List[float]:
    """
    Поиск целых и (опционально) рациональных корней по теореме о рациональных корнях.

    coeffs — коэффициенты от старшего к младшему.
    search_rational:
        True  — искать и целые, и рациональные p/q,
        False — искать только целые.
    """
    a0 = coeffs[-1]   # свободный член
    an = coeffs[0]    # старший коэффициент

    p_cand = divisors(a0)   # делители свободного члена
    q_cand = divisors(an)   # делители старшего коэффициента

    roots = set()

    # целые корни (p)
    for p in p_cand:
        x = float(p)
        if abs(eval_poly(coeffs, x)) < tol:
            roots.add(x)

    # рациональные p/q
    if search_rational:
        for p in p_cand:
            for q in q_cand:
                x = p / q
                if abs(eval_poly(coeffs, x)) < tol:
                    roots.add(float(x))

    return sorted(roots)


# ====================== GPU ВАРИАНТ (Numba CUDA) ======================

if GPU_AVAILABLE:
    @cuda.jit
    def eval_poly_kernel(coeffs, xs, results, tol):
        """
        CUDA-ядро: каждому потоку — один кандидат x.
        coeffs: 1D массив коэффициентов (float64) от старшего к младшему.
        xs:     1D массив кандидатов x (float64).
        results: 1D int32, 1 — корень, 0 — нет.
        """
        i = cuda.grid(1)
        if i < xs.size:
            x = xs[i]
            acc = 0.0
            for j in range(coeffs.size):
                acc = acc * x + coeffs[j]
            if abs(acc) < tol:
                results[i] = 1
            else:
                results[i] = 0


def generate_candidates(coeffs: List[int],
                        search_rational: bool = True) -> List[float]:
    """
    Генерирует кандидатов по теореме о рациональных корнях.
    """
    a0 = coeffs[-1]
    an = coeffs[0]

    p = divisors(a0)
    q = divisors(an)

    cands = set()

    # целые кандидаты (p)
    for pp in p:
        cands.add(float(pp))

    # рациональные p/q
    if search_rational:
        for pp in p:
            for qq in q:
                cands.add(pp / qq)

    return sorted(cands)


def find_roots_gpu_opencl(coeffs, search_rational=True, tol=1e-8):
    """
    Реализация GPU-вычисления корней через OpenCL.
    Работает на NVIDIA / AMD / Intel на Windows без проблем.
    """

    # Генерируем кандидатов по теореме
    candidates = generate_candidates(coeffs, search_rational)
    if not candidates:
        return []

    coeffs_np = np.array(coeffs, dtype=np.float64)
    xs_np = np.array(candidates, dtype=np.float64)
    res_np = np.zeros(xs_np.size, dtype=np.int32)

    # Выбираем первый доступный OpenCL-устройство
    platforms = cl.get_platforms()
    devices = platforms[0].get_devices()

    ctx = cl.Context(devices)
    queue = cl.CommandQueue(ctx)

    # Буферы
    mf = cl.mem_flags
    coeffs_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=coeffs_np)
    xs_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=xs_np)
    res_buf = cl.Buffer(ctx, mf.WRITE_ONLY, res_np.nbytes)

    # OpenCL kernel
    kernel_code = """
    __kernel void poly_eval(
        __global const double* coeffs,
        const int coeff_count,
        __global const double* xs,
        __global int* results,
        const double tol
    ) {
        int i = get_global_id(0);
        double x = xs[i];
        double acc = 0.0;

        for (int j = 0; j < coeff_count; j++) {
            acc = acc * x + coeffs[j];
        }

        results[i] = (fabs(acc) < tol) ? 1 : 0;
    }
    """

    program = cl.Program(ctx, kernel_code).build()

    # Запуск GPU ядра
    program.poly_eval(
        queue,
        (xs_np.size,),  # global size
        None,           # local size = auto
        coeffs_buf,
        np.int32(coeffs_np.size),
        xs_buf,
        res_buf,
        np.float64(tol)
    )

    # Извлекаем результат обратно в CPU память
    cl.enqueue_copy(queue, res_np, res_buf)
    queue.finish()

    # Собираем корни
    roots = [float(x) for x, r in zip(xs_np, res_np) if r == 1]
    return sorted(set(roots))


def solve_single_polynomial(coeffs, use_gpu=True, search_rational=True):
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
      - измеряет время CPU и GPU поиска корней.

    Возвращает dict с:
      - degrees
      - cpu_times
      - gpu_times
    """
    cpu_times = []
    gpu_times = []

    for deg in degrees:
        coeffs, roots = generate_polynomial(deg, min(guaranteed_roots, deg))

        # CPU
        t0 = time.perf_counter()
        _ = find_roots_cpu(coeffs, search_rational)
        t1 = time.perf_counter()
        cpu_times.append(t1 - t0)

        # GPU
        t0 = time.perf_counter()
        _ = find_roots_gpu_opencl(coeffs, search_rational)
        t1 = time.perf_counter()
        gpu_times.append(t1 - t0)

    return {
        "degrees": degrees,
        "cpu_times": cpu_times,
        "gpu_times": gpu_times,
    }
