"""Ejecución paralela de la carga matemática HPC con concurrent.futures."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

from src.workload import (
    DEFAULT_N,
    DEFAULT_X_MAX,
    DEFAULT_X_MIN,
    build_chunks,
    process_chunk,
)


def run_parallel(
    workers: int,
    n_elements: int = DEFAULT_N,
    x_min: float = DEFAULT_X_MIN,
    x_max: float = DEFAULT_X_MAX,
) -> tuple[float, float]:
    """Ejecuta la carga matemática dividiéndola en `workers` procesos independientes.

    Se utiliza `ProcessPoolExecutor` (sobre `multiprocessing`) porque la carga es
    CPU-bound en Python puro y requiere procesos separados para evitar el bloqueo
    del GIL (Global Interpreter Lock) y aprovechar múltiples núcleos reales.

    Args:
        workers: Número de procesos trabajadores (>= 1).
        n_elements: Cantidad total de elementos a evaluar.
        x_min: Límite inferior del dominio (> 0).
        x_max: Límite superior del dominio.

    Returns:
        Tupla (resultado_acumulado, tiempo_en_segundos).
    """
    if workers <= 0:
        raise ValueError("workers debe ser mayor o igual a 1.")

    chunks = build_chunks(n_elements, workers, x_min=x_min, x_max=x_max)
    start_time = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        partial_sums = list(executor.map(process_chunk, chunks))
    total = sum(partial_sums)
    elapsed = time.perf_counter() - start_time
    return total, elapsed


if __name__ == "__main__":
    for w in (1, 2, 4):
        res, dt = run_parallel(workers=w)
        print(f"Paralelo ({w} workers, N={DEFAULT_N:,}): resultado={res:.6e}, tiempo={dt:.4f} s")
