"""Ejecución secuencial de la carga matemática HPC."""

from __future__ import annotations

import time

from src.workload import DEFAULT_N, DEFAULT_X_MAX, DEFAULT_X_MIN, process_chunk


def run_sequential(
    n_elements: int = DEFAULT_N,
    x_min: float = DEFAULT_X_MIN,
    x_max: float = DEFAULT_X_MAX,
) -> tuple[float, float]:
    """Ejecuta la carga completa en un solo proceso sin overhead de paralelismo.

    Returns:
        Tupla (resultado_acumulado, tiempo_en_segundos).
    """
    dx = (x_max - x_min) / max(n_elements - 1, 1)
    start_time = time.perf_counter()
    result = process_chunk((0, n_elements, x_min, dx))
    elapsed = time.perf_counter() - start_time
    return result, elapsed


if __name__ == "__main__":
    res, dt = run_sequential()
    print(f"Secuencial (N={DEFAULT_N:,}): resultado={res:.6e}, tiempo={dt:.4f} s")
