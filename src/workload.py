"""Carga matemática CPU-bound para el experimento de HPC.

Evalúa la función:
    f(x) = sqrt(x) + x^2 + sin(x) + cos(x) + log(x)
sobre un dominio de N valores reales positivos en [x_min, x_max].
"""

from __future__ import annotations

import math

DEFAULT_N = 15_000_000
DEFAULT_X_MIN = 1.0
DEFAULT_X_MAX = 1000.0


def evaluate_point(x: float) -> float:
    """Evalúa f(x) = sqrt(x) + x^2 + sin(x) + cos(x) + log(x)."""
    return math.sqrt(x) + (x * x) + math.sin(x) + math.cos(x) + math.log(x)


def process_chunk(args: tuple[int, int, float, float]) -> float:
    """Procesa un subrango [start, end) de índices y retorna la suma parcial.

    Se pasan únicamente los límites del bloque (start, end, x_min, dx) en lugar
    de serializar millones de flotantes por IPC, minimizando el overhead de
    comunicación entre procesos.
    """
    start, end, x_min, dx = args
    sqrt = math.sqrt
    sin = math.sin
    cos = math.cos
    log = math.log

    total = 0.0
    for i in range(start, end):
        x = x_min + i * dx
        total += sqrt(x) + (x * x) + sin(x) + cos(x) + log(x)
    return total


def build_chunks(
    n_elements: int,
    n_chunks: int,
    x_min: float = DEFAULT_X_MIN,
    x_max: float = DEFAULT_X_MAX,
) -> list[tuple[int, int, float, float]]:
    """Divide [0, n_elements) en `n_chunks` bloques balanceados."""
    if n_elements <= 0:
        raise ValueError("n_elements debe ser positivo.")
    if n_chunks <= 0:
        raise ValueError("n_chunks debe ser positivo.")

    dx = (x_max - x_min) / max(n_elements - 1, 1)
    base_size, remainder = divmod(n_elements, n_chunks)

    chunks: list[tuple[int, int, float, float]] = []
    start = 0
    for idx in range(n_chunks):
        size = base_size + (1 if idx < remainder else 0)
        end = start + size
        if start < end:
            chunks.append((start, end, x_min, dx))
        start = end
    return chunks
