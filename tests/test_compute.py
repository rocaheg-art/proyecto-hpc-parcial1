"""Pruebas unitarias de equivalencia numérica y métricas HPC."""

import math
import unittest

from src.benchmark import compute_efficiency, compute_speedup
from src.parallel import run_parallel
from src.sequential import run_sequential
from src.workload import build_chunks, evaluate_point


class TestHPCProject(unittest.TestCase):
    def test_evaluate_point_known_value(self) -> None:
        # f(1) = sqrt(1) + 1^2 + sin(1) + cos(1) + log(1)
        expected = 1.0 + 1.0 + math.sin(1.0) + math.cos(1.0) + 0.0
        self.assertAlmostEqual(evaluate_point(1.0), expected, places=12)

    def test_build_chunks_covers_entire_range(self) -> None:
        chunks = build_chunks(103, 4)
        self.assertEqual(len(chunks), 4)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(chunks[-1][1], 103)
        for idx in range(len(chunks) - 1):
            self.assertEqual(chunks[idx][1], chunks[idx + 1][0])

    def test_sequential_equals_parallel(self) -> None:
        n = 50_000
        seq_res, _ = run_sequential(n_elements=n)
        for workers in (1, 2, 4):
            par_res, _ = run_parallel(workers=workers, n_elements=n)
            self.assertTrue(
                math.isclose(seq_res, par_res, rel_tol=1e-9),
                f"Resultado paralelo ({workers}w) difiere del secuencial",
            )

    def test_speedup_and_efficiency_formulas(self) -> None:
        sp = compute_speedup(t_base=4.0, t_parallel=1.0)
        self.assertAlmostEqual(sp, 4.0)
        ep = compute_efficiency(speedup=sp, workers=4)
        self.assertAlmostEqual(ep, 1.0)


if __name__ == "__main__":
    unittest.main()
