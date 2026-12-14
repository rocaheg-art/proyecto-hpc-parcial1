"""Script principal de experimentación y cálculo de métricas HPC (Speedup y Eficiencia)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from src.parallel import run_parallel
from src.sequential import run_sequential
from src.workload import DEFAULT_N

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"


def compute_speedup(t_base: float, t_parallel: float) -> float:
    """Calcula el Speedup S_p = T_1 / T_p."""
    if t_parallel <= 0:
        raise ValueError("t_parallel debe ser positivo.")
    return t_base / t_parallel


def compute_efficiency(speedup: float, workers: int) -> float:
    """Calcula la Eficiencia E_p = S_p / p."""
    if workers <= 0:
        raise ValueError("workers debe ser positivo.")
    return speedup / workers


def detect_hardware_info() -> dict[str, object]:
    """Recopila metadatos básicos de hardware y software para reproducibilidad."""
    cpu_model = platform.processor() or platform.machine()
    physical_cores: int | None = None
    if platform.system() == "Darwin":
        try:
            cpu_model = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            physical_cores = int(
                subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True).strip()
            )
        except Exception:
            pass
    return {
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "cpu_model": cpu_model,
        "physical_cores": physical_cores,
        "logical_cores": os.cpu_count(),
        "python_version": platform.python_version(),
    }


def run_experiment(
    n_elements: int = DEFAULT_N,
    worker_counts: list[int] | None = None,
    trials: int = 3,
) -> dict[str, object]:
    """Ejecuta el experimento secuencial y paralelo (3+ pruebas por configuración)."""
    if worker_counts is None:
        worker_counts = [1, 2, 4, 8]

    print(f"=== Experimento HPC: N = {n_elements:,} elementos | {trials} pruebas por configuración ===\n")

    # 1. Línea base secuencial
    seq_times: list[float] = []
    seq_ref_result: float | None = None
    for trial in range(1, trials + 1):
        res, dt = run_sequential(n_elements=n_elements)
        seq_times.append(dt)
        if seq_ref_result is None:
            seq_ref_result = res
        else:
            assert math.isclose(res, seq_ref_result, rel_tol=1e-9), "Inconsistencia en cálculo secuencial"
        print(f"  [Secuencial] Prueba {trial}: {dt:.4f} s")

    seq_mean = statistics.mean(seq_times)
    seq_std = statistics.stdev(seq_times) if len(seq_times) > 1 else 0.0
    print(f"  -> Promedio secuencial: {seq_mean:.4f} s (± {seq_std:.4f} s)\n")

    # 2. Ejecución paralela por cantidad de workers
    parallel_rows: list[dict[str, object]] = []
    for workers in worker_counts:
        times: list[float] = []
        for trial in range(1, trials + 1):
            res, dt = run_parallel(workers=workers, n_elements=n_elements)
            assert seq_ref_result is not None and math.isclose(
                res, seq_ref_result, rel_tol=1e-9
            ), f"Divergencia numérica con {workers} workers: {res} vs {seq_ref_result}"
            times.append(dt)
            print(f"  [{workers} worker(s)] Prueba {trial}: {dt:.4f} s")

        mean_t = statistics.mean(times)
        std_t = statistics.stdev(times) if len(times) > 1 else 0.0
        parallel_rows.append(
            {
                "workers": workers,
                "trials": times,
                "mean_time": mean_t,
                "std_time": std_t,
            }
        )
        print(f"  -> Promedio ({workers} worker(s)): {mean_t:.4f} s (± {std_t:.4f} s)\n")

    # 3. Cálculo de Speedup (S_p = T_1 / T_p) y Eficiencia (E_p = S_p / p)
    t1_row = next((r for r in parallel_rows if r["workers"] == 1), None)
    t1_mean = float(t1_row["mean_time"]) if t1_row else seq_mean

    for row in parallel_rows:
        w = int(row["workers"])
        mt = float(row["mean_time"])
        sp = compute_speedup(t1_mean, mt)
        ep = compute_efficiency(sp, w)
        row["speedup"] = sp
        row["efficiency"] = ep
        row["speedup_vs_seq"] = compute_speedup(seq_mean, mt)

    report: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": detect_hardware_info(),
        "config": {
            "n_elements": n_elements,
            "formula": "f(x) = sqrt(x) + x^2 + sin(x) + cos(x) + log(x)",
            "domain": [1.0, 1000.0],
            "trials": trials,
            "worker_counts": worker_counts,
        },
        "reference_sum": seq_ref_result,
        "sequential": {
            "trials": seq_times,
            "mean_time": seq_mean,
            "std_time": seq_std,
        },
        "parallel": parallel_rows,
    }
    return report


def save_results(report: dict[str, object], output_dir: Path = RESULTS_DIR) -> tuple[Path, Path]:
    """Guarda los resultados experimentales en JSON y CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_results.json"
    csv_path = output_dir / "benchmark_results.csv"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "modo",
                "workers",
                "prueba_1_s",
                "prueba_2_s",
                "prueba_3_s",
                "promedio_s",
                "desv_est_s",
                "speedup",
                "eficiencia",
                "speedup_vs_seq",
            ]
        )
        seq = report["sequential"]
        seq_t = seq["trials"]
        writer.writerow(
            [
                "secuencial",
                1,
                f"{seq_t[0]:.6f}",
                f"{seq_t[1]:.6f}",
                f"{seq_t[2]:.6f}",
                f"{seq['mean_time']:.6f}",
                f"{seq['std_time']:.6f}",
                "1.0000",
                "1.0000",
                "1.0000",
            ]
        )
        for row in report["parallel"]:
            tr = row["trials"]
            writer.writerow(
                [
                    "paralelo",
                    row["workers"],
                    f"{tr[0]:.6f}",
                    f"{tr[1]:.6f}",
                    f"{tr[2]:.6f}",
                    f"{row['mean_time']:.6f}",
                    f"{row['std_time']:.6f}",
                    f"{row['speedup']:.4f}",
                    f"{row['efficiency']:.4f}",
                    f"{row['speedup_vs_seq']:.4f}",
                ]
            )

    return json_path, csv_path


def print_summary(report: dict[str, object]) -> None:
    """Imprime tabla resumen legible en consola."""
    print("=== RESUMEN DE RESULTADOS ===")
    print(f"{'Modo':<12} {'Workers':>7} {'Promedio (s)':>13} {'Speedup S_p':>12} {'Eficiencia E_p':>15}")
    print("-" * 64)
    seq = report["sequential"]
    print(f"{'Secuencial':<12} {1:>7} {seq['mean_time']:>13.4f} {'(base seq)':>12} {'-':>15}")
    for row in report["parallel"]:
        print(
            f"{'Paralelo':<12} {row['workers']:>7} {row['mean_time']:>13.4f} "
            f"{row['speedup']:>11.2f}x {row['efficiency']*100:>14.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark HPC secuencial vs. paralelo")
    parser.add_argument("-n", "--elements", type=int, default=DEFAULT_N, help="Número de elementos")
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Cantidades de workers a evaluar",
    )
    parser.add_argument("-t", "--trials", type=int, default=3, help="Pruebas por configuración")
    args = parser.parse_args()

    report = run_experiment(n_elements=args.elements, worker_counts=args.workers, trials=args.trials)
    json_path, csv_path = save_results(report)
    print_summary(report)
    print(f"\nResultados guardados en:\n  - {json_path}\n  - {csv_path}")


if __name__ == "__main__":
    main()
