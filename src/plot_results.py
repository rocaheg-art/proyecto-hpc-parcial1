"""Generación programática de gráficas de rendimiento HPC con Matplotlib."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
JSON_PATH = RESULTS_DIR / "benchmark_results.json"

# Estilo limpio y legible
plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
    }
)


def load_report(path: Path = JSON_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró {path}. Ejecuta primero: python3 -m src.benchmark"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def plot_time(report: dict, out_dir: Path = RESULTS_DIR) -> Path:
    rows = report["parallel"]
    workers = [r["workers"] for r in rows]
    means = [r["mean_time"] for r in rows]
    stds = [r["std_time"] for r in rows]
    seq_mean = report["sequential"]["mean_time"]
    n_el = report["config"]["n_elements"]

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=220)
    ax.grid(True, axis="y", zorder=0)

    # Puntos individuales de las 3 pruebas
    for r in rows:
        w = r["workers"]
        ax.scatter(
            [w] * len(r["trials"]),
            r["trials"],
            color="#93c5fd",
            edgecolors="#2563eb",
            s=42,
            zorder=4,
            alpha=0.9,
            label="Pruebas individuales (3 corridas)" if w == workers[0] else None,
        )

    ax.errorbar(
        workers,
        means,
        yerr=stds,
        fmt="-o",
        color="#1d4ed8",
        linewidth=2.5,
        markersize=7.5,
        capsize=5,
        zorder=5,
        label="Tiempo promedio paralelo (± desv. est.)",
    )
    ax.axhline(
        seq_mean,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        zorder=3,
        label=f"Línea base secuencial ({seq_mean:.3f} s)",
    )

    for w, m in zip(workers, means):
        offset = (18, 13) if w == 2 else (0, 14)
        ax.annotate(
            f"{m:.3f} s",
            (w, m),
            textcoords="offset points",
            xytext=offset,
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_title(f"Número de Workers vs. Tiempo de Ejecución (N = {n_el:,})")
    ax.set_xlabel("Número de workers (procesos)")
    ax.set_ylabel("Tiempo de ejecución (segundos)")
    ax.set_xticks(workers)
    ax.set_ylim(0, max(max(means), seq_mean) * 1.24)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", loc="upper right")

    out_path = out_dir / "grafica_tiempo.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_speedup(report: dict, out_dir: Path = RESULTS_DIR) -> Path:
    rows = report["parallel"]
    workers = [r["workers"] for r in rows]
    speedups = [r["speedup"] for r in rows]
    n_el = report["config"]["n_elements"]

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=220)
    ax.grid(True, zorder=0)

    ax.plot(
        workers,
        workers,
        linestyle="--",
        color="#64748b",
        linewidth=1.8,
        label="Speedup lineal ideal ($S_p = p$)",
        zorder=2,
    )
    ax.plot(
        workers,
        speedups,
        "-s",
        color="#059669",
        linewidth=2.6,
        markersize=8,
        label="Speedup medido ($S_p = T_1 / T_p$)",
        zorder=4,
    )

    for w, s in zip(workers, speedups):
        ax.annotate(
            f"{s:.2f}×",
            (w, s),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#065f46",
        )

    ax.set_title(f"Número de Workers vs. Speedup (N = {n_el:,})")
    ax.set_xlabel("Número de workers (p)")
    ax.set_ylabel("Speedup ($S_p = T_1 / T_p$)")
    ax.set_xticks(workers)
    ax.set_ylim(0, max(workers) * 1.12)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", loc="upper left")

    out_path = out_dir / "grafica_speedup.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_efficiency(report: dict, out_dir: Path = RESULTS_DIR) -> Path:
    rows = report["parallel"]
    workers = [r["workers"] for r in rows]
    eff_pct = [r["efficiency"] * 100.0 for r in rows]
    n_el = report["config"]["n_elements"]

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=220)
    ax.grid(True, axis="y", zorder=0)

    bars = ax.bar(
        [str(w) for w in workers],
        eff_pct,
        color=["#2563eb", "#0891b2", "#059669", "#d97706"][: len(workers)],
        width=0.52,
        edgecolor="#0f172a",
        linewidth=0.7,
        zorder=3,
    )
    ax.axhline(
        100.0,
        color="#64748b",
        linestyle="--",
        linewidth=1.6,
        label="Eficiencia ideal (100%)",
        zorder=2,
    )

    for bar, val in zip(bars, eff_pct):
        ax.annotate(
            f"{val:.1f}%",
            (bar.get_x() + bar.get_width() / 2, val),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=10,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_title(f"Número de Workers vs. Eficiencia Paralela (N = {n_el:,})")
    ax.set_xlabel("Número de workers (p)")
    ax.set_ylabel("Eficiencia $E_p = S_p / p$ (%)")
    ax.set_ylim(0, 118)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", loc="upper right")

    out_path = out_dir / "grafica_eficiencia.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_combined_summary(report: dict, out_dir: Path = RESULTS_DIR) -> Path:
    rows = report["parallel"]
    workers = [r["workers"] for r in rows]
    means = [r["mean_time"] for r in rows]
    stds = [r["std_time"] for r in rows]
    speedups = [r["speedup"] for r in rows]
    eff_pct = [r["efficiency"] * 100.0 for r in rows]
    seq_mean = report["sequential"]["mean_time"]
    hw = report["hardware"]
    n_el = report["config"]["n_elements"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=220)

    # Panel 1: Tiempo
    ax = axes[0]
    ax.grid(True, axis="y", zorder=0)
    ax.errorbar(workers, means, yerr=stds, fmt="-o", color="#1d4ed8", linewidth=2.3, markersize=7, capsize=4, zorder=4)
    ax.axhline(seq_mean, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Secuencial ({seq_mean:.2f} s)")
    for w, m in zip(workers, means):
        ax.annotate(f"{m:.2f}s", (w, m), textcoords="offset points", xytext=(14 if w == 2 else 0, 11), ha="center", fontsize=8.5, fontweight="bold")
    ax.set_title("Tiempo de Ejecución")
    ax.set_xlabel("Workers (p)")
    ax.set_ylabel("Tiempo promedio (s)")
    ax.set_xticks(workers)
    ax.set_ylim(0, max(max(means), seq_mean) * 1.24)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel 2: Speedup
    ax = axes[1]
    ax.grid(True, zorder=0)
    ax.plot(workers, workers, "--", color="#64748b", linewidth=1.5, label="Ideal ($S_p = p$)")
    ax.plot(workers, speedups, "-s", color="#059669", linewidth=2.3, markersize=7, label="Medido")
    for w, s in zip(workers, speedups):
        ax.annotate(f"{s:.2f}×", (w, s), textcoords="offset points", xytext=(0, -16 if w == 4 else 10), ha="center", fontsize=8.5, fontweight="bold", color="#065f46")
    ax.set_title("Speedup ($S_p = T_1 / T_p$)")
    ax.set_xlabel("Workers (p)")
    ax.set_ylabel("Aceleración (×)")
    ax.set_xticks(workers)
    ax.set_ylim(0, max(workers) * 1.12)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel 3: Eficiencia
    ax = axes[2]
    ax.grid(True, axis="y", zorder=0)
    bars = ax.bar([str(w) for w in workers], eff_pct, color=["#2563eb", "#0891b2", "#059669", "#d97706"][: len(workers)], width=0.52, edgecolor="#0f172a", linewidth=0.6, zorder=3)
    ax.axhline(100.0, color="#64748b", linestyle="--", linewidth=1.4, label="Ideal (100%)")
    for bar, val in zip(bars, eff_pct):
        ax.annotate(f"{val:.1f}%", (bar.get_x() + bar.get_width() / 2, val), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8.5, fontweight="bold")
    ax.set_title("Eficiencia ($E_p = S_p / p$)")
    ax.set_xlabel("Workers (p)")
    ax.set_ylabel("Eficiencia (%)")
    ax.set_ylim(0, 118)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        f"Evaluación de Rendimiento HPC — {hw.get('cpu_model', 'CPU')} ({hw.get('logical_cores')} núcleos) | N = {n_el:,}",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    out_path = out_dir / "grafica_resumen_hpc.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    report = load_report()
    paths = [
        plot_time(report),
        plot_speedup(report),
        plot_efficiency(report),
        plot_combined_summary(report),
    ]
    print("Gráficas generadas:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
