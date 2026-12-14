# EC. Primer Parcial — Proyecto Práctico HPC

**Asignatura:** Cómputo de Alto Rendimiento (HPC)  
**Autor:** Carlos ([`@rocaheg-art`](https://github.com/rocaheg-art))  
**Modalidad:** Individual  

Proyecto práctico en Python que implementa, mide y analiza la diferencia de rendimiento entre ejecución **secuencial** y **paralela** sobre una carga intensiva de cómputo matemático, aplicando medición empírica (**Speedup** y **Eficiencia**), generación programática de gráficas, reproducibilidad y flujo de trabajo **GitFlow**.

---

## 1. Descripción del Problema e Implementación

El programa evalúa la siguiente función matemática sobre **$N = 15{,}000{,}000$** valores reales distribuidos uniformemente en el dominio $[1.0,\; 1000.0]$:

$$f(x) = \sqrt{x} + x^2 + \sin(x) + \cos(x) + \log(x)$$

### Arquitectura del código

```text
proyecto-hpc-parcial1/
├── src/
│   ├── workload.py      # Definición de f(x), process_chunk() y particionado balanceado
│   ├── sequential.py    # Ejecución secuencial sin overhead de pool
│   ├── parallel.py      # Ejecución paralela con concurrent.futures.ProcessPoolExecutor
│   ├── benchmark.py     # Orquestador de 3 corridas por configuración + cálculo de S_p y E_p
│   └── plot_results.py  # Generación automática de gráficas con Matplotlib
├── tests/
│   └── test_compute.py  # Pruebas unitarias de equivalencia numérica y métricas
├── results/
│   ├── benchmark_results.json
│   ├── benchmark_results.csv
│   ├── grafica_tiempo.png
│   ├── grafica_speedup.png
│   ├── grafica_eficiencia.png
│   └── grafica_resumen_hpc.png
├── requirements.txt
└── README.md
```

### Justificación de la herramienta de paralelización

Se eligió **`concurrent.futures.ProcessPoolExecutor`** (basado en `multiprocessing`) por dos razones técnicas:
1. **Evita el GIL de Python:** al ser una carga puramente *CPU-bound* (`math.sqrt`, `sin`, `cos`, `log`), usar hilos (`threading`) no aceleraría el cálculo por el *Global Interpreter Lock*. Los procesos independientes permiten ejecutar en paralelo en múltiples núcleos físicos reales.
2. **Mínimo overhead de comunicación (IPC):** en lugar de serializar y enviar listas de millones de flotantes entre procesos, cada worker recibe únicamente los límites de su subrango `(start, end, x_min, dx)` y retorna su suma parcial. Además, en cada corrida se valida equivalencia numérica (`math.isclose(..., rel_tol=1e-9)`) respecto al resultado secuencial.

---

## 2. Experimentación y Resultados

### Entorno de hardware y software

| Componente | Especificación |
|---|---|
| **CPU** | Apple M1 (arquitectura ARM64) |
| **Núcleos** | 8 núcleos físicos / 8 lógicos (4 de alto rendimiento + 4 de eficiencia, sin SMT) |
| **Sistema Operativo** | macOS (`Darwin 24.6.0`) |
| **Python** | Python 3.12.3 |
| **Carga evaluada** | $N = 15{,}000{,}000$ puntos · 3 corridas por configuración |

### Registro de tiempos por configuración (3 pruebas c/u)

#### Línea base secuencial (sin pool de procesos)
- Prueba 1: `1.9701 s`
- Prueba 2: `1.8660 s`
- Prueba 3: `1.8745 s`
- **Tiempo promedio:** `1.9035 s` (± `0.0578 s`)

#### 1 worker (`ProcessPoolExecutor`)
- Prueba 1: `2.1096 s`
- Prueba 2: `2.0858 s`
- Prueba 3: `2.1902 s`
- **Tiempo promedio ($T_1$):** `2.1285 s` (± `0.0547 s`)

#### 2 workers
- Prueba 1: `1.1029 s`
- Prueba 2: `1.0958 s`
- Prueba 3: `1.2335 s`
- **Tiempo promedio ($T_2$):** `1.1441 s` (± `0.0775 s`)

#### 4 workers
- Prueba 1: `0.6579 s`
- Prueba 2: `0.6481 s`
- Prueba 3: `0.6362 s`
- **Tiempo promedio ($T_4$):** `0.6474 s` (± `0.0108 s`)

#### 8 workers (prueba adicional de saturación en 8 núcleos)
- Prueba 1: `0.5592 s`
- Prueba 2: `0.5821 s`
- Prueba 3: `0.6014 s`
- **Tiempo promedio ($T_8$):** `0.5809 s` (± `0.0211 s`)

### Tabla de métricas: Speedup ($S_p = \frac{T_1}{T_p}$) y Eficiencia ($E_p = \frac{S_p}{p}$)

| Configuración | Workers ($p$) | Tiempo promedio (s) | Desv. est. (s) | Speedup $S_p = T_1 / T_p$ | Eficiencia $E_p = S_p / p$ | Speedup vs. Secuencial |
|---|---:|---:|---:|---:|---:|---:|
| **Secuencial** | 1 | `1.9035` | `0.0578` | — *(base seq)* | — | `1.00×` |
| **Paralelo** | 1 | `2.1285` | `0.0547` | `1.00×` | `100.0%` | `0.89×` |
| **Paralelo** | 2 | `1.1441` | `0.0775` | `1.86×` | `93.0%` | `1.66×` |
| **Paralelo** | 4 | `0.6474` | `0.0108` | `3.29×` | `82.2%` | `2.94×` |
| **Paralelo** | 8 | `0.5809` | `0.0211` | `3.66×` | `45.8%` | `3.28×` |

---

## 3. Gráficas de Rendimiento

Todas las gráficas se generaron automáticamente a partir de `results/benchmark_results.json` ejecutando `python3 -m src.plot_results`.

### Resumen comparativo (Tiempo, Speedup y Eficiencia)

![Resumen de rendimiento HPC](results/grafica_resumen_hpc.png)

### Gráficas individuales

| Número de workers vs. Tiempo de ejecución | Número de workers vs. Speedup |
|---|---|
| ![Workers vs Tiempo](results/grafica_tiempo.png) | ![Workers vs Speedup](results/grafica_speedup.png) |

![Workers vs Eficiencia](results/grafica_eficiencia.png)

---

## 4. Análisis de Resultados

1. **¿La ejecución paralela fue más rápida que la secuencial?**  
   Sí, a partir de **2 workers**. Con 1 worker (`2.1285 s`) la versión paralela fue ligeramente más lenta que la secuencial (`1.9035 s`) debido al costo fijo de crear el proceso hijo (`spawn` en macOS) y coordinar el pool. Sin embargo, con 2, 4 y 8 workers el tiempo bajó a `1.1441 s`, `0.6474 s` y `0.5809 s`, logrando hasta **3.28×** de aceleración frente a la ejecución secuencial pura (y **3.66×** frente a 1 worker).

2. **¿Qué número de workers obtuvo el menor tiempo?**  
   **8 workers** obtuvo el menor tiempo absoluto (`0.5809 s`), aunque la mejora respecto a **4 workers** (`0.6474 s`) fue apenas de `0.0665 s` (~10%). En términos de balance entre velocidad y aprovechamiento de recursos, **4 workers** fue el punto óptimo (`3.29×` de speedup con `82.2%` de eficiencia).

3. **¿Duplicar el número de workers duplicó el rendimiento? ¿Por qué?**  
   No. Al pasar de 1 a 2 workers el speedup fue `1.86×` (cercano a `2×`, pero penalizado por el costo fijo de inicialización y agregación de resultados). De 2 a 4 workers el speedup subió de `1.86×` a `3.29×` (`1.77×` adicional). De 4 a 8 workers el salto fue mínimo (`3.29×` a `3.66×`). Esto ocurre por tres factores clásicos en HPC: la **Ley de Amdahl** (la parte secuencial —creación de procesos, reparto de rangos y suma final— no se acelera), el **overhead de spawning/IPC** que crece con el número de procesos, y la **heterogeneidad del Apple M1**, donde los 4 núcleos adicionales son de eficiencia (más lentos que los 4 de alto rendimiento).

4. **¿Por qué el problema seleccionado puede paralelizarse?**  
   Porque es un problema **vergonzosamente paralelo (*embarrassingly parallel*)**: el cálculo de $f(x_i)$ para cada punto $x_i$ es completamente independiente del resto de los elementos. No existen dependencias de datos entre iteraciones ni necesidad de sincronización intermedia; basta particionar el dominio en bloques disjuntos y aplicar una reducción final (suma).

5. **¿En qué momento agregar más workers deja de ser beneficioso?**  
   Cuando el costo marginal de crear, planificar y comunicar procesos adicionales supera la reducción de tiempo de cómputo, o cuando se agotan los núcleos físicos disponibles. En este hardware el punto de rendimientos decrecientes aparece **por encima de 4 workers**: duplicar de 4 a 8 workers hizo caer la eficiencia de **82.2% a 45.8%** por el desbalance entre núcleos de rendimiento y eficiencia. Agregar más de 8 workers (más procesos que núcleos físicos) empeoraría incluso el tiempo por contención de CPU y cambios de contexto.

6. **¿Qué limitaciones tiene el hardware utilizado?**  
   - **Arquitectura híbrida asimétrica (4P + 4E):** dividir la carga en 8 bloques iguales hace que los 4 núcleos de alto rendimiento terminen antes y queden ociosos esperando a los 4 núcleos de eficiencia (*stragglers*).
   - **Límite de 8 núcleos físicos sin SMT:** no existe paralelismo multinodo ni aceleración dedicada en GPU en este experimento.
   - **Overhead de `spawn` en macOS:** cada proceso worker arranca un nuevo intérprete de Python antes de calcular, limitando el speedup para cargas cortas.
   - **Escala de una sola máquina:** memoria y potencia acotadas a una laptop, lejos de una red de nodos interconectados.

7. **¿Este experimento representa HPC o solamente demuestra principios utilizados en HPC? Justifiquen.**  
   **Demuestra principios fundamentales utilizados en HPC**, más que ser HPC en sentido estricto. Un sistema HPC real involucra clústeres o supercomputadoras con decenas/miles de nodos, redes de baja latencia (InfiniBand), almacenamiento paralelo (Lustre/GPFS) y código compilado/vectorizado (C/Fortran, MPI, OpenMP, CUDA) que exprime los GFLOPS/TFLOPS del hardware. Sin embargo, este experimento reproduce exactamente los mismos fundamentos teóricos y metodológicos a escala de un solo nodo: descomposición de datos, paralelismo de memoria distribuida (procesos independientes), medición empírica con múltiples corridas, análisis de **Speedup**, **Eficiencia**, **Ley de Amdahl** y **desbalance de carga**.

---

## 5. Git, GitHub y GitFlow

### ¿Qué es GitFlow?
**GitFlow** es un modelo de ramificación para Git que separa el código estable en producción (`main`), la rama de integración continua (`develop`) y ramas temporales de trabajo (`feature/*`) que se integran mediante **Pull Requests** revisables. Nunca se desarrolla directamente sobre `main`.

### Flujo aplicado en este repositorio

```text
feature/secuencial          ──▶ Pull Request #1 ──▶ develop
feature/paralelo            ──▶ Pull Request #2 ──▶ develop
feature/graficas-y-analisis ──▶ Pull Request #3 ──▶ develop
develop                     ──▶ Pull Request #4 ──▶ main
```

---

## 6. Reproducibilidad (Cómo ejecutar el proyecto)

```bash
# 1. Clonar el repositorio
git clone https://github.com/rocaheg-art/proyecto-hpc-parcial1.git
cd proyecto-hpc-parcial1

# 2. Crear y activar entorno virtual
python3 -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\Activate.ps1

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar pruebas unitarias
python3 -m unittest discover -s tests -v

# 5. Ejecutar el benchmark (3 corridas por configuración)
python3 -m src.benchmark

# 6. Regenerar las gráficas
python3 -m src.plot_results
```
