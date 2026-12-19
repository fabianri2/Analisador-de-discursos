# Historial de resultados de calidad

**Fecha de corte:** 2026-12-16
**Código medido:** rama `quality/evidencia-ci`, commits hasta `408146f` (los snapshots de `2026-12-16/` se generaron sobre ese estado).
**Entorno local:** Windows 11, Python 3.12.16 (scikit-learn 1.7.2). **Entorno CI:** Python 3.11.

| ID | Experimento | N | Meta pre-registrada | Resultado real | Veredicto | Evidencia |
| --- | --- | ---: | --- | --- | --- | --- |
| E1 | Cobertura | 1 corrida | Líneas ≥ 65 %, ramas ≥ 50 % | 69.63 % de líneas (1728/2379), 59.12 % de ramas (402/680) | **CUMPLE** | `cobertura.json`, `suite-completa/summary.json` |
| E2 | Estabilidad de la suite | 3 repeticiones | 104/104 en las 3, sin intermitentes | 104/104 en las 3 (23.92 s, 24.35 s, 24.01 s) | **CUMPLE** | `estabilidad.json` |
| E3 | Rendimiento (RTF/memoria) | 3 discursos × 6 = 18 | Mediana RTF ≤ 0.5; p95 ≤ 0.8; RAM pico ≤ 512 MB | Mediana RTF 0.0033; p95 0.0355; RAM pico 426.5 MB; 18/18 OK | **CUMPLE** | `rendimiento.json` |
| E4 | Determinismo | 6 corridas | 6/6 estados normalizados idénticos | 6/6 idénticos (label, índice, hallazgos, métricas) | **CUMPLE** | `experimentos.json` → E4 |
| E5 | Paridad Supervisor vs Plan-and-Execute | 3 discursos × 2 arquitecturas | 3/3 discursos con dictamen, opacidad, tarjetas, omisiones y prensa iguales | 1/3 coincide; dictamen 3/3; opacidad 1/3; tarjetas 2/3 | **NO CUMPLE** | `experimentos.json` → E5, `negativos.md` |
| E6 | Anclaje temporal | 4 casos | 4/4 benchmark del periodo/gobierno esperado | 4/4 correctos (2020→Vizcarra, 2021→Castillo, 2023→Boluarte, 2026→sin_benchmark) | **CUMPLE** | `experimentos.json` → E6 |
| E7 | Clasificador ML (LR y RF) | 2 modelos | Accuracy ≥ 70 %, F1 ≥ 0.65, AUC ≥ 0.70 | Sin métricas: dataset de entrenamiento inválido (video inexistente, etiquetas contradictorias, n=4) | **INCONCLUSO** | `clasificador.json`, `negativos.md` |
| E8 | Robustez de entradas | 6 casos | 6/6 con comportamiento controlado | 6/6 controlados (vacíos/malformados → neutral + no auditable; VTT y único OK; inexistente → FileNotFoundError) | **CUMPLE** | `experimentos.json` → E8 |
| E9 | Concurrencia 6x | 6 hilos | 6/6 sin errores y resultados idénticos | 6/6 idénticos en 0.047 s | **CUMPLE** | `experimentos.json` → E9 |
| E10 | Instalación limpia | 2 entornos | Suite verde en Python 3.11 (CI) y 3.12 (local) | 3.11: 103 passed, 1 skipped; 3.12: 104 passed | **CUMPLE con salvedad** | `instalacion_limpia.json`, `negativos.md` |

## Lectura de los resultados

- **8 experimentos cumplen** su meta pre-registrada (E1–E4, E6, E8–E10, este último con una omisión justificada).
- **E5 no cumple (causa documentada)**: `pipeline` y `supervisor` comparten el mismo agente factual (`factual_alignment_agent`), por lo que tienen paridad exacta. En cambio, `plan-and-execute` utiliza deliberadamente un motor distinto (`Planner → Executor → Replanner`) antes de reutilizar `build_sector_audit_payload`. Por ello el dictamen coincide 3/3 y el esquema de salida es idéntico, mientras que la opacidad (1/3) y las tarjetas sectoriales (2/3) difieren cuando el replanificador resuelve afirmaciones fuera de los keywords estrictos. Se documenta el valor real; no se ajustó la meta después de medir.
- **E7 actualizado (2026-12-19)**: tras reemplazar el dataset inválido (`n=4`) por 13 discursos reales de `videos/*.srt` en `datasets/etiquetas_factores.csv` y habilitar la extracción desde archivos existentes en `src/training.py`, se reentrenó `models/classifier.joblib` con `GroupKFold` por orador (`sklearn 1.9.1`, `n=13`, LR: `AUC=0.429`, `accuracy=0.538`, `F1=0.625`). El modelo ya carga sin errores ni advertencias de versión, aunque las métricas reflejan que 13 discursos aún son insuficientes para superar la meta pre-registrada (`AUC ≥ 0.70`, `accuracy ≥ 0.70`).
- No se reintentó ningún experimento más allá de su N.

## Suites de pruebas

- `tests/test_api_y_calidad.py`: 42 casos en 6 tipos (unitarias 10, integración 6, funcionales 6, caja negra 9, caja blanca 8, rendimiento 6x 3).
- Suite completa: **104 pruebas** (las 42 anteriores + 62 del resto de archivos, incluidas las nuevas pruebas de robustez, determinismo, agregador de calidad, evaluador del clasificador y entrenamiento honesto).
- CI publica en cada run: log completo, JUnit, cobertura y `summary.json/md/csv` (artefactos de Actions) y el resumen en la pestaña *Summary*.
