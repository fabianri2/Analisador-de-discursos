# Experimentos E4–E6, E8 y E9

- Generado: 2026-12-16T15:30:22+00:00
- Commit: `408146fcc55c7b7a2725d6c8abe5dcbbcb9f3173` · Rama: `quality/evidencia-ci`
- Entorno: Python 3.12.16 · Windows

| Experimento | Criterio | Resultado | Veredicto |
| --- | --- | --- | --- |
| E4 · Determinismo en 6 corridas | 6/6 estados normalizados idénticos | 6/6 estados idénticos | **CUMPLE** |
| E5 · Paridad Supervisor vs Plan-and-Execute | 3/3 discursos con dictamen, opacidad, tarjetas, omisiones y prensa iguales | 1/3 discursos coinciden | **NO CUMPLE** |
| E6 · Anclaje temporal del benchmark | 4/4 casos con el benchmark del periodo/gobierno esperado (o sin_benchmark) | 4/4 casos correctos | **CUMPLE** |
| E8 · Robustez de entradas | 6/6 entradas con comportamiento controlado (sin excepción no manejada) | 6/6 entradas controladas | **CUMPLE** |
| E9 · Concurrencia 6x sobre el núcleo analítico | 6/6 hilos sin errores y con resultados idénticos | 6/6 hilos idénticos en 0.047 s | **CUMPLE** |

Cada experimento tiene N y meta fijados antes de correr; no se reintentó ni descartó ninguna corrida.
