# E3 · Rendimiento del pipeline completo

- Generado: 2026-12-16T15:30:19+00:00
- Commit: `408146fcc55c7b7a2725d6c8abe5dcbbcb9f3173` · Rama: `quality/evidencia-ci`
- Arquitectura: `supervisor` · Repeticiones por discurso: 6
- Entorno: Python 3.12.16 · Windows

| Discurso | Corridas OK | Mediana tiempo (s) | Mediana RTF | p95 RTF | Memoria pico (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| discurso_prueba.srt | 6/6 | 2.061 | 0.0286 | 0.0355 | 411.7 |
| Discurso Dina Boluarte 30 de enero de 2023.srt | 6/6 | 1.401 | 0.0033 | 0.0034 | 422.1 |
| Francisco Sagasti juró como presidente y estas fueron sus primeras palabras.srt | 6/6 | 4.62 | 0.002 | 0.002 | 426.5 |

## Veredicto E3

- Mediana RTF global: **0.0033** (umbral ≤ 0.5)
- p95 RTF global: **0.0355** (umbral ≤ 0.8)
- Memoria pico: **426.5 MB** (umbral ≤ 512.0 MB)
- **Resultado: CUMPLE**

Umbrales fijados antes de correr; no se reintentó ni descartó ninguna corrida.
